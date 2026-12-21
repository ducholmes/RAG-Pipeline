"""Offline unit and integration tests for EXIT distractor/utility alignment (Con duong A)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from methods.exit.utility_data import (
    ReaderAnswerLogProbScorer,
    build_training_groups,
    compute_counterfactual_utilities,
    load_and_sample_hotpot_train_examples,
    load_hotpot_train_examples,
    normalize_hotpot_example,
    sample_and_split_queries,
    score_examples_with_reference_exit,
    write_jsonl,
)
from methods.exit.utility_train import UtilityTrainConfig, compute_group_loss, train_utility_adapter


class _TinyCharTokenizer:
    """Minimal deterministic tokenizer supporting Yes/No single-token IDs and chat templates."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "left"
        self.model_max_length = 512
        self.init_kwargs: dict = {}

    def get_chat_template(self) -> str:
        return "tiny-chat"

    def apply_chat_template(self, messages, chat_template=None, tokenize=False, add_generation_prompt=True):
        body = "".join(m["content"] for m in messages)
        return f"<U>{body}<A>" if add_generation_prompt else f"<U>{body}"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "Yes":
            return [2]
        if text == "No":
            return [3]
        ids = [((ord(ch) % (self.vocab_size - 4)) + 4) for ch in text]
        return ([self.bos_token_id] + ids) if add_special_tokens else ids

    def save_pretrained(self, output_dir: str) -> None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "tiny_tok.json").write_text("{}", encoding="utf-8")

    def __call__(
        self,
        texts,
        *,
        return_tensors=None,
        padding=False,
        truncation=False,
        return_attention_mask=True,
        add_special_tokens=True,
    ):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        encoded = [self.encode(t, add_special_tokens=add_special_tokens) for t in items]
        if single and return_tensors is None:
            out = {"input_ids": encoded[0]}
            if return_attention_mask:
                out["attention_mask"] = [1] * len(encoded[0])
            return out
        max_len = max(len(ids) for ids in encoded)
        padded, masks = [], []
        for ids in encoded:
            pad_len = max_len - len(ids) if padding else 0
            if self.padding_side == "left":
                padded.append([self.pad_token_id] * pad_len + ids)
                masks.append([0] * pad_len + [1] * len(ids))
            else:
                padded.append(ids + [self.pad_token_id] * pad_len)
                masks.append([1] * len(ids) + [0] * pad_len)
        out = {"input_ids": padded}
        if return_attention_mask:
            out["attention_mask"] = masks
        if return_tensors == "pt":
            import torch

            out = {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}
        return out


class PurePythonUtilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)

    def test_imports_and_cli_help_without_optional_dependencies(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import methods.exit, methods.exit.utility_data, methods.exit.utility_train; "
            "forbidden = {'torch', 'transformers', 'peft', 'datasets', 'spacy', 'faiss', 'numpy'}; "
            "leaked = forbidden & sys.modules.keys(); "
            "assert not leaked, f'leaked imports: {leaked}'"
        )
        result = subprocess.run(
            [sys.executable, "-S", "-c", code, str(repo_root)],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        for script in ("build_exit_utility_data.py", "train_exit_utility.py"):
            help_res = subprocess.run(
                [sys.executable, "-S", str(repo_root / script), "--help"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(help_res.returncode, 0, help_res.stderr)
            self.assertIn("usage:", help_res.stdout.lower())

    def test_normalize_hotpot_both_schemas_and_anti_leakage(self) -> None:
        hf_row = {
            "id": "q-123",
            "question": "Which film came out first?",
            "answer": "Alpha",
            "context": {
                "title": ["Alpha", "Beta", "Distractor"],
                "sentences": [
                    ["  ", "Alpha came out in 1990.", "It won prizes."],
                    ["Beta came out in 1995.", "Directed by Bob."],
                    ["Distractor is about Alpha too.", "Unrelated fact."],
                ],
            },
            "supporting_facts": {
                "title": ["Alpha", "Beta"],
                "sent_id": [1, 0],  # index 1 must stay aligned despite blank sentence at index 0
            },
        }
        raw_row = {
            "_id": "q-123",
            "question": "Which film came out first?",
            "answer": "Alpha",
            "context": [
                ["Alpha", ["  ", "Alpha came out in 1990.", "It won prizes."]],
                ["Beta", ["Beta came out in 1995.", "Directed by Bob."]],
                ["Distractor", ["Distractor is about Alpha too.", "Unrelated fact."]],
            ],
            "supporting_facts": [["Alpha", 1], ["Beta", 0]],
        }
        ex_hf = normalize_hotpot_example(hf_row)
        ex_raw = normalize_hotpot_example(raw_row)
        self.assertIsNotNone(ex_hf)
        self.assertEqual(ex_hf, ex_raw)
        assert ex_hf is not None
        self.assertEqual(ex_hf.paragraphs[0].sentences[0], (1, "Alpha came out in 1990."))
        self.assertTrue(ex_hf.paragraphs[0].is_gold)
        self.assertTrue(ex_hf.paragraphs[1].is_gold)
        self.assertFalse(ex_hf.paragraphs[2].is_gold)
        self.assertIn(("Alpha", 1), ex_hf.supporting_facts)

        with self.assertRaises(ValueError):
            load_hotpot_train_examples(hf_split="validation")

        # Verify local JSONL loading and deterministic splitting.
        local_file = self.root / "mini.jsonl"
        rows = [dict(raw_row, _id=f"q-{i}") for i in range(6)]
        write_jsonl(local_file, rows)
        loaded = load_hotpot_train_examples(input_path=local_file)
        self.assertEqual(len(loaded), 6)
        tr1, va1 = sample_and_split_queries(loaded, num_queries=5, val_ratio=0.2, seed=7)
        tr2, va2 = sample_and_split_queries(loaded, num_queries=5, val_ratio=0.2, seed=7)
        self.assertEqual([e.query_id for e in tr1], [e.query_id for e in tr2])
        self.assertEqual([e.query_id for e in va1], [e.query_id for e in va2])
        self.assertEqual(len(tr1), 4)
        self.assertEqual(len(va1), 1)
        self.assertTrue(set(e.query_id for e in tr1).isdisjoint(e.query_id for e in va1))

    def test_load_and_sample_hotpot_lazy_hf_indexing(self) -> None:
        base_hf = {
            "question": "Which film came out first?",
            "answer": "Alpha",
            "context": {
                "title": ["Alpha", "Beta"],
                "sentences": [["Alpha 1990."], ["Beta 1995."]],
            },
            "supporting_facts": {"title": ["Alpha"], "sent_id": [0]},
        }
        rows = [dict(base_hf, id=f"q-{i}") for i in range(20)]
        # Add one duplicate ID to verify dedup matches sample_and_split_queries.
        rows.append(dict(base_hf, id="q-3"))

        class _FakeHFDataset:
            column_names = ["id", "question", "answer", "context", "supporting_facts"]

            def __init__(self, data):
                self._data = data
                self.accessed_indices: list[int] = []

            def __getitem__(self, key):
                if isinstance(key, str):
                    return [row[key] for row in self._data]
                self.accessed_indices.append(int(key))
                return self._data[key]

            def __iter__(self):
                return iter(self._data)

        fake_ds = _FakeHFDataset(rows)
        fake_mod = type("FakeDatasets", (), {"load_dataset": lambda *a, **kw: fake_ds})()

        with patch.dict(sys.modules, {"datasets": fake_mod}):
            tr_lazy, va_lazy = load_and_sample_hotpot_train_examples(
                num_queries=5, val_ratio=0.2, seed=11
            )

        # Strictly materialized only the 5 sampled rows, never all 21 rows.
        self.assertEqual(len(fake_ds.accessed_indices), 5)

        all_ex = [normalize_hotpot_example(r) for r in rows]
        all_ex = [e for e in all_ex if e is not None]
        tr_ref, va_ref = sample_and_split_queries(all_ex, num_queries=5, val_ratio=0.2, seed=11)
        self.assertEqual([e.query_id for e in tr_lazy], [e.query_id for e in tr_ref])
        self.assertEqual([e.query_id for e in va_lazy], [e.query_id for e in va_ref])

        with self.assertRaises(ValueError):
            with patch.dict(sys.modules, {"datasets": fake_mod}):
                load_and_sample_hotpot_train_examples(hf_split="validation", num_queries=5)

    def test_counterfactual_utilities_and_group_builder_a1_vs_a2(self) -> None:
        raw_row = {
            "_id": "q-util",
            "question": "Who voiced Sonic in 1999?",
            "answer": "Ryan Drummond",
            "context": [
                [
                    "Sonic Adventure",
                    [
                        "Sonic Adventure released in 1999.",
                        "Ryan Drummond voiced Sonic.",
                        "Extra gold non-supporting sentence.",
                    ],
                ],
                ["Toxic Distractor", ["Winnie the Pooh actor voiced someone.", "Sonic was popular."]],
                ["Benign Distractor", ["Another game existed.", "It sold well."]],
            ],
            "supporting_facts": [["Sonic Adventure", 0], ["Sonic Adventure", 1]],
        }
        ex = normalize_hotpot_example(raw_row)
        assert ex is not None

        class _FakeExitScorer:
            def score_prompt_triples_with_margins(self, triples):
                table = {
                    "Sonic Adventure released in 1999.": (0.80, 1.386),
                    "Ryan Drummond voiced Sonic.": (0.30, -0.847),  # Missed gold supporting sentence!
                    "Extra gold non-supporting sentence.": (0.65, 0.619),
                    "Winnie the Pooh actor voiced someone.": (0.92, 2.442),  # High-score toxic FP!
                    "Sonic was popular.": (0.20, -1.386),
                    "Another game existed.": (0.75, 1.099),  # High-score benign FP!
                    "It sold well.": (0.10, -2.197),
                }
                return [table[sent] for _q, _ctx, sent in triples]

        ref_path = self.root / "ref.jsonl"
        ref_records = score_examples_with_reference_exit([ex], [], _FakeExitScorer(), output_path=ref_path)
        self.assertEqual(len(ref_records), 1)

        class _FakeReaderScorer:
            def score_batch(self, items):
                scores = []
                for _q, ctx, _ans in items:
                    s = -2.0
                    if "Ryan Drummond voiced Sonic." in ctx:
                        s += 1.5  # Adding missed gold helps strongly!
                    if "Winnie the Pooh actor voiced someone." in ctx:
                        s -= 1.2  # Toxic distractor hurts strongly!
                    scores.append(s)
                return scores

        util_path = self.root / "util.jsonl"
        util_records = compute_counterfactual_utilities(
            ref_records, _FakeReaderScorer(), output_path=util_path
        )
        du = util_records[0]["doc_utilities"]
        self.assertAlmostEqual(du["0"]["add_gain"], 1.5, places=6)
        self.assertAlmostEqual(du["1"]["toxicity"], 1.2, places=6)
        self.assertAlmostEqual(du["2"]["toxicity"], 0.0, places=6)

        # A1 (sft): exact 50:50 Pos:Neg balance, all weights == 1.0, pairs == []
        a1_tr, _a1_va, a1_stats = build_training_groups(util_records, mode="sft")
        self.assertEqual(len(a1_tr), 1)
        self.assertEqual(a1_stats["pos_sents"], 2)
        self.assertEqual(a1_stats["gold_hneg_sents"] + a1_stats["distractor_neg_sents"], 2)
        self.assertEqual(a1_stats["distractor_neg_sents"], 1)
        self.assertEqual(a1_stats["gold_hneg_sents"], 1)
        self.assertEqual(a1_tr[0]["pairs"], [])
        self.assertTrue(all(item["weight"] == 1.0 for item in a1_tr[0]["items"]))
        self.assertEqual(a1_stats["total_pairs"], 0)

        # A2 (utility_dpo): exact 50:50 balance, pos_base_weight >= 1.25, toxic dneg first with weight > 1.0
        a2_tr, _a2_va, a2_stats = build_training_groups(util_records, mode="utility_dpo")
        self.assertEqual(len(a2_tr), 1)
        self.assertEqual(a2_stats["pos_sents"], 2)
        self.assertEqual(a2_stats["gold_hneg_sents"] + a2_stats["distractor_neg_sents"], 2)
        self.assertGreater(a2_stats["total_pairs"], 0)
        dneg_items = [x for x in a2_tr[0]["items"] if x["kind"] == "distractor_neg"]
        self.assertEqual(dneg_items[0]["sentence"], "Winnie the Pooh actor voiced someone.")
        self.assertGreater(dneg_items[0]["weight"], 1.0)
        pos_items = [x for x in a2_tr[0]["items"] if x["kind"] == "pos"]
        self.assertTrue(all(item["weight"] >= 1.25 for item in pos_items))
        self.assertGreater(max(item["weight"] for item in pos_items), 1.25)

        # When 2 distractor sentences are toxic, A2 keeps both within neg_budget == 2.
        two_toxic_rec = json.loads(json.dumps(util_records[0]))
        for para in two_toxic_rec["paragraphs"]:
            if para["title"] == "Benign Distractor":
                two_toxic_rec["doc_utilities"][str(para["doc_index"])]["toxicity"] = 0.8
        a2_t2, _a2_t2v, a2_t2_stats = build_training_groups([two_toxic_rec], mode="utility_dpo")
        self.assertEqual(a2_t2_stats["pos_sents"], 2)
        self.assertEqual(a2_t2_stats["distractor_neg_sents"], 2)
        self.assertEqual(a2_t2_stats["gold_hneg_sents"], 0)
        dneg_t2 = [x for x in a2_t2[0]["items"] if x["kind"] == "distractor_neg"]
        self.assertTrue(all(x["weight"] > 1.0 for x in dneg_t2))


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
    and importlib.util.find_spec("peft") is not None,
    "requires torch, transformers, and peft",
)
class TorchUtilityAlignmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)

    def _make_tiny_gemma(self, seed: int = 0):
        import torch
        from transformers import GemmaConfig, GemmaForCausalLM

        torch.manual_seed(seed)
        cfg = GemmaConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=256,
        )
        return GemmaForCausalLM(cfg).eval()

    def test_reader_answer_logprob_exact_and_batch_invariant(self) -> None:
        import torch
        import torch.nn.functional as F

        model = self._make_tiny_gemma(seed=1)
        tokenizer = _TinyCharTokenizer(vocab_size=128)
        scorer = object.__new__(ReaderAnswerLogProbScorer)
        scorer._torch = torch
        scorer._F = F
        scorer.model = model
        scorer.tokenizer = tokenizer
        scorer.chat_template = "tiny-chat"
        scorer.prompt_template = "Q: {question}\nC: {context}\nA:"
        scorer.device = torch.device("cpu")
        scorer.torch_dtype = torch.float32
        scorer.pad_token_id = 0
        scorer.max_context_length = 256

        items = [
            ("Who?", "Short.", "Bob"),
            ("Which film won the award in 1999?", "Longer context with extra details.", "Titanic 1999"),
            ("Where?", "Paris.", "France"),
            ("When?", "A fairly verbose passage about events in Rome.", "44 BC"),
        ]

        scorer.batch_size = 1
        lp_bs1 = scorer.score_batch(items)
        scorer.batch_size = 4
        lp_bs4 = scorer.score_batch(items)
        for a, b in zip(lp_bs1, lp_bs4):
            self.assertLess(abs(a - b), 1e-5)

        # Manual check on item 1.
        p_ids, a_ids = scorer._encode_pair(*items[1])
        full_ids = torch.tensor([p_ids + a_ids], dtype=torch.long)
        with torch.inference_mode():
            logits = model(input_ids=full_ids).logits[0, len(p_ids) - 1 : len(p_ids) + len(a_ids) - 1, :]
            target = full_ids[0, len(p_ids) :]
            manual = F.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1).mean().item()
        self.assertLess(abs(lp_bs4[1] - manual), 1e-5)

    def test_compute_group_loss_math_and_gradients(self) -> None:
        import torch

        yes_id, no_id = 2, 3
        logits = torch.zeros((3, 16), dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            logits[0, yes_id] = 1.5
            logits[0, no_id] = 0.5  # delta_z = +1.0
            logits[1, yes_id] = 0.2
            logits[1, no_id] = -0.3  # delta_z = +0.5
            logits[2, yes_id] = -1.0
            logits[2, no_id] = 1.0  # delta_z = -2.0

        labels = torch.tensor([1, 0, 0], dtype=torch.long)
        exact_ref = torch.tensor([1.0, 0.5, -2.0], dtype=torch.float32)
        weights = torch.tensor([2.0, 3.0, 1.0], dtype=torch.float32)

        loss_zero_kl, m0 = compute_group_loss(
            logits,
            labels,
            exact_ref,
            weights,
            pairs=[],
            pair_weights=[],
            yes_token_id=yes_id,
            no_token_id=no_id,
            kl_weight=0.5,
            dpo_weight=0.0,
        )
        self.assertAlmostEqual(m0["kl"], 0.0, places=6)
        self.assertAlmostEqual(m0["dpo"], 0.0, places=6)

        shifted_ref = torch.tensor([-0.5, 1.5, -2.0], dtype=torch.float32)
        _, m_shift = compute_group_loss(
            logits,
            labels,
            shifted_ref,
            weights,
            pairs=[[0, 1]],
            pair_weights=[1.5],
            yes_token_id=yes_id,
            no_token_id=no_id,
            kl_weight=0.5,
            dpo_weight=0.5,
        )
        self.assertGreater(m_shift["kl"], 0.0)
        self.assertGreater(m_shift["dpo"], 0.0)

        # Increasing positive margin strictly reduces DPO loss.
        logits_better = logits.detach().clone()
        logits_better[0, yes_id] = 3.0
        _, m_better = compute_group_loss(
            logits_better,
            labels,
            shifted_ref,
            weights,
            pairs=[[0, 1]],
            pair_weights=[1.5],
            yes_token_id=yes_id,
            no_token_id=no_id,
            kl_weight=0.0,
            dpo_weight=0.5,
        )
        self.assertLess(m_better["dpo"], m_shift["dpo"])

        loss_grad, _ = compute_group_loss(
            logits,
            labels,
            shifted_ref,
            weights,
            pairs=[[0, 1]],
            pair_weights=[1.5],
            yes_token_id=yes_id,
            no_token_id=no_id,
        )
        loss_grad.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_warmstart_lora_train_and_reload_in_exit_scorer(self) -> None:
        import torch
        from peft import LoraConfig, get_peft_model

        from methods.exit.compressor import EXITGemmaScorer

        base_dir = self.root / "tiny_base"
        init_adapter_dir = self.root / "tiny_init_adapter"
        base_model = self._make_tiny_gemma(seed=2)
        base_model.save_pretrained(str(base_dir))

        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base_model, lora_cfg)
        peft_model.save_pretrained(str(init_adapter_dir))
        init_state = {
            k: v.detach().clone()
            for k, v in peft_model.named_parameters()
            if v.requires_grad
        }

        groups = [
            {
                "query_id": "g0",
                "split": "train",
                "question": "Q?",
                "items": [
                    {"context": "Doc A", "sentence": "Gold.", "label": 1, "kind": "pos", "ref_prob": 0.6, "ref_margin": 0.4, "weight": 1.5},
                    {"context": "Doc B", "sentence": "Toxic.", "label": 0, "kind": "distractor_neg", "ref_prob": 0.8, "ref_margin": 1.4, "weight": 2.5},
                ],
                "pairs": [[0, 1]],
                "pair_weights": [2.0],
            },
            {
                "query_id": "g1",
                "split": "train",
                "question": "Q2?",
                "items": [
                    {"context": "Doc C", "sentence": "Gold2.", "label": 1, "kind": "pos", "ref_prob": 0.5, "ref_margin": 0.0, "weight": 1.0},
                    {"context": "Doc D", "sentence": "Neg2.", "label": 0, "kind": "distractor_neg", "ref_prob": 0.7, "ref_margin": 0.8, "weight": 1.5},
                ],
                "pairs": [[0, 1]],
                "pair_weights": [1.5],
            },
        ]
        train_path = self.root / "train_groups.jsonl"
        val_path = self.root / "val_groups.jsonl"
        write_jsonl(train_path, groups)
        write_jsonl(val_path, groups[:1])

        fake_tok_loader = lambda *args, **kwargs: _TinyCharTokenizer(vocab_size=128)
        with patch("transformers.AutoTokenizer.from_pretrained", side_effect=fake_tok_loader):
            for mode in ("sft", "utility_dpo"):
                out_dir = self.root / f"out_{mode}"
                cfg = UtilityTrainConfig(
                    train_data=str(train_path),
                    val_data=str(val_path),
                    output_dir=str(out_dir),
                    mode=mode,
                    base_model=str(base_dir),
                    init_adapter=str(init_adapter_dir),
                    device="cpu",
                    load_in_4bit=False,
                    dtype="float32",
                    learning_rate=1e-2,
                    grad_accum_queries=1,
                    max_steps=2,
                    max_seq_length=256,
                    gradient_checkpointing=True,
                    eval_every_steps=1,
                    log_every_steps=1,
                    seed=0,
                )
                summary = train_utility_adapter(cfg)
                self.assertIn("loss", summary["step0_val"])
                self.assertIn("loss", summary["final_val"])
                self.assertTrue(Path(summary["best_adapter_dir"]).is_dir())
                self.assertTrue(Path(summary["final_adapter_dir"]).is_dir())

                # Reload final adapter inside EXITGemmaScorer and verify probs + margins.
                reloaded = EXITGemmaScorer(
                    base_model=str(base_dir),
                    adapter=summary["final_adapter_dir"],
                    device="cpu",
                    load_in_4bit=False,
                    batch_size=2,
                    local_files_only=True,
                    label_mass_warning_threshold=0.0,
                )
                changed = any(
                    not torch.allclose(init_state[k], v.detach().cpu())
                    for k, v in reloaded.model.named_parameters()
                    if k in init_state
                )
                self.assertTrue(changed, f"LoRA weights did not change in mode={mode}")

                pm = reloaded.score_prompt_triples_with_margins(
                    [("Q?", "Doc A", "Gold."), ("Q?", "Doc B", "Toxic.")]
                )
                self.assertEqual(len(pm), 2)
                for prob, margin in pm:
                    self.assertGreaterEqual(prob, 0.0)
                    self.assertLessEqual(prob, 1.0)
                    self.assertTrue(torch.isfinite(torch.tensor(margin)).item())

    def test_logits_to_keep_matches_full_forward_on_tiny_gemma(self) -> None:
        import torch

        from methods.exit.compressor import EXITGemmaScorer

        model = self._make_tiny_gemma(seed=7)
        tokenizer = _TinyCharTokenizer(vocab_size=128)
        tokenizer.padding_side = "left"

        def _make(use_ltk: bool) -> EXITGemmaScorer:
            scorer = object.__new__(EXITGemmaScorer)
            scorer._torch = torch
            scorer.model = model
            scorer.tokenizer = tokenizer
            scorer.device = torch.device("cpu")
            scorer.batch_size = 2
            scorer.yes_token_id = 2
            scorer.no_token_id = 3
            scorer.max_input_tokens = 256
            scorer.label_mass_warning_threshold = 0.0
            scorer._warned_label_mass = True
            scorer.use_prefix_cache = False
            scorer._use_logits_to_keep = use_ltk
            return scorer

        triples = [
            ("Who?", "Short doc.", "Sentence one."),
            ("Which film came out first?", "Much longer document context here.", "Sentence two is longer."),
            ("Where?", "Paris.", "It is in France."),
        ]
        full_pm = _make(False).score_prompt_triples_with_margins(triples)
        ltk_pm = _make(True).score_prompt_triples_with_margins(triples)
        self.assertEqual(len(full_pm), len(ltk_pm))
        for (p1, m1), (p2, m2) in zip(full_pm, ltk_pm):
            self.assertLess(abs(p1 - p2), 1e-5)
            self.assertLess(abs(m1 - m2), 1e-5)

    def test_batched_left_padding_matches_bs1_with_eager_and_position_ids(self) -> None:
        from methods.exit.compressor import EXITGemmaScorer

        base_dir = self.root / "eager_tiny_base"
        base_model = self._make_tiny_gemma(seed=13)
        base_model.save_pretrained(str(base_dir))

        fake_tok_loader = lambda *args, **kwargs: _TinyCharTokenizer(vocab_size=128)
        with patch("transformers.AutoTokenizer.from_pretrained", side_effect=fake_tok_loader):
            scorer = EXITGemmaScorer(
                base_model=str(base_dir),
                adapter=None,
                device="cpu",
                load_in_4bit=False,
                batch_size=4,
                local_files_only=True,
                label_mass_warning_threshold=0.0,
            )

        self.assertEqual(getattr(scorer.model.config, "_attn_implementation", None), "eager")
        triples = [
            ("Q?", "A.", "Short."),
            ("Film 1999?", "Longer context paragraph with extra words.", "It won awards."),
            ("Where?", "Paris.", "France."),
            ("Who?", "Bob and Alice worked together.", "Bob led."),
        ]
        scorer.batch_size = 1
        pm_bs1 = scorer.score_prompt_triples_with_margins(triples)
        scorer.batch_size = 4
        pm_bs4 = scorer.score_prompt_triples_with_margins(triples)
        self.assertEqual(len(pm_bs1), len(pm_bs4))
        for (p1, m1), (p2, m2) in zip(pm_bs1, pm_bs4):
            self.assertLess(abs(p1 - p2), 1e-4)
            self.assertLess(abs(m1 - m2), 1e-4)


if __name__ == "__main__":
    unittest.main()

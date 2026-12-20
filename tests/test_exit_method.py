"""Offline unit and integration tests for EXIT methods, ablations, and CLI."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import methods.exit as exit_package
from methods.exit import (
    VARIANT_PRESETS,
    CachedScoreEXITMethod,
    EXITGemmaScorer,
    EXITMethod,
    EXITVariantConfig,
    assemble_context,
    build_compression_prompt,
    prepare_candidates,
    resolve_variant_config,
)
from rag_pipeline import Document
from rag_pipeline.data import import_qa
from rag_pipeline.pipeline import RAGPipeline, run_experiment
import rag_pipeline.reader as reader_package
import run_exit


def _simple_split(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


class FakeScorer:
    """Deterministic relevance scorer mapping sentence substrings to fixed probabilities."""

    def __init__(self, score_map: dict[str, float], default: float = 0.1) -> None:
        self.score_map = score_map
        self.default = default
        self.calls: list[tuple[str, int]] = []

    @property
    def metadata(self) -> dict:
        return {"type": "fake_exit_scorer", "load_in_4bit": False}

    def score_candidates(self, question: str, candidates) -> list[float]:
        self.calls.append((question, len(candidates)))
        scores = []
        for candidate in candidates:
            matched = self.default
            for needle, score in self.score_map.items():
                if needle in candidate.sentence:
                    matched = score
                    break
            scores.append(matched)
        return scores


class FakeReader:
    def __init__(self, *args, **kwargs) -> None:
        self.calls: list[tuple[str, str]] = []
        self.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())
        self.metadata = {"type": "fixture_reader", **kwargs}

    def generate_answer(self, question: str, context: str) -> dict:
        self.calls.append((question, context))
        return {
            "answer": "Paris",
            "context_tokens": len(context.split()),
            "prompt_tokens": len(context.split()) + 8,
            "output_tokens": 1,
            "reading_time": 0.25,
        }


class EXITCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = [
            Document("d0", "Doc Zero", "Bridge fact one. Bridge fact two.", 3.0),
            Document("d1", "", "Untitle filler. Untitle strong.", 2.0),
            Document("d2", "Doc Two", "Answer lead. Answer core.", 1.0),
        ]

    def test_prepare_candidates_document_local_context_and_empty_doc_skip(self) -> None:
        docs = [
            Document("d0", "EmptyDoc", "   ", 5.0),
            Document("d1", "Alpha", "First sentence. Second sentence.", 4.0),
            Document("d2", "", "Solo sentence.", 3.0),
        ]
        candidates = prepare_candidates(docs, _simple_split)
        self.assertEqual(len(candidates), 3)
        self.assertEqual([c.document_index for c in candidates], [1, 1, 2])
        self.assertEqual([c.sentence_index for c in candidates], [0, 1, 0])
        self.assertEqual(candidates[0].context, "Alpha\nFirst sentence. Second sentence.")
        self.assertEqual(candidates[0].sentence, "First sentence.")
        self.assertEqual(candidates[2].context, "Solo sentence.")
        prompt = build_compression_prompt("Who?", candidates[0].context, candidates[0].sentence)
        self.assertIn("<start_of_turn>user\nQuery:\nWho?\nFull context:\nAlpha\nFirst sentence.", prompt)
        self.assertTrue(prompt.endswith("<start_of_turn>model\n"))

    def test_variant_presets_title_rerank_tiebreak_and_intra_doc_order(self) -> None:
        candidates = prepare_candidates(self.documents, _simple_split)
        # Doc 0 max=0.60, Doc 1 max=0.90 (tie with Doc 2, Doc 1 wins by lower doc_idx),
        # Doc 2 has sentence 0 (0.55) < sentence 1 (0.90) -> must keep sentence 0 before sentence 1.
        scores = [0.60, 0.20, 0.10, 0.90, 0.55, 0.90]

        ctx_exit, _, order_exit = assemble_context(candidates, scores, VARIANT_PRESETS["exit"])
        self.assertEqual(order_exit, [0, 1, 2])
        self.assertEqual(ctx_exit, "Bridge fact one.\n\nUntitle strong.\n\nAnswer lead. Answer core.")

        ctx_title, _, _ = assemble_context(candidates, scores, VARIANT_PRESETS["exit_title"])
        self.assertEqual(
            ctx_title,
            "Doc Zero\nBridge fact one.\n\nUntitle strong.\n\nDoc Two\nAnswer lead. Answer core.",
        )

        ctx_rerank, _, order_rerank = assemble_context(candidates, scores, VARIANT_PRESETS["exit_rerank"])
        self.assertEqual(order_rerank, [1, 2, 0])
        self.assertEqual(ctx_rerank, "Untitle strong.\n\nAnswer lead. Answer core.\n\nBridge fact one.")

        ctx_tr, _, order_tr = assemble_context(candidates, scores, VARIANT_PRESETS["exit_title_rerank"])
        self.assertEqual(order_tr, [1, 2, 0])
        self.assertEqual(
            ctx_tr,
            "Untitle strong.\n\nDoc Two\nAnswer lead. Answer core.\n\nDoc Zero\nBridge fact one.",
        )

    def test_adaptive_min_docs_soft_threshold_and_top1_fallback(self) -> None:
        candidates = prepare_candidates(self.documents, _simple_split)

        # Case 1: Only Doc 2 passes tau=0.5; Doc 0 has soft hits (>=0.25) -> supplement Doc 0's soft hits.
        scores_soft = [0.30, 0.40, 0.10, 0.15, 0.20, 0.92]
        ctx_adapt, _, order_adapt = assemble_context(candidates, scores_soft, VARIANT_PRESETS["exit_adaptive"])
        self.assertEqual(order_adapt, [0, 2])
        self.assertEqual(ctx_adapt, "Bridge fact one. Bridge fact two.\n\nAnswer core.")

        ctx_full, _, order_full = assemble_context(candidates, scores_soft, VARIANT_PRESETS["exit_full"])
        self.assertEqual(order_full, [2, 0])
        self.assertEqual(ctx_full, "Doc Two\nAnswer core.\n\nDoc Zero\nBridge fact one. Bridge fact two.")

        # Case 2: Only Doc 2 passes tau=0.5; all other docs < soft_threshold (0.25) -> fallback to top-1 sentence of best remaining doc (Doc 1, score 0.22).
        scores_low = [0.10, 0.15, 0.12, 0.22, 0.10, 0.88]
        ctx_low, _, order_low = assemble_context(candidates, scores_low, VARIANT_PRESETS["exit_full"])
        self.assertEqual(order_low, [2, 1])
        self.assertEqual(ctx_low, "Doc Two\nAnswer core.\n\nUntitle strong.")

    def test_threshold_override_empty_context_and_min_sentences_fallback(self) -> None:
        candidates = prepare_candidates(self.documents, _simple_split)
        scores = [0.10, 0.35, 0.05, 0.42, 0.15, 0.20]

        ctx_empty, _, order_empty = assemble_context(candidates, scores, VARIANT_PRESETS["exit"])
        self.assertEqual(ctx_empty, "")
        self.assertEqual(order_empty, [])

        lower_tau = resolve_variant_config("exit", threshold=0.35)
        ctx_lower, _, order_lower = assemble_context(candidates, scores, lower_tau)
        self.assertEqual(order_lower, [0, 1])
        self.assertEqual(ctx_lower, "Bridge fact two.\n\nUntitle strong.")

        anti_empty = resolve_variant_config("exit", min_sentences_fallback=2)
        ctx_fb, _, order_fb = assemble_context(candidates, scores, anti_empty)
        self.assertEqual(order_fb, [0, 1])
        self.assertEqual(ctx_fb, "Bridge fact two.\n\nUntitle strong.")

        with self.assertRaises(ValueError):
            resolve_variant_config("unknown_preset")
        with self.assertRaises(ValueError):
            EXITVariantConfig(threshold=1.2)
        with self.assertRaises(ValueError):
            EXITVariantConfig(min_docs=-1)

    def test_stage1_dedup_scoped_by_title_and_skips_empty_chunks(self) -> None:
        docs = [
            Document("d0", "18th Awards", "It was hosted by John Waters.   Extra fact.", 5.0),
            Document("d1", "18th awards", "It was hosted by John Waters.", 4.0),
            Document("d2", "20th Awards", "It was hosted by John Waters.", 3.0),
            Document("d3", "", "Untitled note.", 2.0),
            Document("d4", "", "Untitled note.", 1.0),
        ]
        candidates = prepare_candidates(docs, _simple_split)
        scores = [0.60, 0.70, 0.90, 0.85, 0.80, 0.75]

        # deduplicate_sentences=True, group_by_title=False:
        # - d1 duplicate under same case-insensitive title is dropped -> d1 omitted (no dangling title)
        # - d2 identical sentence under DIFFERENT title is PRESERVED
        # - d4 duplicate untitled sentence is dropped
        cfg_dedup = resolve_variant_config("exit_dedup", include_title=True)
        ctx, _, order = assemble_context(candidates, scores, cfg_dedup)
        self.assertEqual(order, [0, 2, 3])
        self.assertEqual(
            ctx,
            "18th Awards\nIt was hosted by John Waters. Extra fact.\n\n"
            "20th Awards\nIt was hosted by John Waters.\n\n"
            "Untitled note.",
        )

    def test_stage1_group_by_title_max_score_before_dedup_and_untitled_separate(self) -> None:
        docs = [
            Document("d0", "Alpha", "First shared. Alpha detail one.", 5.0),
            Document("d1", "Beta", "Beta main fact.", 4.0),
            Document("d2", "alpha", "First shared. Alpha detail two.", 3.0),
            Document("d3", "", "Untitled A.", 2.0),
            Document("d4", "", "Untitled B.", 1.0),
        ]
        candidates = prepare_candidates(docs, _simple_split)
        # d0 has max 0.60, d2 (same title "alpha") has 0.95 on the DUPLICATE sentence "First shared."
        # and 0.55 on "Alpha detail two." -> group max_score MUST be 0.95 (computed BEFORE dedup),
        # so Alpha group ranks BEFORE Beta (0.80), preserving (doc_idx, sent_idx) order inside Alpha.
        scores = [0.60, 0.58, 0.80, 0.95, 0.55, 0.70, 0.65]

        ctx, _, order = assemble_context(candidates, scores, VARIANT_PRESETS["exit_stage1"])
        self.assertEqual(order, [0, 1, 3, 4])
        self.assertEqual(
            ctx,
            "Alpha\nFirst shared. Alpha detail one. Alpha detail two.\n\n"
            "Beta\nBeta main fact.\n\n"
            "Untitled A.\n\n"
            "Untitled B.",
        )

        # Without reranking: exit_title_dedup keeps rep_doc_idx order [0, 1, 3, 4]
        ctx_no_rr, _, order_no_rr = assemble_context(candidates, scores, VARIANT_PRESETS["exit_title_dedup"])
        self.assertEqual(order_no_rr, [0, 1, 3, 4])
        self.assertEqual(ctx_no_rr, ctx)

        # Now flip Beta to 0.98 -> Beta ranks first under exit_stage1, Alpha stays first under exit_title_dedup
        scores_beta_top = [0.60, 0.58, 0.98, 0.95, 0.55, 0.70, 0.65]
        ctx_rr, _, order_rr = assemble_context(candidates, scores_beta_top, VARIANT_PRESETS["exit_stage1"])
        self.assertEqual(order_rr, [1, 0, 3, 4])
        self.assertTrue(ctx_rr.startswith("Beta\nBeta main fact.\n\nAlpha\nFirst shared."))


class EXITMethodAndCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.docs = [
            Document("p0", "Eiffel Tower", "Built in 1889. Located in Paris.", 3.0),
            Document("p1", "France", "Capital city is Paris. Uses the Euro.", 2.0),
            Document("p2", "Noise", "Unrelated trivia.", 1.0),
        ]
        self.raw_qa = self.root / "raw_hqa.jsonl"
        self.rows = [
            {
                "_id": "q1",
                "question": "Where is the Eiffel Tower?",
                "answer": "Paris",
                "ctxs": [vars(doc) for doc in self.docs],
            },
            {
                "_id": "q2",
                "question": "What is the capital of France?",
                "answers": ["Paris"],
                "ctxs": [vars(doc) for doc in self.docs],
            },
        ]
        self.raw_qa.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")

    def test_save_scores_dedup_and_cached_replay_roundtrip(self) -> None:
        scorer = FakeScorer(
            {"Located in Paris.": 0.91, "Capital city is Paris.": 0.35, "Built in 1889.": 0.20},
            default=0.05,
        )
        cache_path = self.root / "scores.jsonl"
        live = EXITMethod(
            scorer,
            VARIANT_PRESETS["exit"],
            sentence_splitter=_simple_split,
            save_scores_path=cache_path,
        )
        out1 = live("Where is the Eiffel Tower?", self.docs)
        out2 = live("Where is the Eiffel Tower?", self.docs)
        self.assertEqual(out1, "Located in Paris.")
        self.assertEqual(out2, out1)
        lines = [line for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)

        for preset_name in ("exit", "exit_title", "exit_title_rerank", "exit_full"):
            cfg = VARIANT_PRESETS[preset_name]
            expected = EXITMethod(scorer, cfg, sentence_splitter=_simple_split)("Where is the Eiffel Tower?", self.docs)
            replayed = CachedScoreEXITMethod(cache_path, cfg)("Where is the Eiffel Tower?", self.docs)
            self.assertEqual(replayed, expected, f"mismatch for preset {preset_name}")

    def test_legacy_kaggle_compressed_parts_and_top_k_slicing(self) -> None:
        part0 = self.root / "part0" / "compressed_repo.jsonl"
        part1 = self.root / "part1" / "compressed_repo.jsonl"
        part0.parent.mkdir()
        part1.parent.mkdir()
        part0.write_text(
            json.dumps(
                {
                    "id": "q1",
                    "query": "Where is the Eiffel Tower?",
                    "answers": ["Paris"],
                    "sentences": [
                        "Built in 1889.",
                        "Located in Paris.",
                        "Capital city is Paris.",
                        "Uses the Euro.",
                        "Unrelated trivia.",
                    ],
                    "relevance_scores": [0.15, 0.85, 0.32, 0.10, 0.95],
                    "sentence_keys": [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0]],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        part1.write_text(
            json.dumps(
                {
                    "id": "q2",
                    "query": "What is the capital of France?",
                    "answers": ["Paris"],
                    "sentences": ["Capital city is Paris."],
                    "relevance_scores": [0.97],
                    "sentence_keys": [[1, 0]],
                }
            )
            + "\n",
            encoding="utf-8",
        )

        # top_k=2 excludes doc_idx=2 ("Unrelated trivia.", score 0.95) even though it was in cache.
        method = CachedScoreEXITMethod([part0, part1], VARIANT_PRESETS["exit_full"], source_label="kaggle_repo")
        ctx_top2 = method("Where is the Eiffel Tower?", self.docs[:2])
        self.assertEqual(ctx_top2, "Eiffel Tower\nLocated in Paris.\n\nFrance\nCapital city is Paris.")
        self.assertEqual(method("What is the capital of France?", self.docs[:2]), "France\nCapital city is Paris.")

        bad_cache = self.root / "bad.jsonl"
        bad_cache.write_text(
            json.dumps(
                {
                    "query": "Bad?",
                    "sentences": ["A."],
                    "relevance_scores": [0.5],
                    "document_indices": [-1],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            CachedScoreEXITMethod(bad_cache, VARIANT_PRESETS["exit"])

    def test_cli_cached_scores_resume_and_live_save_scores(self) -> None:
        imported = self.root / "hotpotqa-dev-top20.jsonl"
        import_qa(self.raw_qa, imported, dataset="hotpotqa", split="dev")

        # 1) Live CLI path with FakeScorer + --save_scores
        fake_scorer = FakeScorer({"Located in Paris.": 0.90, "Capital city is Paris.": 0.88}, default=0.10)
        saved_scores = self.root / "saved_scores.jsonl"
        out_live = self.root / "out_live"
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.dict(reader_package.__dict__, {"TransformersReader": FakeReader}),
            patch.object(exit_package, "EXITGemmaScorer", return_value=fake_scorer),
            patch("methods.exit.compressor.make_spacy_splitter", return_value=_simple_split),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = run_exit.main(
                [
                    "--input",
                    str(imported),
                    "--output_dir",
                    str(out_live),
                    "--reader_model",
                    "fixture",
                    "--top_k",
                    "3",
                    "--variant",
                    "exit_title_rerank",
                    "--save_scores",
                    str(saved_scores),
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary["dataset"], "hotpotqa")
        self.assertEqual(summary["method"]["name"], "exit_title_rerank")
        self.assertEqual(summary["metrics_percent"]["exact_match"], 100.0)
        self.assertTrue(saved_scores.is_file())

        # 2) Cached-score CLI path with --threshold override + --resume
        out_cached = self.root / "out_cached"
        args = [
            "--input",
            str(imported),
            "--output_dir",
            str(out_cached),
            "--reader_model",
            "fixture",
            "--top_k",
            "3",
            "--variant",
            "exit_full",
            "--threshold",
            "0.45",
            "--method_name",
            "exit_full_t45",
            "--scores_cache",
            str(saved_scores),
            "--resume",
        ]
        for _ in range(2):
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                patch.dict(reader_package.__dict__, {"TransformersReader": FakeReader}),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                code = run_exit.main(args)
            self.assertEqual(code, 0, stderr.getvalue())
            resumed_summary = json.loads(stdout.getvalue())
            self.assertEqual(resumed_summary["examples"], 2)
            self.assertEqual(resumed_summary["method"]["name"], "exit_full_t45")
            self.assertEqual(resumed_summary["method"]["config"]["variant"]["threshold"], 0.45)

        manifest = json.loads((out_cached / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["pipeline"]["method"]["name"], "exit_full_t45")
        self.assertEqual(manifest["pipeline"]["method"]["config"]["variant"]["threshold"], 0.45)

        # 2b) Stage 1 preset & explicit CLI overrides (--no-group_by_title)
        out_stage1 = self.root / "out_stage1"
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.dict(reader_package.__dict__, {"TransformersReader": FakeReader}),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = run_exit.main(
                [
                    "--input",
                    str(imported),
                    "--output_dir",
                    str(out_stage1),
                    "--reader_model",
                    "fixture",
                    "--top_k",
                    "3",
                    "--variant",
                    "exit_stage1",
                    "--no-group_by_title",
                    "--scores_cache",
                    str(saved_scores),
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        s1_summary = json.loads(stdout.getvalue())
        self.assertEqual(s1_summary["method"]["name"], "exit_stage1")
        s1_variant = s1_summary["method"]["config"]["variant"]
        self.assertTrue(s1_variant["include_title"])
        self.assertTrue(s1_variant["deduplicate_sentences"])
        self.assertTrue(s1_variant["rerank_by_max_score"])
        self.assertFalse(s1_variant["group_by_title"])
        s1_manifest = json.loads((out_stage1 / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(s1_manifest["pipeline"]["method"]["config"]["variant"], s1_variant)

        # 3) CLI validation guards
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = run_exit.main(
                [
                    "--mode",
                    "live",
                    "--input",
                    str(imported),
                    "--output_dir",
                    str(self.root / "bad_live"),
                    "--reader_model",
                    "fixture",
                    "--index_dir",
                    "idx",
                    "--passages",
                    "psg",
                    "--scores_cache",
                    str(saved_scores),
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("cached mode", stderr.getvalue())

    def test_imports_and_cli_help_without_optional_dependencies(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import methods.exit; "
            "assert not {'torch', 'transformers', 'peft', 'spacy', 'faiss', 'numpy'} & sys.modules.keys()"
        )
        result = subprocess.run(
            [sys.executable, "-S", "-c", code, str(repo_root)],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        help_result = subprocess.run(
            [sys.executable, "-S", str(repo_root / "run_exit.py"), "--help"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--variant", help_result.stdout)
        self.assertIn("--scores_cache", help_result.stdout)
        self.assertIn("--prefix_cache", help_result.stdout)

        parser = run_exit.build_parser()
        parsed_on = parser.parse_args(
            ["--input", "a.jsonl", "--output_dir", "out", "--reader_model", "m", "--prefix_cache"]
        )
        self.assertTrue(parsed_on.prefix_cache)
        parsed_default = parser.parse_args(
            ["--input", "a.jsonl", "--output_dir", "out", "--reader_model", "m"]
        )
        self.assertFalse(parsed_default.prefix_cache)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None,
        "requires torch and transformers",
    )
    def test_prefix_cache_matches_full_scoring_on_tiny_gemma(self) -> None:
        import torch
        from transformers import GemmaConfig, GemmaForCausalLM

        torch.manual_seed(0)
        vocab_size = 128
        config = GemmaConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=256,
        )
        model = GemmaForCausalLM(config).eval()

        class TinyCharTokenizer:
            pad_token_id = 0
            bos_token_id = 1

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
                encoded = []
                for text in items:
                    ids = [((ord(ch) % (vocab_size - 4)) + 4) for ch in text]
                    if add_special_tokens:
                        ids = [self.bos_token_id] + ids
                    encoded.append(ids)
                if single and return_tensors is None:
                    out = {"input_ids": encoded[0]}
                    if return_attention_mask:
                        out["attention_mask"] = [1] * len(encoded[0])
                    return out
                max_len = max(len(ids) for ids in encoded)
                padded, masks = [], []
                for ids in encoded:
                    pad_len = max_len - len(ids) if padding else 0
                    padded.append([self.pad_token_id] * pad_len + ids)
                    masks.append([0] * pad_len + [1] * len(ids))
                out = {"input_ids": padded}
                if return_attention_mask:
                    out["attention_mask"] = masks
                if return_tensors == "pt":
                    out = {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}
                return out

        def _make_scorer(use_prefix_cache: bool) -> EXITGemmaScorer:
            scorer = object.__new__(EXITGemmaScorer)
            scorer._torch = torch
            scorer.model = model
            scorer.tokenizer = TinyCharTokenizer()
            scorer.device = torch.device("cpu")
            scorer.batch_size = 2  # Force multiple chunks per shared prefix
            scorer.yes_token_id = 2
            scorer.no_token_id = 3
            scorer.max_input_tokens = 256
            scorer.label_mass_warning_threshold = 0.0
            scorer._warned_label_mass = True
            scorer.use_prefix_cache = use_prefix_cache
            return scorer

        triples = [
            ("Q?", "Doc A", "Short."),
            ("Q?", "Doc A", "A medium length sentence here."),
            ("Q?", "Doc A", "Third."),
            ("Q?", "Doc A", "Fourth sentence with extra words to vary padding."),
            ("Q?", "Doc A", "Fifth!"),
            ("Q?", "Singleton Doc", "Only one sentence in this doc."),
            ("Q?", "Doc B", "B one."),
            ("Q?", "Doc B", "B two is slightly longer."),
        ]

        ref_scores = _make_scorer(False).score_prompt_triples(triples)
        cached_scores = _make_scorer(True).score_prompt_triples(triples)
        self.assertEqual(len(cached_scores), len(ref_scores))
        max_diff = max(abs(a - b) for a, b in zip(ref_scores, cached_scores))
        self.assertLess(max_diff, 1e-4, f"prefix cache diverged: max_diff={max_diff}")


if __name__ == "__main__":
    unittest.main()

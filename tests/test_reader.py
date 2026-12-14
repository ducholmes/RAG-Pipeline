"""Offline reader checks: exact prompts, token accounting and tiny causal LM."""

import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from rag_pipeline import Document
from rag_pipeline.reader import QA_PROMPT_TEMPLATE, build_qa_prompt, format_context


HAS_READER = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "tokenizers"))
if HAS_READER:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from rag_pipeline.reader import TransformersReader
    import rag_pipeline.reader.transformers as reader_module


class ReaderPromptTests(unittest.TestCase):
    def test_context_exact_format_and_source_unchanged(self):
        documents = [
            Document("01", "Title", "  alpha\nbeta  ", .9),
            {"id": "02", "title": None, "text": "gamma", "score": 1.2},
            {"text": "delta"},
        ]
        before = deepcopy(documents)
        self.assertEqual(format_context(documents), "Title\n  alpha\nbeta  \n\ngamma\n\ndelta")
        self.assertEqual(documents, before)
        self.assertEqual(format_context([]), "")

    def test_invalid_passages(self):
        for documents in ("alpha", {}, [None], [{"title": 3, "text": "alpha"}], [{"text": " "}], [{"title": "Title"}]):
            with self.subTest(documents=documents), self.assertRaises(ValueError):
                format_context(documents)

    def test_prompt_preserves_question_context_and_uses_no_system_role(self):
        question, context = "  Who wrote it?  ", "alpha {question}\nbeta"
        self.assertEqual(build_qa_prompt(question, context), QA_PROMPT_TEMPLATE.format(question=question, context=context))
        self.assertTrue(build_qa_prompt(question, "").endswith(f"Query: {question}\nAnswer:"))
        self.assertEqual(build_qa_prompt("Q", "C", "{{example}}\n{question}\n{context}"), "{example}\nQ\nC")

    def test_invalid_templates_and_inputs(self):
        for template in (None, "", "{question}", "{context}", "{question} {context} {answer}", "{question.foo} {context}", "{question!r} {context}", "{question:10} {context}", "{question} {context"):
            with self.subTest(template=template), self.assertRaises(ValueError):
                build_qa_prompt("Q", "C", template)
        for question, context in (("", "C"), ("  ", "C"), (None, "C"), ("Q", None)):
            with self.subTest(question=question, context=context), self.assertRaises(ValueError):
                build_qa_prompt(question, context)

    def test_default_matches_actual_exit_prompt(self):
        path = Path(__file__).resolve().parents[2] / "EXIT-RAG" / "compressors" / "baselines" / "exit" / "core.py"
        if not path.is_file():
            self.skipTest("neighboring EXIT checkout not present")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "QA_PROMPT_TEMPLATE" for target in node.targets))
        template = ast.literal_eval(assignment.value)
        self.assertEqual(build_qa_prompt("question", "context"), template.format(query="question", context="context"))


def save_tiny_reader(path):
    """A local GPT-2 with a word-level tokenizer and explicit chat template."""
    words = [
        "[UNK]", "[BOS]", "[EOS]", "[EOT]", "alpha", "beta", "answer", "user", "assistant",
        "Context", "information", "is", "below", ".", "-", "Given", "the", "context", "and",
        "not", "prior", "knowledge", ",", "query", "Do", "provide", "any", "explanation",
        "Query", ":", "Answer", "Who", "wrote", "it", "?", "Title", "C", "Q", "custom",
    ]
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]", special_tokens=[("[BOS]", 1), ("[EOS]", 2)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]",
        additional_special_tokens=["[EOT]"], model_max_length=256,
    )
    tokenizer.chat_template = "{{ bos_token }}{% for message in messages %}{{ message['role'] }}\n{{ message['content'] }}{{ eos_token }}{% endfor %}{% if add_generation_prompt %}\nassistant\n{% endif %}"
    torch.manual_seed(42)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=len(tokenizer), n_positions=256, n_embd=16, n_layer=1, n_head=2,
        bos_token_id=1, eos_token_id=2,
    ))
    model.generation_config.eos_token_id = [2, 3]
    # Exercise inherited beam settings and per-call sampling/stop overrides.
    model.generation_config.num_beams = 2
    model.generation_config.repetition_penalty = 1.2
    model.generation_config.do_sample = True
    model.generation_config.temperature = .7
    model.generation_config.top_p = .9
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


@unittest.skipUnless(HAS_READER, 'install ".[reader]" to run model reader tests')
class TransformersReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        cls.checkpoint = Path(cls.directory.name) / "model"
        save_tiny_reader(cls.checkpoint)

    def setUp(self):
        self.reader = TransformersReader(self.checkpoint, device="cpu", max_new_tokens=4, local_files_only=True)

    def fake_generate(self, *, input_ids, attention_mask, max_new_tokens, pad_token_id, eos_token_id, do_sample):
        self.assertFalse(torch.is_grad_enabled())
        self.assertTrue(torch.is_inference_mode_enabled())
        self.assertFalse(self.reader.model.training)
        self.assertFalse(do_sample)
        self.assertEqual(eos_token_id, 2)
        self.assertEqual(pad_token_id, 2)
        suffix = input_ids.new_tensor([[6, 3]])  # answer followed by EOT
        return torch.cat((input_ids, suffix), dim=1)

    def test_real_generation_inherits_model_config_and_metadata_records_overrides(self):
        saved = self.reader.model.generation_config
        before = deepcopy(saved.to_dict())
        first = self.reader.generate_answer("Who wrote it?", "Title\nalpha beta")
        second = self.reader.generate_answer("Who wrote it?", "Title\nalpha beta")
        self.assertEqual({k: v for k, v in first.items() if k != "reading_time"}, {k: v for k, v in second.items() if k != "reading_time"})
        self.assertGreater(first["prompt_tokens"], first["context_tokens"])
        self.assertTrue(1 <= first["output_tokens"] <= 4)
        self.assertGreaterEqual(first["reading_time"], 0)
        metadata = self.reader.metadata
        self.assertEqual(metadata["dtype"], "float32")
        self.assertEqual(metadata["device"], "cpu")
        self.assertFalse(metadata["generation"]["do_sample"])
        self.assertEqual(metadata["generation"]["num_beams"], 2)
        self.assertEqual(metadata["generation"]["repetition_penalty"], 1.2)
        self.assertEqual(metadata["generation"]["eos_token_id"], 2)
        self.assertEqual(metadata["generation"]["pad_token_id"], 2)
        self.assertEqual(metadata["tokenizer"]["chat_template"], self.reader.chat_template)
        self.assertIs(self.reader.model.generation_config, saved)
        self.assertEqual(saved.to_dict(), before)
        json.dumps(metadata, allow_nan=False)

    def test_exact_token_counts_single_special_insertion_and_decode_suffix(self):
        question, context = " Who wrote it? ", "alpha beta"
        tokenizer = self.reader.tokenizer
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": build_qa_prompt(question, context)}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        with patch.object(self.reader.model, "generate", side_effect=self.fake_generate) as generate, patch.object(tokenizer, "apply_chat_template", wraps=tokenizer.apply_chat_template) as chat:
            self.reader.model.train()
            result = self.reader.generate_answer(question, context)
        self.assertEqual(result["answer"], "answer")
        self.assertEqual(result["output_tokens"], 2)
        self.assertEqual(result["context_tokens"], 2)
        self.assertEqual(result["prompt_tokens"], len(ids))
        actual_ids = generate.call_args.kwargs["input_ids"][0].tolist()
        self.assertEqual(actual_ids, ids)
        self.assertEqual(actual_ids.count(tokenizer.bos_token_id), 1)
        self.assertEqual(chat.call_args.args[0], [{"role": "user", "content": build_qa_prompt(question, context)}])

    def test_actual_generation_uses_tokenizer_eos_not_model_eot_list(self):
        for token_id, expected_tokens in ((2, 1), (3, self.reader.max_new_tokens)):
            with self.subTest(token_id=token_id):
                def force_token(hidden):
                    logits = hidden.new_full((*hidden.shape[:-1], self.reader.model.config.vocab_size), -100.)
                    logits[..., token_id] = 100.
                    return logits
                with patch.object(self.reader.model.lm_head, "forward", side_effect=force_token):
                    result = self.reader.generate_answer("Q", "C")
                self.assertEqual(result["output_tokens"], expected_tokens)
                self.assertEqual(result["answer"], "")

    def test_custom_prompt_and_empty_context(self):
        reader = TransformersReader(
            self.checkpoint, device="cpu", max_new_tokens=2, local_files_only=True,
            prompt_template="custom\n{context}\n{question}",
        )
        with patch.object(reader.model, "generate", side_effect=self.fake_generate), patch.object(reader.tokenizer, "apply_chat_template", wraps=reader.tokenizer.apply_chat_template) as chat:
            result = reader.generate_answer(" Q ", "")
        self.assertEqual(chat.call_args.args[0], [{"role": "user", "content": "custom\n\n Q "}])
        self.assertEqual(result["context_tokens"], 0)

    def test_overflow_and_invalid_inputs_do_not_generate(self):
        with patch.object(self.reader.model, "generate") as generate:
            for question, context in (("", "C"), (" ", "C"), (None, "C"), ("Q", None)):
                with self.subTest(question=question, context=context), self.assertRaises(ValueError):
                    self.reader.generate_answer(question, context)
            self.reader.tokenizer.model_max_length = 5
            with self.assertRaisesRegex(ValueError, "not truncated"):
                self.reader.generate_answer("Q", "alpha " * 30)
            generate.assert_not_called()

    def test_latency_sync_decode_and_context_count_scope(self):
        events = []
        times = iter([10., 10.25])
        decode = self.reader.tokenizer.decode
        encode = self.reader.tokenizer.encode
        def clock():
            events.append("clock")
            return next(times)
        def generate(**kwargs):
            events.append("generate")
            return self.fake_generate(**kwargs)
        def decoded(*args, **kwargs):
            events.append("decode")
            return decode(*args, **kwargs)
        def encoded(*args, **kwargs):
            events.append("count_context")
            return encode(*args, **kwargs)
        with patch.object(self.reader, "_synchronize_cuda", side_effect=lambda: events.append("sync")), patch.object(reader_module.time, "perf_counter", side_effect=clock), patch.object(self.reader.model, "generate", side_effect=generate), patch.object(self.reader.tokenizer, "decode", side_effect=decoded), patch.object(self.reader.tokenizer, "encode", side_effect=encoded):
            result = self.reader.generate_answer("Q", "alpha")
        self.assertEqual(result["reading_time"], .25)
        self.assertEqual(events, ["sync", "clock", "generate", "sync", "decode", "clock", "count_context"])

    def test_invalid_runtime_choices_fail_before_loading(self):
        cases = [
            {"max_new_tokens": 0}, {"max_new_tokens": True}, {"prompt_template": "{question}"},
        ]
        with patch.object(reader_module.AutoConfig, "from_pretrained", side_effect=AssertionError("unexpected load")):
            for options in cases:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    TransformersReader(self.checkpoint, **options)

    def test_missing_chat_template_fails_but_unknown_context_limit_is_allowed(self):
        tokenizer = deepcopy(self.reader.tokenizer)
        tokenizer.chat_template = None
        with patch.object(reader_module.AutoTokenizer, "from_pretrained", return_value=tokenizer), patch.object(reader_module.AutoModelForCausalLM, "from_pretrained") as load:
            with self.assertRaisesRegex(ValueError, "chat template"):
                TransformersReader(self.checkpoint, device="cpu")
            load.assert_not_called()
        tokenizer.chat_template = self.reader.chat_template
        tokenizer.model_max_length = 10**30
        with patch.object(self.reader.model.config, "n_positions", None), patch.object(reader_module.AutoTokenizer, "from_pretrained", return_value=tokenizer), patch.object(reader_module.AutoModelForCausalLM, "from_pretrained", return_value=self.reader.model):
            reader = TransformersReader(self.checkpoint, device="cpu", local_files_only=True)
            self.assertIsNone(reader.max_context_length)
            self.assertIsNone(reader.metadata["max_context_length"])
            with patch.object(reader.model, "generate", side_effect=self.fake_generate):
                self.assertEqual(reader.generate_answer("Q", "C")["answer"], "answer")

    def test_hub_revision_is_pinned_for_tokenizer_and_weights(self):
        config = deepcopy(self.reader.model.config)
        config._commit_hash = "abc123"
        tokenizer = deepcopy(self.reader.tokenizer)
        tokenizer.init_kwargs["_commit_hash"] = "abc123"
        with patch.object(reader_module.AutoConfig, "from_pretrained", return_value=config) as config_load, patch.object(reader_module.AutoTokenizer, "from_pretrained", return_value=tokenizer) as tokenizer_load, patch.object(reader_module.AutoModelForCausalLM, "from_pretrained", return_value=self.reader.model) as model_load:
            reader = TransformersReader("org/model", device="cpu", revision="branch", cache_dir="cache", local_files_only=True)
        self.assertEqual(config_load.call_args.kwargs["revision"], "branch")
        for call in (tokenizer_load.call_args, model_load.call_args):
            self.assertEqual(call.kwargs["revision"], "abc123")
            self.assertTrue(call.kwargs["local_files_only"])
            self.assertEqual(call.kwargs["cache_dir"], "cache")
        self.assertEqual(reader.metadata["requested_revision"], "branch")
        self.assertEqual(reader.metadata["resolved_revision"], "abc123")

    def test_exit_device_map_dtype_selection_and_all_gpu_sync(self):
        # This checks routing only. It does not run CUDA kernels.
        for device in (None, "cpu", "cuda:0"):
            with self.subTest(device=device):
                model = Mock()
                model.parameters.return_value = iter([torch.empty(1)])
                with patch.object(reader_module.AutoModelForCausalLM, "from_pretrained", return_value=model) as load:
                    options = {} if device is None else {"device": device}
                    reader = TransformersReader(self.checkpoint, local_files_only=True, **options)
                self.assertEqual(load.call_args.kwargs["device_map"], "auto" if device is None else {"": device})
                if device == "cpu":
                    self.assertNotIn("torch_dtype", load.call_args.kwargs)
                else:
                    self.assertEqual(load.call_args.kwargs["torch_dtype"], torch.float16)
                model.to.assert_not_called()
                with patch.object(torch.cuda, "is_available", return_value=True), patch.object(torch.cuda, "device_count", return_value=2), patch.object(torch.cuda, "synchronize") as synchronize:
                    reader._synchronize_cuda()
                self.assertEqual(synchronize.call_args_list, [call(0), call(1)])
                with patch.object(torch.cuda, "is_available", return_value=False), patch.object(torch.cuda, "synchronize") as synchronize:
                    reader._synchronize_cuda()
                synchronize.assert_not_called()

    def test_import_from_other_project_without_index_dependencies(self):
        code = """
import sys, importlib.util
# Transformers probes find_spec for optional packages at import time. Simulate
# absent FAISS while still allowing those capability probes.
find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, *args, **kwargs: None if name.split('.')[0] == 'faiss' else find_spec(name, *args, **kwargs)
from rag_pipeline.reader import TransformersReader
reader = TransformersReader(sys.argv[1], device="cpu", max_new_tokens=2, local_files_only=True)
result = reader.generate_answer('Q', '')
assert result['context_tokens'] == 0
assert 'faiss' not in sys.modules
"""
        result = subprocess.run([sys.executable, "-I", "-c", code, str(self.checkpoint)], cwd=self.directory.name, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(HAS_READER and torch.cuda.is_available(), "requires real CUDA")
    def test_real_cuda_generation(self):
        reader = TransformersReader(self.checkpoint, device="cuda:0", max_new_tokens=2, local_files_only=True)
        result = reader.generate_answer("Q", "alpha")
        self.assertGreaterEqual(result["reading_time"], 0)
        self.assertEqual(reader.metadata["device"], "cuda:0")
        self.assertEqual(reader.metadata["dtype"], "float16")


if __name__ == "__main__":
    unittest.main()

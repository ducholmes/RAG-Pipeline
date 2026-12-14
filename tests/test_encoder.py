"""Offline encoder checks: real tiny BERT/tokenizer, no checkpoint downloads."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HAS_RETRIEVAL = all(importlib.util.find_spec(name) is not None for name in ("numpy", "torch", "transformers"))
if HAS_RETRIEVAL:
    import numpy as np
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast, XLMRobertaConfig

    from rag_pipeline import Document
    from rag_pipeline.retrieval import Contriever, DenseEncoderModel, load_retriever
    from rag_pipeline.retrieval.contriever import XLMRetriever
    from rag_pipeline.retrieval.normalize_text import normalize


@unittest.skipUnless(HAS_RETRIEVAL, 'install ".[retrieval]" to run encoder tests')
class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alpha", "beta", "gamma", "Title", "ALPHA", "BETA", "title", ".", "-", '"']
        path = self.root / "vocab.txt"
        path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
        self.tokenizer = BertTokenizerFast(
            vocab_file=str(path), do_lower_case=False, model_max_length=32,
        )
        torch.manual_seed(42)
        self.config = BertConfig(
            vocab_size=len(vocab), hidden_size=12, num_hidden_layers=1,
            num_attention_heads=3, intermediate_size=16, max_position_embeddings=32,
            hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2,
        )
        self.model = Contriever(self.config)
        self.model.eval()
        self.encoder = DenseEncoderModel(self.model, doc_encoder=self.model, tokenizer=self.tokenizer, max_length=16)

    def test_masked_pooling_excludes_padding_and_preserves_hidden_dtype(self):
        hidden = torch.tensor([[[60000., 2.], [60000., 4.], [2000., 1000.]]], dtype=torch.float16)
        with patch.object(BertModel, "forward", return_value=SimpleNamespace(last_hidden_state=hidden)):
            result = self.model(input_ids=torch.tensor([[1, 2, 0]]), attention_mask=torch.tensor([[1, 1, 0]]))
        self.assertEqual(result.dtype, torch.float16)
        torch.testing.assert_close(result, torch.tensor([[float("inf"), 3.]], dtype=torch.float16))

    def test_pooling_normalization_and_cls(self):
        hidden = torch.tensor([[[3., 4.], [3., 4.], [500., 500.]]])
        inputs = {"input_ids": torch.tensor([[1, 2, 0]]), "attention_mask": torch.tensor([[1, 1, 0]])}
        with patch.object(BertModel, "forward", return_value=SimpleNamespace(last_hidden_state=hidden)):
            result = self.model(**inputs, normalize=True)
            torch.testing.assert_close(result, torch.tensor([[0.6, 0.8]]))
            self.model.config.pooling = "cls"
            torch.testing.assert_close(self.model(**inputs), hidden[:, 0])
        with self.assertRaisesRegex(ValueError, "unmasked"):
            self.model(input_ids=torch.tensor([[0, 0]]), attention_mask=torch.tensor([[0, 0]]))

    def test_real_bert_query_is_invariant_to_batch_padding(self):
        single = self.encoder.encode_queries(["alpha"], batch_size=1)
        padded = self.encoder.encode_queries(["alpha", "beta gamma beta gamma"], batch_size=2)
        np.testing.assert_allclose(single[0], padded[0], rtol=1e-5, atol=1e-6)
        self.assertEqual(padded.shape, (2, 12))
        self.assertEqual(padded.dtype, np.float32)
        self.assertTrue(padded.flags.c_contiguous)

    def test_no_grad_preserves_caller_model_mode(self):
        original_forward = self.model.forward
        states = []

        def forward(**kwargs):
            states.append((self.model.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
            return original_forward(**kwargs)

        with patch.object(self.model, "forward", side_effect=forward):
            first = self.encoder.encode_queries(["alpha beta"], batch_size=128)
            second = self.encoder.encode_queries(["alpha beta"], batch_size=128)
            self.model.train()
            self.encoder.encode_queries(["alpha beta"], batch_size=128)
        self.assertEqual(states, [(False, False, False), (False, False, False), (True, False, False)])
        np.testing.assert_array_equal(first, second)

    def test_corpus_formatting_and_preprocessing_match_reference(self):
        encoder = DenseEncoderModel(
            self.model, doc_encoder=self.model, tokenizer=self.tokenizer, max_length=16,
            normalize_text=True, lower_case=True,
        )
        document = Document("001", "“ALPHA” —", "BETA…\u0001")
        with patch.object(self.tokenizer, "batch_encode_plus", wraps=self.tokenizer.batch_encode_plus) as tokenize:
            encoder.encode_corpus([document, {"text": "gamma", "title": ""}], batch_size=128)
        self.assertEqual(tokenize.call_args.args[0], ['"alpha" - beta...', "gamma"])
        self.assertEqual(document, Document("001", "“ALPHA” —", "BETA…\u0001"))
        kwargs = tokenize.call_args.kwargs
        self.assertEqual(kwargs["max_length"], 16)
        self.assertTrue(kwargs["padding"])
        self.assertTrue(kwargs["truncation"])
        self.assertTrue(kwargs["add_special_tokens"])
        self.assertEqual(self.tokenizer.padding_side, "right")
        self.assertEqual(self.tokenizer.truncation_side, "right")

    def test_no_preprocessing_or_query_prefix_by_default(self):
        query = "  ALPHA — BETA  "
        with patch.object(self.tokenizer, "batch_encode_plus", wraps=self.tokenizer.batch_encode_plus) as tokenize:
            self.encoder.encode_queries([query], batch_size=128)
        self.assertEqual(tokenize.call_args.args[0], [query])

    def test_normalize_text_retains_reference_transformations(self):
        self.assertEqual(normalize("“A” — B…\u0001⁄C\u00ad"), '"A" - B.../C')

    def test_special_tokens_and_right_truncation(self):
        encoder = DenseEncoderModel(self.model, doc_encoder=self.model, tokenizer=self.tokenizer, max_length=4, add_special_tokens=False)
        captured = []
        original = self.model.forward

        def forward(**kwargs):
            captured.append(kwargs["input_ids"].tolist())
            return original(**kwargs)

        with patch.object(self.model, "forward", side_effect=forward):
            encoder.encode_queries(["alpha beta gamma beta alpha"], batch_size=128)
        self.assertEqual(captured, [[[5, 6, 7, 6]]])

    def test_stream_is_lazy_preserves_ids_and_flushes_last_batch(self):
        consumed = []

        def documents():
            for identifier in ("001", "001", "03"):
                consumed.append(identifier)
                yield Document(identifier, "Title", "alpha beta")

        stream = self.encoder.iter_encode_corpus(documents(), batch_size=2)
        self.assertEqual(consumed, [])
        first_ids, first = next(stream)
        self.assertEqual(consumed, ["001", "001"])
        self.assertEqual(first_ids, ["001", "001"])
        self.assertEqual(first.shape, (2, 12))
        last_ids, last = next(stream)
        self.assertEqual(last_ids, ["03"])
        self.assertEqual(last.shape, (1, 12))
        with self.assertRaises(StopIteration):
            next(stream)

    def test_finite_and_streaming_apis_agree_across_batch_sizes(self):
        documents = [Document(str(i), "Title", text) for i, text in enumerate(("alpha", "beta gamma", "gamma"))]
        finite = self.encoder.encode_corpus(documents, batch_size=1)
        stream = list(self.encoder.iter_encode_corpus(iter(documents), batch_size=2))
        np.testing.assert_allclose(finite, np.concatenate([batch for _, batch in stream]), rtol=1e-5, atol=1e-6)
        dictionaries = [{"title": document.title, "text": document.text} for document in documents]
        np.testing.assert_allclose(finite, self.encoder.encode_corpus(dictionaries, batch_size=3), rtol=1e-5, atol=1e-6)
        distributed = torch.distributed
        for world_size in (2, 4):
            parts = np.array_split(range(len(documents)), world_size)
            for rank in range(world_size):
                with self.subTest(world_size=world_size, rank=rank):
                    def gather(outputs, value):
                        if value.ndim == 1:
                            for output, indices in zip(outputs, parts):
                                output.fill_(len(indices))
                        else:
                            torch.testing.assert_close(value[:len(parts[rank])], torch.from_numpy(finite[parts[rank]]))
                            for output, indices in zip(outputs, parts):
                                output[:len(indices)] = torch.from_numpy(finite[indices])
                    with patch.object(distributed, "is_initialized", return_value=True), patch.object(distributed, "get_world_size", return_value=world_size), patch.object(distributed, "get_rank", return_value=rank), patch.object(distributed, "all_gather_object"), patch.object(distributed, "all_gather", side_effect=gather):
                        result = self.encoder.encode_corpus(documents, batch_size=2)
                    np.testing.assert_allclose(result, finite, rtol=1e-5, atol=1e-6)
                    self.assertEqual(result.dtype, np.float32)

    def test_queries_share_the_same_embedding_space(self):
        np.testing.assert_array_equal(
            self.encoder.encode_queries(["alpha beta"], batch_size=128),
            self.encoder.encode_corpus([{"text": "alpha beta"}], batch_size=128),
        )

    def test_explicit_document_encoder_and_separate_model(self):
        self.assertIs(self.encoder.doc_encoder, self.model)
        query_only = DenseEncoderModel(self.model, tokenizer=self.tokenizer, max_length=16)
        self.assertIsNone(query_only.doc_encoder)
        doc_model = Contriever(deepcopy(self.config))
        doc_model.eval()
        encoder = DenseEncoderModel(self.model, doc_encoder=doc_model, tokenizer=self.tokenizer, max_length=16)
        with patch.object(self.model, "forward", wraps=self.model.forward) as query_forward:
            with patch.object(doc_model, "forward", wraps=doc_model.forward) as doc_forward:
                encoder.encode_corpus([{"text": "alpha"}], batch_size=128)
                self.assertEqual(query_forward.call_count, 0)
                self.assertEqual(doc_forward.call_count, 1)

    def test_normalization_flags_are_independent(self):
        encoder = DenseEncoderModel(self.model, doc_encoder=self.model, tokenizer=self.tokenizer, max_length=16, norm_query=True, norm_doc=False)
        query = encoder.encode_queries(["alpha"], batch_size=128)
        corpus = encoder.encode_corpus([{"text": "alpha"}], batch_size=128)
        np.testing.assert_allclose(np.linalg.norm(query, axis=1), [1.0], rtol=1e-6)
        np.testing.assert_allclose(query, corpus / np.linalg.norm(corpus, axis=1, keepdims=True), rtol=1e-6)
        self.assertFalse(np.allclose(query, corpus))

    def test_empty_inputs_do_not_call_model(self):
        with patch.object(self.model, "forward", side_effect=AssertionError("model should not run")):
            for result in (self.encoder.encode_queries([], batch_size=128), self.encoder.encode_corpus([], batch_size=128)):
                self.assertEqual(result.shape, (0, 12))
                self.assertEqual(result.dtype, np.float32)
            self.assertEqual(list(self.encoder.iter_encode_corpus(iter([]), batch_size=128)), [])

    def test_invalid_arguments_and_entries(self):
        for batch_size in (0, -1, True, 1.5):
            with self.subTest(batch_size=batch_size):
                with self.assertRaises(ValueError):
                    self.encoder.encode_queries(["alpha"], batch_size=batch_size)
                with self.assertRaises(ValueError):
                    list(self.encoder.iter_encode_corpus([], batch_size=batch_size))
        for queries in ("alpha", [""], [" "], [None], iter(["alpha"])):
            with self.subTest(queries=queries), self.assertRaises(ValueError):
                self.encoder.encode_queries(queries, batch_size=128)
        for corpus in (["alpha"], [{"text": ""}], [{"text": "alpha", "title": 1}], {"text": "alpha"}, None):
            with self.subTest(corpus=corpus), self.assertRaises(ValueError):
                self.encoder.encode_corpus(corpus, batch_size=128)
        for record in ({"text": "alpha"}, {"id": True, "text": "alpha"}):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, "id"):
                list(self.encoder.iter_encode_corpus([record], batch_size=128))

    def test_configuration_uses_tokenizer_limits_and_sides_without_overrides(self):
        for length in (0, -1, True, 1.5):
            with self.subTest(length=length), self.assertRaises(ValueError):
                DenseEncoderModel(self.model, doc_encoder=self.model, tokenizer=self.tokenizer, max_length=length)
        for length in (1, 33):
            encoder = DenseEncoderModel(self.model, doc_encoder=self.model, tokenizer=self.tokenizer, max_length=length)
            self.assertEqual(encoder.max_length, length)
        self.tokenizer.model_max_length = 8
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"
        encoder = DenseEncoderModel(self.model, doc_encoder=self.model, tokenizer=self.tokenizer, max_length=9)
        self.assertEqual(encoder.max_length, 9)
        self.assertEqual(self.tokenizer.padding_side, "left")
        self.assertEqual(self.tokenizer.truncation_side, "left")
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            DenseEncoderModel(self.model, doc_encoder=self.model)
        other_config = deepcopy(self.config)
        other_config.hidden_size = 18
        encoder = DenseEncoderModel(self.model, doc_encoder=Contriever(other_config), tokenizer=self.tokenizer)
        self.assertEqual(encoder.doc_encoder.config.hidden_size, 18)

    def test_invalid_model_outputs_are_reported(self):
        with patch.object(self.model, "forward", return_value=torch.zeros((1, 2))):
            with self.assertRaisesRegex(ValueError, "shape"):
                self.encoder.encode_queries(["alpha"], batch_size=128)
        with patch.object(self.model, "forward", return_value=torch.full((1, 12), float("nan"))):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                self.encoder.encode_queries(["alpha"], batch_size=128)
        def remote_error(errors, error):
            errors[:] = [error, "rank 1: inference failed"]
        with patch.object(torch.distributed, "is_initialized", return_value=True), patch.object(torch.distributed, "get_world_size", return_value=2), patch.object(torch.distributed, "get_rank", return_value=0), patch.object(torch.distributed, "all_gather_object", side_effect=remote_error), patch.object(torch.distributed, "all_gather") as gather:
            with self.assertRaisesRegex(RuntimeError, "rank 1: inference failed"):
                self.encoder.encode_queries(["alpha"], batch_size=128)
        gather.assert_not_called()

    def test_metadata_is_serializable_and_describes_actual_settings(self):
        metadata = json.loads(json.dumps(self.encoder.metadata))
        self.assertEqual(metadata["query_encoder"]["dimension"], 12)
        self.assertEqual(metadata["doc_encoder"]["device"], "cpu")
        self.assertEqual(metadata["query_encoder"]["dtype"], "float32")
        self.assertEqual(metadata["max_length"], 16)
        self.assertEqual(metadata["output_dtype"], "float32")
        self.assertEqual(metadata["pooling_dtype"], "model_output")
        self.assertFalse(metadata["norm_query"])

    def test_load_local_hf_checkpoint_and_tokenizer_without_network(self):
        xlm = XLMRetriever(XLMRobertaConfig(
            vocab_size=self.config.vocab_size, hidden_size=12, num_hidden_layers=1,
            num_attention_heads=3, intermediate_size=16, max_position_embeddings=32,
            pad_token_id=self.tokenizer.pad_token_id,
        ))
        for filename, original in (("checkpoint", self.model), ("xlm-checkpoint", xlm)):
            with self.subTest(filename=filename):
                original.eval()
                folder = self.root / filename
                original.save_pretrained(folder)
                self.tokenizer.save_pretrained(folder)
                with patch("socket.create_connection", side_effect=AssertionError("network access")):
                    model, tokenizer, name = load_retriever(folder, device="cpu")
                self.assertEqual(name, str(folder))
                self.assertIsInstance(model, type(original))
                self.assertEqual(next(model.parameters()).dtype, torch.float32)
                model.eval()
                encoder = DenseEncoderModel(model, doc_encoder=model, tokenizer=tokenizer, max_length=16)
                expected = DenseEncoderModel(original, doc_encoder=original, tokenizer=self.tokenizer, max_length=16)
                np.testing.assert_array_equal(expected.encode_queries(["alpha"], batch_size=128), encoder.encode_queries(["alpha"], batch_size=128))

    def test_loader_uses_cache_without_revision_dtype_or_pooling_overrides(self):
        self.model.config._commit_hash = "model-commit"
        self.tokenizer.init_kwargs["_commit_hash"] = "tokenizer-commit"
        self.tokenizer.padding_side = "left"
        with patch("rag_pipeline.retrieval.contriever.AutoTokenizer.from_pretrained", side_effect=[OSError("cache miss"), self.tokenizer]) as token_load, patch.object(Contriever, "from_pretrained", return_value=self.model) as model_load, patch.object(self.model, "to", wraps=self.model.to) as move:
            model, tokenizer, name = load_retriever("org/model", pooling="cls", random_init=True, device="cpu")
        self.assertEqual([call.kwargs for call in token_load.call_args_list], [{"local_files_only": True}, {"local_files_only": False}])
        self.assertEqual(model_load.call_args.kwargs, {"local_files_only": True})
        move.assert_called_once_with(device=torch.device("cpu"))
        self.assertEqual(model.config.pooling, "average")
        self.assertEqual(tokenizer.padding_side, "left")
        metadata = DenseEncoderModel(model, doc_encoder=model, tokenizer=tokenizer, max_length=16).metadata
        self.assertIsNone(metadata["query_encoder"]["requested_revision"])
        self.assertEqual(metadata["query_encoder"]["resolved_revision"], "model-commit")
        self.assertEqual(metadata["tokenizer"]["resolved_revision"], "tokenizer-commit")
        self.assertEqual(name, "org/model")

    def test_loader_rejects_invalid_modes_before_loading(self):
        modes = [{"device": "meta"}]
        with patch("rag_pipeline.retrieval.contriever.AutoConfig.from_pretrained", side_effect=AssertionError("load")):
            for kwargs in modes:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    load_retriever(**kwargs)
            with patch("torch.cuda.is_available", return_value=False):
                with self.assertRaisesRegex(ValueError, "CUDA"):
                    load_retriever(device="cuda")

    def test_installed_encoder_api_imports_from_other_project(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-I", "-c", "from rag_pipeline.retrieval import Contriever, DenseEncoderModel, load_retriever"],
                cwd=directory, capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()

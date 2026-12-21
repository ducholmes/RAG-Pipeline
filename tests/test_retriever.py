"""Question-to-passage retrieval, artifact compatibility and JSONL output."""

import ast
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rag_pipeline import Document
from rag_pipeline.data import load_passages
from rag_pipeline.retrieval import DenseRetriever
import retrieve
import rag_pipeline.retrieval.retriever as retriever_module


HAS_INDEX = all(importlib.util.find_spec(name) is not None for name in ("numpy", "faiss"))
HAS_MODELS = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))
if HAS_INDEX:
    import numpy as np
    from rag_pipeline.retrieval import Indexer, build_index, embed_passages


class FixedEncoder:
    dimension = 3

    def __init__(self):
        self.calls = []

    def encode_queries(self, questions, batch_size):
        self.calls.append(list(questions))
        vectors = {"alpha": [1., .2, .1], "beta": [.1, .4, 1.]}
        return np.asarray([vectors[question] for question in questions], dtype=np.float32)

    def iter_encode_corpus(self, documents, batch_size):
        for document in documents:
            vector = {"001": [2., 0., 0.], "02": [0., 3., 0.], "3": [0., 0., 4.]}[document.id]
            yield [document.id], np.asarray([vector], dtype=np.float32)

    @property
    def metadata(self):
        return {"fixture": "fixed-vector-encoder"}


@unittest.skipUnless(HAS_INDEX, 'install ".[index]" to run retrieval tests')
class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.records = [
            {"id": "001", "title": "Title \u0111", "text": "alpha"},
            {"id": "02", "title": "", "text": "beta"},
            {"id": "3", "title": "Gamma", "text": "gamma"},
        ]
        self.corpus = self.root / "corpus.jsonl"
        self.write_jsonl(self.corpus, self.records)
        self.passages = load_passages(self.corpus)
        self.encoder = FixedEncoder()
        self.index = Indexer(3)
        self.vectors = np.diag([2., 3., 4.]).astype(np.float32)
        self.index.index_data(list(self.passages), self.vectors)
        self.retriever = DenseRetriever(self.encoder, self.index, self.passages)
        self.questions = self.root / "questions.jsonl"
        self.write_jsonl(self.questions, [
            {"id": "q1", "question": "alpha", "answers": ["alpha"], "source": "fixture"},
            {"question": "beta"}, {"question": "alpha", "answers": "alpha"},
        ])
        self.output = self.root / "output.jsonl"

    def write_jsonl(self, path, records):
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")

    def build(self, *, limit=None):
        embeddings = self.root / "embeddings"
        embed_passages(self.encoder, self.corpus, embeddings, batch_size=2, passages_per_file=2, limit=limit)
        self.index_dir = self.root / "index"
        build_index(embeddings, self.index_dir, indexing_batch_size=1)

    def cli(self, *extra, mock_encoder=True):
        arguments = [
            "--passages", str(self.corpus), "--index_dir", str(self.index_dir),
            "--questions", str(self.questions), "--output", str(self.output),
            "--top_k", "9", "--batch_size", "2", *extra,
        ]
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            if mock_encoder:
                with patch.object(retriever_module, "_load_query_encoder", return_value=self.encoder):
                    code = retrieve.main(arguments)
            else:
                code = retrieve.main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_scores_content_and_batch_order_match_numpy(self):
        questions = ["alpha", "beta", "alpha"]
        actual = self.retriever.retrieve(questions, top_k=2, batch_size=2)
        self.assertEqual(self.encoder.calls, [["alpha", "beta"], ["alpha"]])
        expected = self.encoder.encode_queries(questions, 3) @ self.vectors.T
        ids = list(self.passages)
        for row, documents in enumerate(actual):
            order = np.argsort(-expected[row])[:2]
            self.assertEqual([document.id for document in documents], [ids[i] for i in order])
            np.testing.assert_allclose([document.score for document in documents], expected[row, order])
            for document in documents:
                original = self.passages[document.id]
                self.assertEqual((document.title, document.text), (original.title, original.text))
                self.assertIsInstance(document.score, float)
                self.assertIsNone(original.score)

    def test_top_k_clamped_and_empty_inputs(self):
        self.assertEqual(len(self.retriever.retrieve(["alpha"], top_k=99)[0]), 3)
        self.encoder.calls.clear()
        self.assertEqual(self.retriever.retrieve([]), [])
        self.assertEqual(self.encoder.calls, [])
        empty = DenseRetriever(self.encoder, Indexer(3), {})
        self.assertEqual(empty.retrieve(["alpha", "beta"]), [[], []])

    def test_invalid_inputs_dimension_and_missing_passage(self):
        with self.assertRaisesRegex(ValueError, "dimension"):
            DenseRetriever(self.encoder, Indexer(4), self.passages)
        for questions in ("alpha", [""], ["  "], [None], iter(["alpha"])):
            with self.subTest(questions=questions), self.assertRaises(ValueError):
                self.retriever.retrieve(questions)
        for options in ({"top_k": 0}, {"top_k": True}, {"batch_size": 0}, {"batch_size": 1.5}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.retriever.retrieve([], **options)
        del self.passages["001"]
        with self.assertRaisesRegex(ValueError, "001.*missing"):
            self.retriever.retrieve(["alpha"], top_k=1)

    def test_serialized_index_keeps_retrieval_results(self):
        path = self.root / "saved"
        self.index.serialize(path)
        loaded = Indexer(3)
        loaded.deserialize_from(path)
        self.assertEqual(
            self.retriever.retrieve(["alpha", "beta"]),
            DenseRetriever(self.encoder, loaded, self.passages).retrieve(["alpha", "beta"]),
        )
        self.build()
        pq_path = self.root / "pq"
        pq = build_index(self.root / "embeddings", pq_path, indexing_batch_size=2, n_subquantizers=1, n_bits=1)
        with patch.object(retriever_module, "_load_query_encoder", return_value=self.encoder) as loader:
            retrieved = DenseRetriever.from_index(pq_path, self.corpus)
        loader.assert_called_once_with(self.encoder.metadata, device="cpu")
        self.assertEqual(retrieved.index.metadata["index_type"], "IndexPQ")
        self.assertEqual(retrieved.index.n_subquantizers, 1)
        self.assertEqual(
            retrieved.retrieve(["alpha", "beta"]),
            DenseRetriever(self.encoder, pq, self.passages).retrieve(["alpha", "beta"]),
        )

    def test_cli_preserves_input_and_writes_native_scores(self):
        self.build()
        code, stdout, stderr = self.cli()
        self.assertEqual(code, 0, stderr)
        self.assertEqual(Path(stdout.strip()), self.output.resolve())
        output = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        inputs = [json.loads(line) for line in self.questions.read_text(encoding="utf-8").splitlines()]
        expected = self.retriever.retrieve([record["question"] for record in inputs], top_k=9)
        for record, original, documents in zip(output, inputs, expected):
            self.assertEqual({key: value for key, value in record.items() if key != "ctxs"}, original)
            self.assertEqual(record["ctxs"], [vars(document) for document in documents])
        self.assertFalse(self.output.with_name("output.jsonl.part").exists())

    def test_cli_respects_embedding_limit_and_allows_relocated_corpus(self):
        self.build(limit=2)
        copied = self.root / "copied.jsonl"
        copied.write_bytes(self.corpus.read_bytes())
        self.corpus = copied
        code, _, stderr = self.cli()
        self.assertEqual(code, 0, stderr)
        for line in self.output.read_text(encoding="utf-8").splitlines():
            self.assertEqual(len(json.loads(line)["ctxs"]), 2)

    def test_cli_rejects_changed_corpus_and_missing_provenance(self):
        self.build()
        original = self.corpus.read_bytes()
        self.corpus.write_bytes(original.replace(b"alpha", b"ALPHA"))
        code, _, stderr = self.cli()
        self.assertEqual(code, 1)
        self.assertIn("SHA-256", stderr)
        self.assertFalse(self.output.exists())
        self.corpus.write_bytes(original)
        self.index_dir = self.root / "no-source"
        self.index.serialize(self.index_dir)
        code, _, stderr = self.cli()
        self.assertEqual(code, 1)
        self.assertIn("metadata from build_index", stderr)

    def test_cli_failure_cleans_partial_output_and_reports_line(self):
        self.build()
        with self.questions.open("a", encoding="utf-8") as stream:
            stream.write("NOT JSON\n")
        code, _, stderr = self.cli()
        self.assertEqual(code, 1)
        self.assertIn("line 4", stderr)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.with_name("output.jsonl.part").exists())

    def test_cli_never_overwrites_existing_output_or_partial(self):
        self.build()
        for path in (self.output, self.output.with_name("output.jsonl.part")):
            with self.subTest(path=path):
                path.write_text("existing", encoding="utf-8")
                code, _, stderr = self.cli()
                self.assertEqual(code, 1)
                self.assertIn("must be new", stderr)
                self.assertEqual(path.read_text(encoding="utf-8"), "existing")
                path.unlink()

    def test_empty_questions_and_invalid_question_fields(self):
        self.build()
        self.questions.write_text("\n", encoding="utf-8")
        code, _, stderr = self.cli()
        self.assertEqual(code, 0, stderr)
        self.assertEqual(self.output.read_bytes(), b"")
        self.output.unlink()
        self.output.with_name(self.output.name + ".manifest.json").unlink()
        for record in ({}, {"question": " "}, {"question": "alpha", "answers": [5]}):
            with self.subTest(record=record):
                self.write_jsonl(self.questions, [record])
                code, _, stderr = self.cli()
                self.assertEqual(code, 1)
                self.assertIn("line 1", stderr)
                self.assertFalse(self.output.exists())

    def test_api_imports_from_another_project_without_model_stack(self):
        code = """
import sys
class NoModels:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'transformers'}:
            raise AssertionError('unexpected model import: ' + fullname)
sys.meta_path.insert(0, NoModels())
from rag_pipeline.data import load_passages
from rag_pipeline.retrieval import DenseRetriever, Indexer
assert not {'torch', 'transformers'} & sys.modules.keys()
"""
        result = subprocess.run([sys.executable, "-I", "-c", code], cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(HAS_MODELS, "requires model dependencies")
    def test_real_tiny_model_full_cli_and_exit_document_loading(self):
        from tests.test_encoder import EncoderTests
        from rag_pipeline.retrieval import DenseEncoderModel, load_retriever

        fixture = EncoderTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        checkpoint = self.root / "model"
        fixture.model.save_pretrained(checkpoint)
        fixture.tokenizer.save_pretrained(checkpoint)
        model, tokenizer, _ = load_retriever(checkpoint, device="cpu")
        model.eval()
        self.encoder = DenseEncoderModel(
            model, doc_encoder=model, tokenizer=tokenizer, max_length=16, add_special_tokens=False,
            lower_case=True, normalize_text=True, norm_doc=True, norm_query=True,
        )
        self.build()
        script = Path(__file__).resolve().parents[1] / "retrieve.py"
        command = [
            sys.executable, str(script), "--passages", str(self.corpus),
            "--index_dir", str(self.index_dir), "--questions", str(self.questions),
            "--output", str(self.output), "--top_k", "2", "--batch_size", "2",
        ]
        result = subprocess.run(command, cwd=self.root, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        loaded = Indexer(12)
        loaded.deserialize_from(self.index_dir)
        expected = DenseRetriever(self.encoder, loaded, self.passages).retrieve(["alpha", "beta", "alpha"], top_k=2, batch_size=2)
        actual = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        for record, documents in zip(actual, expected):
            self.assertEqual([ctx["id"] for ctx in record["ctxs"]], [doc.id for doc in documents])
            np.testing.assert_allclose([ctx["score"] for ctx in record["ctxs"]], [doc.score for doc in documents], rtol=1e-5, atol=1e-6)
        # Exercise the actual reference function without importing its reader/model stack.
        exit_script = script.parents[1] / "EXIT-RAG" / "reproduce.py"
        if exit_script.is_file():
            tree = ast.parse(exit_script.read_text(encoding="utf-8"))
            function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_documents")
            namespace = {"Dict": dict, "List": list, "Document": SimpleNamespace}
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(exit_script), "exec"), namespace)
            documents = namespace["get_documents"](actual[0], 2)
            self.assertEqual([doc.text for doc in documents], [ctx["text"] for ctx in actual[0]["ctxs"]])
            self.assertEqual([doc.score for doc in documents], [ctx["score"] for ctx in actual[0]["ctxs"]])
        metadata = json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))["source"]["embedding_manifest"]["encoder"]
        for change in ({"tokenizer": {"tokenizer_name": "different"}}, {"max_length": None}, {"norm_query": "false"}):
            invalid = deepcopy(metadata)
            invalid.update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "encoder metadata"):
                retriever_module._load_query_encoder(invalid, device="cpu",  )


if __name__ == "__main__":
    unittest.main()

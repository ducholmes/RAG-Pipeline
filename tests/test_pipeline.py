"""Baseline/method orchestration, timing boundaries and experiment artifacts."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rag_pipeline import Document
from rag_pipeline.data import import_qa
from rag_pipeline.evaluation import evaluate_predictions
from rag_pipeline.pipeline import RAGPipeline, run_experiment
import rag_pipeline.pipeline as pipeline_module
import rag_pipeline.reader as reader_package
import run_rag


HAS_MODELS = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "tokenizers"))
HAS_INDEX = all(importlib.util.find_spec(name) is not None for name in ("faiss", "numpy"))


class FakeReader:
    def __init__(self, *args, **kwargs):
        self.calls = []
        self.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())
        self.metadata = {"type": "fixture", **kwargs}

    def generate_answer(self, question, context):
        self.calls.append((question, context))
        return {"answer": "alpha", "context_tokens": len(context.split()), "prompt_tokens": len(context.split()) + 10,
                "output_tokens": 1, "reading_time": .5}


class FakeRetriever:
    metadata = {"type": "fixture"}
    def __init__(self, documents):
        self.documents, self.calls = documents, []
    def retrieve(self, questions, top_k):
        self.calls.append(list(questions))
        return [self.documents[:top_k] for _ in questions]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.documents = [Document("01", "Title", "alpha", 2.), Document("02", "", "beta", 1.)]
        self.reader = FakeReader()
        self.source = self.root / "qa.jsonl"
        self.records = [{"id": "q1", "question": " Q ", "answers": ["alpha"], "extra": "keep", "ctxs": [vars(doc) for doc in self.documents]},
                        {"id": "q2", "question": "Q2", "answers": ["alpha"], "ctxs": [vars(doc) for doc in self.documents]}]
        self.write_records()

    def write_records(self):
        self.source.write_text("".join(json.dumps(row) + "\n" for row in self.records), encoding="utf-8")

    def test_cached_baseline_matches_direct_reader_and_has_no_retrieval_time(self):
        result = RAGPipeline(self.reader).run(" Q ", self.documents, top_k=2)
        self.assertEqual(result["context"], "Title\nalpha\n\nbeta")
        self.assertEqual(result["original_context"], result["context"])
        self.assertEqual(result["original_tokens"], result["context_tokens"])
        self.assertEqual(self.reader.calls, [(" Q ", "Title\nalpha\n\nbeta")])
        self.assertEqual(result["compression_time"], 0)
        self.assertIsNone(result["retrieval_time"])
        self.assertIsNone(result["retrieval_inclusive_time"])
        self.assertEqual(result["total_time"], .5)

    def test_live_callback_timing_and_documents_are_preserved(self):
        retriever = FakeRetriever(self.documents)
        calls = []
        def compress(question, documents):
            calls.append((question, list(documents)))
            documents.clear()  # Must not mutate pipeline's saved selection.
            return "alpha"
        pipeline = RAGPipeline(self.reader, retriever, compress, method_name="paper", method_config={"budget": 1})
        with patch.object(pipeline_module, "_synchronize_cuda"), patch.object(pipeline_module.time, "perf_counter", side_effect=[10., 11., 20., 22.]):
            result = pipeline.run(" Q ", top_k=2)
        self.assertEqual(retriever.calls, [[" Q "]])
        self.assertEqual(calls, [(" Q ", self.documents)])
        self.assertEqual(result["context"], "alpha")
        self.assertEqual(len(result["ctxs"]), 2)
        self.assertEqual(result["retrieval_time"], 1)
        self.assertEqual(result["compression_time"], 2)
        self.assertEqual(result["total_time"], 2.5)
        self.assertEqual(result["retrieval_inclusive_time"], 3.5)
        self.assertEqual(result["original_tokens"], 3)
        self.assertEqual(result["context_tokens"], 1)

    def test_empty_compression_invalid_method_result_and_missing_passages(self):
        result = RAGPipeline(self.reader, compressor=lambda q, docs: "").run("Q", self.documents, top_k=2)
        self.assertEqual(result["context_tokens"], 0)
        with self.assertRaisesRegex(ValueError, "context string"):
            RAGPipeline(self.reader, compressor=lambda q, docs: None).run("Q", self.documents, top_k=2)
        with self.assertRaisesRegex(ValueError, "at least"):
            RAGPipeline(self.reader).run("Q", self.documents, top_k=3)
        with self.assertRaisesRegex(ValueError, "requires a retriever"):
            RAGPipeline(self.reader).run("Q", top_k=1)
        with self.assertRaisesRegex(ValueError, "title"):
            RAGPipeline(self.reader).run("Q", [{"text": "alpha", "title": False}], top_k=1)

    def test_warmups_repeats_summary_and_rescoring(self):
        imported = self.root / "canonical.jsonl"
        import_qa(self.source, imported, dataset="2wiki", split="dev")
        output = self.root / "run"
        summary = run_experiment(RAGPipeline(self.reader), imported, output, top_k=2, warmup_runs=2, latency_repeats=3)
        self.assertEqual(len(self.reader.calls), 8)
        self.assertEqual(summary["examples"], 2)
        self.assertEqual(summary["scored_examples"], 2)
        self.assertEqual(summary["latency_seconds"]["reading_time"]["count"], 6)
        self.assertEqual(summary["tokens"]["context_tokens"]["count"], 2)
        self.assertEqual(summary["dataset"], "2wiki")
        self.assertEqual(summary["tokens"]["retained_fraction"], 1)
        self.assertEqual(summary["metrics_percent"]["exact_match"], 100)
        rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows[0]["runs"]), 3)
        self.assertEqual(rows[0]["extra"], "keep")
        self.assertEqual(json.loads((output / "manifest.json").read_text(encoding="utf-8"))["config"]["warmup_runs"], 2)
        rescored = evaluate_predictions(output / "predictions.jsonl", self.root / "rescored")
        self.assertEqual(rescored["latency_seconds"], summary["latency_seconds"])

    def test_live_repeats_retrieve_again_and_ignore_cached_passages(self):
        self.records[0]["ctxs"] = [{"id": "wrong", "text": "wrong context"}]
        self.write_records()
        retriever = FakeRetriever(self.documents)
        summary = run_experiment(RAGPipeline(self.reader, retriever), self.source, self.root / "live", mode="live", top_k=2, limit=1, warmup_runs=1, latency_repeats=2)
        self.assertEqual(len(retriever.calls), 3)
        self.assertEqual(summary["examples"], 1)
        self.assertEqual(summary["latency_seconds"]["retrieval_time"]["count"], 2)
        self.assertTrue(all("wrong context" not in context for _, context in self.reader.calls))

    def test_invalid_question_mid_run_rolls_back_and_existing_results_survive(self):
        self.records[1].pop("ctxs")
        self.write_records()
        output = self.root / "failed"
        with self.assertRaisesRegex(ValueError, "q2.*requires ctxs"):
            run_experiment(RAGPipeline(self.reader), self.source, output, top_k=2)
        self.assertEqual(list(output.iterdir()), [])
        self.records.pop()
        self.write_records()
        run_experiment(RAGPipeline(self.reader), self.source, output, top_k=2)
        before = (output / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            run_experiment(RAGPipeline(self.reader), self.source, output, top_k=2)
        self.assertEqual(before, (output / "manifest.json").read_bytes())

    def test_modified_provenance_is_rejected(self):
        imported = self.root / "canonical.jsonl"
        import_qa(self.source, imported, dataset="nq", split="dev")
        with imported.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            run_experiment(RAGPipeline(self.reader), imported, self.root / "invalid", top_k=2)

    def test_cuda_sync_covers_all_visible_devices(self):
        calls = []
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2, synchronize=calls.append))
        with patch.dict(sys.modules, {"torch": torch}):
            pipeline_module._synchronize_cuda()
        self.assertEqual(calls, [0, 1])

    def test_cli_and_import_without_optional_dependencies(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(reader_package.__dict__, {"TransformersReader": FakeReader}), redirect_stdout(stdout), redirect_stderr(stderr):
            code = run_rag.main(["--input", str(self.source), "--output_dir", str(self.root / "cli"), "--reader_model", "fixture", "--top_k", "2"])
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())["examples"], 2)
        root = Path(__file__).resolve().parents[1]
        code = "import sys; sys.path.insert(0,sys.argv[1]); from rag_pipeline.pipeline import RAGPipeline, run_experiment; assert not {'torch','transformers','faiss','numpy','datasets'} & sys.modules.keys()"
        result = subprocess.run([sys.executable, "-S", "-c", code, str(root)], cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run([sys.executable, "-S", str(root / "run_rag.py"), "--help"], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(HAS_MODELS and HAS_INDEX, "requires retrieval/index/reader extras")
    def test_real_live_cli_and_retrieved_cached_cli_from_other_project(self):
        from tests.test_encoder import EncoderTests
        from tests.test_reader import save_tiny_reader
        from rag_pipeline.retrieval import DenseEncoderModel, load_retriever, embed_passages, build_index

        fixture = EncoderTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        encoder_path, reader_path = self.root / "encoder", self.root / "reader"
        fixture.model.save_pretrained(encoder_path)
        fixture.tokenizer.save_pretrained(encoder_path)
        save_tiny_reader(reader_path)
        model, tokenizer, _ = load_retriever(encoder_path, device="cpu")
        model.eval()
        encoder = DenseEncoderModel(model, doc_encoder=model, tokenizer=tokenizer, max_length=16)
        corpus = self.root / "corpus.jsonl"
        corpus.write_text("".join(json.dumps(vars(doc)) + "\n" for doc in self.documents), encoding="utf-8")
        embed_passages(encoder, corpus, self.root / "embeddings", batch_size=2, passages_per_file=2)
        build_index(self.root / "embeddings", self.root / "index")
        imported = self.root / "canonical.jsonl"
        import_qa(self.source, imported, dataset="nq", split="dev")
        root = Path(__file__).resolve().parents[1]
        environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        common = ["--reader_model", str(reader_path), "--reader_device", "cpu", "--top_k", "2", "--max_new_tokens", "3", "--local_files_only", "--warmup_runs", "1", "--latency_repeats", "2"]
        live = subprocess.run([sys.executable, str(root / "run_rag.py"), "--mode", "live", "--input", str(imported), "--output_dir", str(self.root / "real-live"), "--index_dir", str(self.root / "index"), "--passages", str(corpus), *common], cwd=self.root, capture_output=True, text=True, timeout=90, env=environment)
        self.assertEqual(live.returncode, 0, live.stderr)
        self.assertEqual(json.loads(live.stdout)["latency_seconds"]["retrieval_time"]["count"], 4)
        retrieved = self.root / "retrieved.jsonl"
        retrieval = subprocess.run([sys.executable, str(root / "retrieve.py"), "--questions", str(imported), "--output", str(retrieved), "--index_dir", str(self.root / "index"), "--passages", str(corpus), "--top_k", "2"], cwd=self.root, capture_output=True, text=True, timeout=90, env=environment)
        self.assertEqual(retrieval.returncode, 0, retrieval.stderr)
        cached = subprocess.run([sys.executable, str(root / "run_rag.py"), "--mode", "cached", "--input", str(retrieved), "--output_dir", str(self.root / "real-cached"), *common], cwd=self.root, capture_output=True, text=True, timeout=90, env=environment)
        self.assertEqual(cached.returncode, 0, cached.stderr)
        summary = json.loads(cached.stdout)
        self.assertEqual(summary["dataset"], "nq")
        self.assertIsNone(summary["latency_seconds"]["retrieval_time"]["mean"])
        self.assertEqual(summary["tokens"]["retained_fraction"], 1)


if __name__ == "__main__":
    unittest.main()

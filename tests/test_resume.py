"""Durable reader checkpoints and HTTP Range/If-Range semantics."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from rag_pipeline.data import DownloadError, download_corpus
from rag_pipeline.pipeline import RAGPipeline, run_experiment
from tests.test_pipeline import FakeReader


@contextmanager
def range_server(*, change=False, ignore=False, validator=True):
    requests = []
    original = b'id\ttext\ttitle\n1\tfirst passage\tTitle\n2\tsecond passage\tTitle\n'
    replacement = original.replace(b"first", b"other")
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            requests.append(dict(self.headers))
            first = len(requests) == 1
            data = replacement if change and not first else original
            etag = '"v2"' if change and not first else '"v1"'
            offset = int(self.headers.get("Range", "bytes=0-")[6:-1])
            ranged = offset and not ignore and self.headers.get("If-Range") == etag
            if ranged and offset >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("ETag", etag)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206 if ranged else 200)
            if validator:
                self.send_header("ETag", etag)
            if ranged:
                self.send_header("Content-Range", f"bytes {offset}-{len(data)-1}/{len(data)}")
            else:
                offset = 0
            self.send_header("Content-Length", str(len(data) - offset))
            self.end_headers()
            self.wfile.write(data[offset:len(data)//2] if first else data[offset:])
            self.close_connection = True
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/corpus.tsv", requests, replacement if change else original
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class ResumeDownloadTests(unittest.TestCase):
    def test_resume_ranges_and_if_range_restarts_on_change_or_ignored_range(self):
        for kwargs in ({}, {"change": True}, {"ignore": True}, {"validator": False}):
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as root, range_server(**kwargs) as (url, requests, expected):
                directory = Path(root)
                with self.assertRaises(DownloadError):
                    download_corpus(directory, url, retries=0, resume=True)
                partial = directory / "corpus.tsv.part"
                if kwargs.get("validator") is False:
                    self.assertFalse(partial.exists())
                else:
                    self.assertGreater(partial.stat().st_size, 0)
                result = download_corpus(directory, url, retries=0, resume=True)
                self.assertEqual(result.read_bytes(), expected)
                self.assertEqual(len(requests), 2)
                if kwargs.get("validator") is not False:
                    self.assertIn("Range", requests[1])
                    self.assertEqual(requests[1]["If-Range"], '"v1"')
                else:
                    self.assertNotIn("Range", requests[1])
                self.assertFalse(list(directory.glob("*.part")))
                self.assertFalse(list(directory.glob("*.download.json")))

    def test_checkpoint_rejects_different_url_and_final_publication_recovers(self):
        with tempfile.TemporaryDirectory() as root, range_server() as (url, requests, expected):
            directory = Path(root)
            with self.assertRaises(DownloadError):
                download_corpus(directory, url, retries=0, resume=True)
            with self.assertRaisesRegex(ValueError, "another source"):
                download_corpus(directory, url + "?changed", filename="corpus.tsv", retries=0, resume=True)
            result = download_corpus(directory, url, retries=0, resume=True)
            (directory / "manifest.json").replace(directory / "manifest.json.part")
            with patch("rag_pipeline.data.download.urlopen", side_effect=AssertionError("network")):
                self.assertEqual(download_corpus(directory, url, resume=True), result)
            self.assertEqual(result.read_bytes(), expected)

    def test_full_partial_recovers_416_without_redownloading(self):
        with tempfile.TemporaryDirectory() as root, range_server() as (url, requests, expected):
            directory = Path(root)
            with self.assertRaises(DownloadError):
                download_corpus(directory, url, retries=0, resume=True)
            (directory / "corpus.tsv.part").write_bytes(expected)
            result = download_corpus(directory, url, retries=0, resume=True)
            self.assertEqual(result.read_bytes(), expected)
            self.assertEqual(requests[-1]["Range"], f"bytes={len(expected)}-")


class ResumeExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source, self.output = self.root / "qa.jsonl", self.root / "run"
        self.source.write_text("".join(json.dumps({"id": str(i), "question": f"q{i}", "answers": ["alpha"],
            "ctxs": [{"id": "0", "title": "T", "text": "alpha"}]}) + "\n" for i in range(3)), encoding="utf-8")

    def test_resume_skips_committed_questions_and_discards_partial_repeats_and_tail(self):
        reader = FakeReader()
        original = reader.generate_answer
        def generate(question, context):
            if question == "q1":
                raise RuntimeError("reader interrupted")
            return original(question, context)
        with patch.object(reader, "generate_answer", side_effect=generate), self.assertRaisesRegex(ValueError, "question '1'"):
            run_experiment(RAGPipeline(reader), self.source, self.output, top_k=1, latency_repeats=2, warmup_runs=1, resume=True)
        state = json.loads((self.output / "checkpoint.json").read_text())
        self.assertEqual(state["questions"], 1)
        partial = self.output / "predictions.jsonl.part"
        committed = partial.read_bytes()
        with partial.open("ab") as stream:
            stream.write(b'{"interrupted":')
        reader.calls.clear()
        result = run_experiment(RAGPipeline(reader), self.source, self.output, top_k=1, latency_repeats=2, warmup_runs=1, resume=True)
        self.assertEqual([q for q, _ in reader.calls], ["q1", "q1", "q1", "q2", "q2"])
        self.assertTrue((self.output / "predictions.jsonl").read_bytes().startswith(committed))
        self.assertEqual(result["examples"], 3)
        self.assertEqual(result["metrics_percent"]["exact_match"], 100)
        self.assertEqual(result["latency_seconds"]["reading_time"]["count"], 6)
        reader.calls.clear()
        self.assertEqual(run_experiment(RAGPipeline(reader), self.source, self.output, top_k=1, latency_repeats=2, warmup_runs=1, resume=True), result)
        self.assertEqual(reader.calls, [])

    def test_resume_rejects_changed_input_method_and_corrupt_committed_prefix(self):
        reader = FakeReader()
        original = reader.generate_answer
        def generate(question, context):
            if question == "q1":
                raise RuntimeError("interrupted")
            return original(question, context)
        with patch.object(reader, "generate_answer", side_effect=generate), self.assertRaises(ValueError):
            run_experiment(RAGPipeline(reader), self.source, self.output, top_k=1, resume=True)
        with self.assertRaisesRegex(ValueError, "differs"):
            run_experiment(RAGPipeline(reader, method_name="different"), self.source, self.output, top_k=1, resume=True)
        partial = self.output / "predictions.jsonl.part"
        partial.write_bytes(partial.read_bytes().replace(b"alpha", b"omega"))
        with self.assertRaisesRegex(ValueError, "checksum"):
            run_experiment(RAGPipeline(reader), self.source, self.output, top_k=1, resume=True)

    def test_recovers_interrupted_final_promotion(self):
        reader = FakeReader()
        import rag_pipeline.experiment_resume as runner
        original = runner.write_json_atomic
        def write(path, data):
            if Path(path).name == "manifest.json":
                raise OSError("disk interrupted")
            return original(path, data)
        with patch.object(runner, "write_json_atomic", side_effect=write), self.assertRaises(OSError):
            run_experiment(RAGPipeline(reader), self.source, self.output, top_k=1, resume=True)
        self.assertTrue((self.output / "predictions.jsonl").exists())
        self.assertFalse((self.output / "manifest.json").exists())
        reader.calls.clear()
        result = run_experiment(RAGPipeline(reader), self.source, self.output, top_k=1, resume=True)
        self.assertEqual(result["examples"], 3)
        self.assertEqual(reader.calls, [])


if __name__ == "__main__":
    unittest.main()

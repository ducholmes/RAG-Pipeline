from contextlib import contextmanager, redirect_stdout
import gzip
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from rag_pipeline.data import DownloadError, download_corpus, iter_corpus, validate_corpus
from rag_pipeline.data.cli import main


PAYLOAD = b'id\ttext\ttitle\n1\tFirst passage.\tFirst\n2\tSecond passage.\tSecond\n'


@contextmanager
def corpus_server():
    counts = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            counts[self.path] = counts.get(self.path, 0) + 1
            if self.path == "/redirect.tsv.gz":
                self.send_response(302)
                self.send_header("Location", "/corpus.tsv.gz")
                self.end_headers()
                return
            if self.path == "/missing.tsv":
                self.send_error(404)
                return
            if self.path == "/always.tsv" or (
                self.path == "/retry.tsv" and counts[self.path] == 1
            ):
                self.send_error(503)
                return
            payload = gzip.compress(PAYLOAD, mtime=0) if self.path.endswith(".gz") else PAYLOAD
            if self.path == "/html.tsv.gz":
                payload = b"<!doctype html><html>Not a corpus</html>"
            elif self.path == "/bad.tsv":
                payload = b"wrong\theader\n"
            elif self.path == "/empty.tsv":
                payload = b"id\ttext\ttitle\n"
            elif self.path == "/broken.tsv.gz":
                payload = payload[:-5]
            elif self.path == "/late-error.tsv":
                payload = PAYLOAD + b"missing fields\n"
            self.send_response(206 if self.path == "/partial.tsv" else 200)
            length = len(payload) + (10 if self.path == "/incomplete.tsv" else 0)
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(payload)
            self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", counts
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_download_gzip_and_manifest_with_redirect(self):
        with corpus_server() as (base, _counts):
            path = download_corpus(self.root, base + "/redirect.tsv.gz")
            self.assertEqual(path.name, "redirect.tsv.gz")
            self.assertEqual(validate_corpus(path)["documents"], 2)
            self.assertEqual(gzip.decompress(path.read_bytes()), PAYLOAD)
            metadata = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["requested_url"], base + "/redirect.tsv.gz")
            self.assertEqual(metadata["resolved_url"], base + "/corpus.tsv.gz")
            self.assertEqual(metadata["sha256"], sha256(path.read_bytes()).hexdigest())
            self.assertEqual(metadata["size_bytes"], path.stat().st_size)
            self.assertTrue(metadata["downloaded_at_utc"].endswith("+00:00"))
            self.assertIn("gzip_integrity", metadata["content_checks"])
            self.assertEqual(list(self.root.glob("*.part")), [])

    def test_cached_download_is_verified_and_does_not_access_network(self):
        with corpus_server() as (base, counts):
            url = base + "/corpus.tsv"
            path = download_corpus(self.root, url)
            with patch("rag_pipeline.data.download.urlopen", side_effect=AssertionError("network")):
                self.assertEqual(download_corpus(self.root, url), path)
            self.assertEqual(counts["/corpus.tsv"], 1)

    def test_changed_cached_file_or_url_is_not_overwritten(self):
        with corpus_server() as (base, counts):
            url = base + "/corpus.tsv"
            path = download_corpus(self.root, url)
            with self.assertRaises(FileExistsError):
                download_corpus(self.root, url + "?another-source")
            payload = path.read_bytes().replace(b"First passage", b"Other passage")
            path.write_bytes(payload)
            with self.assertRaises(FileExistsError):
                download_corpus(self.root, url)
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(counts["/corpus.tsv"], 1)

    def test_unverified_file_or_orphan_manifest_is_not_overwritten(self):
        path = self.root / "corpus.tsv"
        path.write_bytes(PAYLOAD)
        with self.assertRaises(FileExistsError):
            download_corpus(self.root, "https://example.invalid/corpus.tsv")
        path.unlink()
        (self.root / "manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            download_corpus(self.root, "https://example.invalid/corpus.tsv")

    def test_invalid_and_incomplete_responses_are_never_promoted(self):
        with corpus_server() as (base, _counts):
            for name in (
                "html.tsv.gz", "bad.tsv", "empty.tsv", "broken.tsv.gz",
                "incomplete.tsv", "partial.tsv", "missing.tsv",
            ):
                with self.subTest(name=name):
                    directory = self.root / name.replace(".", "-")
                    with self.assertRaises(DownloadError):
                        download_corpus(directory, base + "/" + name, retries=0)
                    self.assertFalse((directory / name).exists())
                    self.assertFalse((directory / "manifest.json").exists())
                    self.assertEqual(list(directory.glob("*.part")), [])

    def test_transient_errors_retry_and_retries_are_bounded(self):
        with corpus_server() as (base, counts):
            with patch("rag_pipeline.data.download.time.sleep"):
                path = download_corpus(self.root / "retry", base + "/retry.tsv", retries=1)
                self.assertEqual(len(list(iter_corpus(path))), 2)
                self.assertEqual(counts["/retry.tsv"], 2)
                with self.assertRaises(DownloadError):
                    download_corpus(self.root / "always", base + "/always.tsv", retries=2)
                self.assertEqual(counts["/always.tsv"], 3)
                with self.assertRaises(DownloadError):
                    download_corpus(self.root / "missing", base + "/missing.tsv", retries=2)
                self.assertEqual(counts["/missing.tsv"], 1)

    def test_stale_partial_is_restarted(self):
        (self.root / "corpus.tsv.part").write_bytes(b"old partial bytes")
        with corpus_server() as (base, _counts):
            path = download_corpus(self.root, base + "/corpus.tsv")
        self.assertEqual(path.read_bytes(), PAYLOAD)
        self.assertFalse((self.root / "corpus.tsv.part").exists())

    def test_download_checks_first_record_and_validation_checks_the_rest(self):
        with corpus_server() as (base, _counts):
            path = download_corpus(self.root, base + "/late-error.tsv")
        with self.assertRaisesRegex(ValueError, "field count"):
            validate_corpus(path)

    def test_timeout_uses_bounded_retry_and_leaves_no_artifact(self):
        with patch("rag_pipeline.data.download.urlopen", side_effect=TimeoutError("timed out")) as opener:
            with patch("rag_pipeline.data.download.time.sleep"):
                with self.assertRaisesRegex(DownloadError, "timed out"):
                    download_corpus(self.root, "https://example.invalid/corpus.tsv", timeout=0.1, retries=1)
        self.assertEqual(opener.call_count, 2)
        self.assertEqual(opener.call_args.kwargs["timeout"], 0.1)
        self.assertFalse((self.root / "corpus.tsv").exists())

    def test_invalid_arguments_are_rejected_before_network_access(self):
        invalid = [
            {"url": "file:///corpus.tsv"},
            {"url": "corpus.tsv"},
            {"filename": "../escape.tsv"},
            {"filename": "sub\\corpus.tsv"},
            {"filename": "C:corpus.tsv"},
            {"filename": "corpus.html"},
            {"retries": -1}, {"retries": True},
            {"timeout": 0}, {"timeout": float("nan")}, {"timeout": float("inf")},
        ]
        with patch("rag_pipeline.data.download.urlopen", side_effect=AssertionError("network")):
            for kwargs in invalid:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    download_corpus(self.root, **kwargs)

    def test_cli_can_override_download_filename(self):
        with corpus_server() as (base, _counts):
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                result = main([
                    "download", "--url", base + "/corpus.tsv",
                    "--output-dir", str(self.root), "--filename", "custom.tsv",
                ])
        self.assertEqual(result, 0)
        self.assertEqual(Path(json.loads(stdout.getvalue())["path"]).name, "custom.tsv")


if __name__ == "__main__":
    unittest.main()

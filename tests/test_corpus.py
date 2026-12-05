from contextlib import redirect_stderr, redirect_stdout
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rag_pipeline import Document
from rag_pipeline.data import CorpusError, iter_corpus, load_passages, sample_corpus, validate_corpus
from rag_pipeline.data.cli import main


FIXTURES = Path(__file__).parent / "fixtures"


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def write_jsonl(self, records, name="corpus.jsonl"):
        path = self.root / name
        path.write_text(
            "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
            encoding="utf-8",
        )
        return path

    def test_load_passages_preserves_content_formats_and_limit(self):
        for name in ("corpus.tsv", "corpus.jsonl"):
            with self.subTest(name=name):
                expected = list(iter_corpus(FIXTURES / name))
                loaded = load_passages(FIXTURES / name)
                self.assertEqual(list(loaded.values()), expected)
                self.assertEqual(list(load_passages(FIXTURES / name, limit=1).values()), expected[:1])
                compressed = self.root / (name + ".gz")
                with gzip.open(compressed, "wb") as stream:
                    stream.write((FIXTURES / name).read_bytes())
                self.assertEqual(load_passages(compressed), loaded)

    def test_load_passages_rejects_duplicate_canonical_ids(self):
        path = self.write_jsonl([{"id": 1, "text": "first"}, {"id": "1", "text": "second"}])
        with self.assertRaisesRegex(CorpusError, "duplicate passage id '1'"):
            load_passages(path)
        self.assertEqual(list(load_passages(path, limit=1)), ["1"])

    def test_load_passages_empty(self):
        path = self.root / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        self.assertEqual(load_passages(path), {})

    def test_tsv_preserves_ids_unicode_and_quoted_fields(self):
        records = list(iter_corpus(FIXTURES / "corpus.tsv"))
        self.assertEqual([record.id for record in records], ["1", "02", "3"])
        self.assertEqual(records[1].text, 'A quoted passage with a tab:\tand "quotation marks".')
        self.assertEqual(records[2].title, "Việt Nam")
        self.assertIsNone(records[0].score)
        self.assertIsInstance(records[0], Document)

    def test_jsonl_normalizes_id_and_missing_title_without_changing_text(self):
        records = list(iter_corpus(FIXTURES / "corpus.jsonl"))
        self.assertEqual([record.id for record in records], ["1", "02", "3"])
        self.assertEqual(records[1].title, "")
        self.assertEqual(records[2].title, "")
        self.assertEqual(records[1].text, "  Keep original whitespace.\nAnd sentence boundaries.  ")

    def test_gzip_formats_match_uncompressed(self):
        for suffix in ("tsv", "jsonl"):
            with self.subTest(suffix=suffix):
                source = FIXTURES / f"corpus.{suffix}"
                compressed = self.root / f"corpus.{suffix}.gz"
                compressed.write_bytes(gzip.compress(source.read_bytes()))
                self.assertEqual(list(iter_corpus(source)), list(iter_corpus(compressed)))
                self.assertEqual(validate_corpus(compressed)["documents"], 3)

    def test_utf8_bom_and_multiline_tsv_fields(self):
        path = self.root / "multiline.tsv"
        path.write_text(
            '\ufefftext\ttitle\tid\n"First line\nSecond line"\tTitle\t001\n',
            encoding="utf-8",
            newline="",
        )
        self.assertEqual(list(iter_corpus(path)), [Document("001", "Title", "First line\nSecond line")])

    def test_tsv_preserves_crlf_inside_quoted_text(self):
        path = self.root / "windows.tsv"
        path.write_bytes(b'id\ttext\ttitle\r\n1\t"First\r\nSecond"\tTitle\r\n')
        self.assertEqual(next(iter_corpus(path)).text, "First\r\nSecond")

    def test_limit_does_not_parse_next_record(self):
        path = self.root / "limited.jsonl"
        path.write_text('{"id": "a", "text": "first"}\nNOT JSON\n', encoding="utf-8")
        self.assertEqual([record.id for record in iter_corpus(path, limit=1)], ["a"])
        with self.assertRaisesRegex(CorpusError, "line 2: invalid JSON"):
            list(iter_corpus(path))

    def test_limit_is_validated(self):
        for limit in (0, -1, True, 1.5, "1"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                iter_corpus(FIXTURES / "corpus.tsv", limit=limit)

    def test_invalid_records_report_source_line(self):
        invalid = [
            {"text": "passage"},
            {"id": " ", "text": "passage"},
            {"id": True, "text": "passage"},
            {"id": 1.5, "text": "passage"},
            {"id": [], "text": "passage"},
            {"id": "a"},
            {"id": "a", "text": " "},
            {"id": "a", "text": 42},
            {"id": "a", "text": "passage", "title": 42},
            ["not", "an object"],
        ]
        for record in invalid:
            with self.subTest(record=record):
                path = self.write_jsonl([record])
                with self.assertRaisesRegex(CorpusError, "corpus.jsonl:line 1"):
                    list(iter_corpus(path))

    def test_invalid_tsv_headers_rows_and_quoting(self):
        values = [
            "id\ttext\na\tpassage\n",
            "id\ttext\ttitle\tid\na\tpassage\tTitle\tb\n",
            "id\ttext\ttitle\na\tpassage\n",
            'id\ttext\ttitle\na\t"unterminated\tTitle\n',
        ]
        for content in values:
            with self.subTest(content=content):
                path = self.root / "bad.tsv"
                path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(CorpusError, "line"):
                    list(iter_corpus(path))

    def test_duplicate_ids_fail_full_validation_but_are_not_silently_dropped(self):
        path = self.write_jsonl([{"id": 1, "text": "first"}, {"id": "1", "text": "second"}])
        self.assertEqual(len(list(iter_corpus(path))), 2)
        with self.assertRaisesRegex(CorpusError, "document 2: duplicate id '1'"):
            validate_corpus(path)

    def test_empty_corpus_rejected_by_validation(self):
        for name, content in (("empty.tsv", "id\ttext\ttitle\n"), ("empty.jsonl", "\n")):
            with self.subTest(name=name):
                path = self.root / name
                path.write_text(content, encoding="utf-8")
                self.assertEqual(list(iter_corpus(path)), [])
                with self.assertRaisesRegex(CorpusError, "no passages"):
                    validate_corpus(path)

    def test_missing_unsupported_and_invalid_utf8(self):
        with self.assertRaises(FileNotFoundError):
            list(iter_corpus(self.root / "missing.tsv"))
        with self.assertRaisesRegex(CorpusError, "expected .tsv"):
            list(iter_corpus(self.root / "corpus.csv"))
        path = self.root / "invalid.jsonl"
        path.write_bytes(b'\xff\xfe')
        with self.assertRaisesRegex(CorpusError, "cannot read corpus"):
            validate_corpus(path)

    def test_corrupted_gzip_is_rejected(self):
        original = gzip.compress((FIXTURES / "corpus.tsv").read_bytes())
        bad_streams = [b"not gzip", original[:-6], original[:-8] + b"\x00" * 8]
        for payload in bad_streams:
            with self.subTest(payload=payload[:8]):
                path = self.root / "broken.tsv.gz"
                path.write_bytes(payload)
                with self.assertRaises(CorpusError):
                    validate_corpus(path)

    def test_sample_preserves_passages_and_records_hashes(self):
        source = FIXTURES / "corpus.jsonl"
        output = self.root / "nested" / "subset.jsonl"
        result = sample_corpus(source, output, limit=2)
        self.assertEqual(result, output)
        self.assertEqual(list(iter_corpus(output)), list(iter_corpus(source, limit=2)))
        metadata = json.loads(output.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["documents"], 2)
        self.assertEqual(metadata["selection"], "first_n")
        self.assertEqual(metadata["source_sha256"], sha256(source.read_bytes()).hexdigest())
        self.assertEqual(metadata["sha256"], sha256(output.read_bytes()).hexdigest())
        self.assertEqual(metadata["size_bytes"], output.stat().st_size)
        self.assertEqual(validate_corpus(output)["documents"], 2)
        self.assertEqual(list(output.parent.glob("*.part")), [])

    def test_sample_short_source_and_gzip_input(self):
        source = self.root / "source.tsv.gz"
        source.write_bytes(gzip.compress((FIXTURES / "corpus.tsv").read_bytes()))
        output = sample_corpus(source, self.root / "subset.jsonl", limit=100)
        self.assertEqual(len(list(iter_corpus(output))), 3)

    def test_sample_never_overwrites_source_or_existing_outputs(self):
        source = self.write_jsonl([{"id": "1", "text": "passage"}])
        before = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "differ"):
            sample_corpus(source, source, limit=1)
        output = self.root / "subset.jsonl"
        output.write_text("existing", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            sample_corpus(source, output, limit=1)
        self.assertEqual(output.read_text(encoding="utf-8"), "existing")
        self.assertEqual(source.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, ".jsonl"):
            sample_corpus(source, self.root / "subset.tsv", limit=1)

    def test_failed_sample_is_not_promoted(self):
        source = self.root / "bad.jsonl"
        source.write_text('{"id":"a","text":"first"}\nbroken\n', encoding="utf-8")
        output = self.root / "subset.jsonl"
        with self.assertRaises(CorpusError):
            sample_corpus(source, output, limit=2)
        self.assertFalse(output.exists())
        self.assertFalse(output.with_suffix(".manifest.json").exists())
        self.assertEqual(list(self.root.glob("*.part")), [])

    def test_cli_validation_and_sample(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(["validate", "--input", str(FIXTURES / "corpus.tsv")]), 0)
        self.assertEqual(json.loads(stdout.getvalue())["documents"], 3)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "sample", "--input", str(FIXTURES / "corpus.tsv"),
                "--output", str(self.root / "subset.jsonl"), "--limit", "1",
            ]), 0)
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(main(["validate", "--input", str(self.root / "missing.tsv")]), 1)
        self.assertIn("error:", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_installed_package_imports_from_another_project_without_model_dependencies(self):
        code = (
            "import sys; from rag_pipeline import Document; "
            "from rag_pipeline.data import iter_corpus; "
            "assert len(list(iter_corpus(sys.argv[1]))) == 3; "
            "assert not {'torch', 'transformers', 'faiss'} & sys.modules.keys()"
        )
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, str((FIXTURES / "corpus.tsv").resolve())],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()

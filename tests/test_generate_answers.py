"""Reader CLI artifacts, failure handling, and offline end-to-end generation."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import generate_answers
import rag_pipeline.reader as reader_package


HAS_READER = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "tokenizers"))


class FakeReader:
    calls = []

    def __init__(self, model_name_or_path, **kwargs):
        self.metadata = {"model_name": model_name_or_path, **kwargs}

    def generate_answer(self, question, context):
        self.calls.append((question, context))
        if question == "raise":
            raise RuntimeError("generation failed")
        return {"answer": "prediction", "context_tokens": 7, "prompt_tokens": 20, "output_tokens": 2, "reading_time": .25}


class GenerateAnswersTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "input.jsonl"
        self.output = self.root / "nested" / "predictions.jsonl"
        self.manifest = self.output.with_name(self.output.name + ".manifest.json")
        self.records = [
            {"id": "q1", "question": " Q ", "answers": ["GOLD_SECRET"], "extra": "keep", "ctxs": [
                {"id": "01", "title": "Title", "text": "alpha", "score": 1.5},
                {"id": "02", "title": "", "text": "beta", "score": .5},
                {"id": "ignored", "text": "not selected"},
            ]},
            {"question": "Who wrote it?", "ctxs": [{"text": "alpha"}, {"title": None, "text": "beta"}]},
        ]
        self.write_records(self.records)
        FakeReader.calls = []

    def write_records(self, records):
        self.source.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    def cli(self, *extra, reader_class=FakeReader):
        arguments = [
            "--input", str(self.source), "--output", str(self.output), "--model_name_or_path", "fixture",
            "--top_k", "2", *extra,
        ]
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(reader_package.__dict__, {"TransformersReader": reader_class}), redirect_stdout(stdout), redirect_stderr(stderr):
            code = generate_answers.main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def assert_no_artifacts(self):
        for path in (self.output, self.manifest, self.output.with_name(self.output.name + ".part"), self.manifest.with_name(self.manifest.name + ".part")):
            self.assertFalse(path.exists(), str(path))

    def test_context_predictions_and_manifest_provenance(self):
        code, stdout, stderr = self.cli()
        self.assertEqual(code, 0, stderr)
        self.assertEqual(Path(stdout.strip()), self.output.resolve())
        actual = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(FakeReader.calls, [(" Q ", "Title\nalpha\n\nbeta"), ("Who wrote it?", "alpha\n\nbeta")])
        for record, original in zip(actual, self.records):
            for key, value in original.items():
                self.assertEqual(record[key], value)
            self.assertEqual(record["prediction"], "prediction")
            self.assertEqual(record["reading_time"], .25)
            self.assertEqual(record["output_tokens"], 2)
        self.assertNotIn("GOLD_SECRET", str(FakeReader.calls))
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["input"]["sha256"], sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(manifest["output"]["sha256"], sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(manifest["output"]["examples"], 2)
        self.assertEqual(manifest["config"]["top_k"], 2)
        self.assertEqual(manifest["reader"]["device"], "cpu")
        self.assertEqual(manifest["reader"]["dtype"], "float32")
        self.assertEqual(manifest["reader"]["max_new_tokens"], 100)
        self.assertEqual(manifest["reader"]["prompt_template"], reader_package.QA_PROMPT_TEMPLATE)
        self.assertEqual(manifest["measurement"]["warmup_runs"], 0)

    def test_custom_prompt_and_runtime_flags_recorded(self):
        template = self.root / "prompt.txt"
        template.write_text("custom\n{context}\n{question}", encoding="utf-8")
        code, _, stderr = self.cli(
            "--prompt_template_file", str(template), "--device", "cuda:0", "--dtype", "float16",
            "--revision", "branch", "--local_files_only", "--cache_dir", str(self.root / "cache"),
            "--max_new_tokens", "7",
        )
        self.assertEqual(code, 0, stderr)
        metadata = json.loads(self.manifest.read_text(encoding="utf-8"))["reader"]
        self.assertEqual(metadata["prompt_template"], template.read_text(encoding="utf-8"))
        self.assertEqual(metadata["revision"], "branch")
        self.assertEqual(metadata["device"], "cuda:0")
        self.assertEqual(metadata["max_new_tokens"], 7)
        self.assertTrue(metadata["local_files_only"])

    def test_empty_input(self):
        self.source.write_text("\n", encoding="utf-8")
        code, _, stderr = self.cli()
        self.assertEqual(code, 0, stderr)
        self.assertEqual(self.output.read_bytes(), b"")
        self.assertEqual(json.loads(self.manifest.read_text(encoding="utf-8"))["output"]["examples"], 0)

    def test_existing_final_or_staged_files_are_preserved(self):
        self.output.parent.mkdir()
        for path in (self.output, self.manifest, self.output.with_name(self.output.name + ".part"), self.manifest.with_name(self.manifest.name + ".part")):
            with self.subTest(path=path):
                path.write_text("existing", encoding="utf-8")
                code, _, stderr = self.cli()
                self.assertEqual(code, 1)
                self.assertIn("must be new", stderr)
                self.assertEqual(path.read_text(encoding="utf-8"), "existing")
                path.unlink()

    def test_bad_record_after_success_has_no_committed_or_partial_output(self):
        for record in ({"question": "Q"}, {"question": " "}, {"question": "Q", "ctxs": []}, {"question": "Q", "ctxs": [{"text": "alpha"}]}, {**self.records[1], "answers": [3]}, {**self.records[1], "ctxs": [{"text": " "}, {"text": "beta"}]}, {**self.records[1], "question": "raise"}):
            with self.subTest(record=record):
                self.write_records([self.records[0], record])
                code, _, stderr = self.cli()
                self.assertEqual(code, 1)
                self.assertIn("line 2", stderr)
                self.assert_no_artifacts()
        self.write_records([self.records[0]])
        with self.source.open("a", encoding="utf-8") as stream:
            stream.write("NOT JSON\n")
        code, _, stderr = self.cli()
        self.assertEqual(code, 1)
        self.assertIn("line 2", stderr)
        self.assert_no_artifacts()

    def test_input_changed_during_generation_is_rejected(self):
        source = self.source
        class ChangingReader(FakeReader):
            def generate_answer(self, question, context):
                with source.open("a", encoding="utf-8") as stream:
                    stream.write("\n")
                return super().generate_answer(question, context)
        code, _, stderr = self.cli(reader_class=ChangingReader)
        self.assertEqual(code, 1)
        self.assertIn("input changed", stderr)
        self.assert_no_artifacts()

    def test_manifest_commit_failure_rolls_back_own_output(self):
        replace = Path.replace
        def fail_manifest(path, target):
            if Path(target) == self.manifest:
                raise OSError("manifest commit failed")
            return replace(path, target)
        with patch.object(Path, "replace", fail_manifest):
            code, _, stderr = self.cli()
        self.assertEqual(code, 1)
        self.assertIn("manifest commit failed", stderr)
        self.assert_no_artifacts()

    @unittest.skipUnless(HAS_READER, "requires model dependencies")
    def test_real_tiny_reader_cli_from_another_working_directory(self):
        from tests.test_reader import save_tiny_reader
        checkpoint = self.root / "model"
        save_tiny_reader(checkpoint)
        template = self.root / "custom.txt"
        template.write_text("custom\n{question}\n{context}", encoding="utf-8")
        script = Path(__file__).resolve().parents[1] / "generate_answers.py"
        environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        result = subprocess.run([
            sys.executable, str(script), "--input", str(self.source), "--output", str(self.output),
            "--model_name_or_path", str(checkpoint), "--top_k", "2", "--max_new_tokens", "3",
            "--prompt_template_file", str(template), "--local_files_only",
        ], cwd=self.root, capture_output=True, text=True, timeout=90, env=environment)
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        metadata = json.loads(self.manifest.read_text(encoding="utf-8"))["reader"]
        self.assertEqual(metadata["prompt_template"], template.read_text(encoding="utf-8"))
        self.assertEqual(metadata["generation"]["eos_token_id"], [2, 3])
        self.assertEqual(len(actual), 2)
        self.assertEqual(actual[0]["answers"], ["GOLD_SECRET"])
        for record in actual:
            self.assertIsInstance(record["prediction"], str)
            self.assertTrue(1 <= record["output_tokens"] <= 3)
            self.assertGreater(record["prompt_tokens"], record["context_tokens"])
            self.assertGreaterEqual(record["reading_time"], 0)


class OptionalReaderTests(unittest.TestCase):
    def test_pure_formatting_imports_without_ml_then_inference_has_actionable_error(self):
        root = Path(__file__).resolve().parents[1]
        code = """
import sys
sys.path.insert(0, sys.argv[1])
from rag_pipeline.reader import format_context, build_qa_prompt
assert format_context([{'text': 'alpha'}]) == 'alpha'
assert not {'torch', 'numpy', 'transformers', 'faiss'} & sys.modules.keys()
from rag_pipeline.reader import TransformersReader
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-S", "-c", code, str(root)], cwd=directory, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('pip install -e ".[reader]"', result.stderr)
        self.assertNotIn("AssertionError", result.stderr)

    def test_cli_help_without_dependencies(self):
        script = Path(__file__).resolve().parents[1] / "generate_answers.py"
        result = subprocess.run([sys.executable, "-S", str(script), "--help"], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--prompt_template_file", result.stdout)


if __name__ == "__main__":
    unittest.main()

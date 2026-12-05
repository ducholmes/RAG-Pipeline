"""Canonical QA records, pinned HF routing and local Parquet integration."""

import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rag_pipeline.data import import_qa, iter_qa, prepare_qa, validate_qa


HAS_QA = all(importlib.util.find_spec(name) is not None for name in ("datasets", "pyarrow", "huggingface_hub"))
COMMIT = "a" * 40


class QATests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.output = self.root / "qa.jsonl"

    def manifest(self):
        return json.loads(self.output.with_name(self.output.name + ".manifest.json").read_text(encoding="utf-8"))

    def hf(self, rows):
        api = Mock()
        api.dataset_info.return_value.sha = COMMIT
        load = Mock(return_value=rows)
        download = Mock(return_value=str(self.root / "dev.parquet"))
        modules = {
            "datasets": SimpleNamespace(load_dataset=load),
            "huggingface_hub": SimpleNamespace(HfApi=Mock(return_value=api), hf_hub_download=download),
        }
        return modules, api, load, download

    def test_hf_three_adapters_pin_config_split_and_answers(self):
        cases = [
            ("nq", {"question": " Q ", "answer": ["alpha", "beta"]}, "nq_open", ["alpha", "beta"], "nq:dev:0"),
            ("triviaqa", {"question_id": "tc_1", "question": "Q", "answer": {"value": "United States", "aliases": ["USA", "United States", "U.S."]}}, "unfiltered.nocontext", ["United States", "USA", "U.S."], "tc_1"),
            ("hotpotqa", {"id": "h1", "question": "Q", "answer": "yes", "context": {"title": ["GOLD"]}, "supporting_facts": ["GOLD"]}, "fullwiki", ["yes"], "h1"),
        ]
        for name, row, config, answers, identifier in cases:
            with self.subTest(name=name):
                output = self.root / f"{name}.jsonl"
                modules, api, load, download = self.hf([row, row])
                with patch.dict(sys.modules, modules):
                    prepare_qa(name, output, split="validation", revision="branch", limit=1, cache_dir=self.root / "cache")
                manifest = json.loads(output.with_name(output.name + ".manifest.json").read_text(encoding="utf-8"))
                actual = list(iter_qa(output))
                self.assertEqual(actual[0]["answers"], answers)
                self.assertEqual(actual[0]["id"], identifier)
                self.assertEqual(actual[0]["question"], row["question"])
                self.assertNotIn("context", actual[0])
                self.assertNotIn("ctxs", actual[0])
                self.assertEqual(manifest["split"], "dev")
                self.assertEqual(manifest["source_split"], "validation")
                self.assertEqual(manifest["source_examples"], 2)
                self.assertEqual(load.call_args.kwargs["revision"], COMMIT)
                self.assertEqual(load.call_args.kwargs["name"], config)
                self.assertEqual(api.dataset_info.call_args.kwargs["revision"], "branch")
                download.assert_not_called()

    def test_2wiki_uses_exact_selected_repo_and_native_dev_parquet(self):
        (self.root / "dev.parquet").write_bytes(b"fixture parquet bytes")
        rows = [{"_id": "2w1", "question": "Q", "answer": "no", "context": "serialized GOLD annotations"}]
        modules, _, load, download = self.hf(rows)
        with patch.dict(sys.modules, modules):
            prepare_qa("2wiki", self.output, split="validation")
        self.assertEqual(download.call_args.kwargs, {"repo_id": "xanhho/2WikiMultihopQA", "repo_type": "dataset", "filename": "dev.parquet", "revision": COMMIT, "cache_dir": None})
        self.assertEqual(load.call_args.args, ("parquet",))
        self.assertEqual(load.call_args.kwargs["split"], "dev")
        self.assertEqual(load.call_args.kwargs["data_files"], {"dev": str(self.root / "dev.parquet")})
        self.assertEqual(self.manifest()["source_split"], "dev")
        self.assertEqual(list(iter_qa(self.output))[0], {"id": "2w1", "question": "Q", "answers": ["no"]})

    def test_import_json_jsonl_gzip_aliases_and_context_order(self):
        records = [{"_id": "01", "query": " Q ", "answer": "alpha", "extra": "keep", "ctxs": [
            {"id": 3, "text": " beta ", "title": None, "score": "2.5"}, {"text": "alpha"},
        ]}, {"question": "Other", "answers": []}]
        for name, contents in (("source.json", json.dumps({"data": records})), ("source.jsonl", "\n".join(json.dumps(r) for r in records))):
            for compressed in (False, True):
                with self.subTest(name=name, compressed=compressed):
                    source = self.root / (name + (".gz" if compressed else ""))
                    if compressed:
                        with gzip.open(source, "wt", encoding="utf-8") as stream:
                            stream.write(contents)
                    else:
                        source.write_text(contents, encoding="utf-8")
                    output = self.root / (source.name + ".converted.jsonl")
                    import_qa(source, output, dataset="paper", split="dev")
                    actual = list(iter_qa(output))
                    self.assertEqual(actual[0]["question"], " Q ")
                    self.assertEqual(actual[0]["ctxs"][0]["id"], "3")
                    self.assertEqual(actual[0]["ctxs"][0]["text"], " beta ")
                    self.assertEqual(actual[0]["ctxs"][0]["score"], 2.5)
                    self.assertEqual(actual[0]["ctxs"][1]["id"], "01:ctx:2")
                    self.assertEqual(actual[0]["extra"], "keep")
                    self.assertEqual(actual[1]["id"], "paper:dev:1")
                    self.assertEqual(validate_qa(output)["unlabeled_examples"], 1)
                    with self.assertRaisesRegex(ValueError, "missing ctxs"):
                        validate_qa(output, require_ctxs=True)

    def test_limit_ids_duplicate_questions_and_bad_scores(self):
        source = self.root / "source.jsonl"
        source.write_text('{"question":"Q"}\n{"question":"Q2"}\n', encoding="utf-8")
        full = list(iter_qa(source, dataset="nq"))
        self.assertEqual(list(iter_qa(source, dataset="nq", limit=1)), full[:1])
        for records in ([{"id": 1, "question": "Q"}, {"id": "1", "question": "Q2"}], [{"question": "Q", "ctxs": [{"text": "C", "score": "NaN"}]}], [{"question": "Q", "answers": [3]}]):
            source.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
            with self.assertRaises(ValueError):
                list(iter_qa(source))

    def test_unlabeled_benchmark_and_duplicate_ids_do_not_commit(self):
        for rows in ([{"id": "x", "question": "Q", "answer": ""}], [{"id": "x", "question": "Q", "answer": "A"}] * 2):
            modules, _, _, _ = self.hf(rows)
            with patch.dict(sys.modules, modules), self.assertRaises(ValueError):
                prepare_qa("hotpotqa", self.output)
            self.assertFalse(self.output.exists())
            self.assertFalse(self.output.with_name(self.output.name + ".manifest.json").exists())
            self.assertFalse(self.output.with_name(self.output.name + ".part").exists())

    def test_optional_imports_and_cli_without_dependencies(self):
        root = Path(__file__).resolve().parents[1]
        code = """
import sys
sys.path.insert(0, sys.argv[1])
from rag_pipeline.data import iter_qa, validate_qa, prepare_qa
from rag_pipeline.evaluation import score_answer
assert not {'torch', 'transformers', 'faiss', 'datasets', 'huggingface_hub', 'numpy'} & sys.modules.keys()
prepare_qa('nq', sys.argv[2])
"""
        result = subprocess.run([sys.executable, "-S", "-c", code, str(root), str(self.output)], cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('pip install -e ".[qa]"', result.stderr)
        self.assertNotIn("AssertionError", result.stderr)
        result = subprocess.run([sys.executable, "-S", str(root / "prepare_qa.py"), "--help"], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(HAS_QA, "requires QA extra")
    def test_actual_local_parquet_loader_with_mocked_hub_download(self):
        from datasets import Dataset
        path = self.root / "dev.parquet"
        Dataset.from_list([{"_id": "local1", "question": "Q", "answer": "alpha", "context": "GOLD"}]).to_parquet(path)
        with patch("huggingface_hub.HfApi.dataset_info", return_value=SimpleNamespace(sha=COMMIT)), patch("huggingface_hub.hf_hub_download", return_value=str(path)):
            prepare_qa("2wiki", self.output, cache_dir=self.root / "cache")
        self.assertEqual(self.manifest()["source_file"], "dev.parquet")
        self.assertEqual(list(iter_qa(self.output))[0]["id"], "local1")


if __name__ == "__main__":
    unittest.main()

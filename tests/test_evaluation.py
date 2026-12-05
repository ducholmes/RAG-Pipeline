"""EXIT answer scoring and aggregation, with no optional dependencies."""

import ast
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
import statistics
import string
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rag_pipeline.evaluation import ResultSummary, exact_match, normalize_answer, score_answer, token_f1, evaluate_predictions


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_aliases(self):
        self.assertEqual(normalize_answer(" The, CAT!\n"), "cat")
        self.assertEqual(exact_match("A cat.", "cat"), 1)
        self.assertAlmostEqual(token_f1("cat cat dog", "cat dog dog"), 2 / 3)
        self.assertEqual(token_f1("", "the"), 1)
        self.assertEqual(token_f1("", "cat"), 0)
        self.assertEqual(score_answer("USA", ["United States", "USA"]), (1, 1))
        self.assertEqual(score_answer("wrong", []), (None, None))
        with self.assertRaises(ValueError):
            score_answer(3, [])

    def test_matches_actual_exit_functions(self):
        source = Path(__file__).resolve().parents[2] / "EXIT-RAG" / "reproduce.py"
        if not source.is_file():
            self.skipTest("EXIT reference not present")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {"normalize_answer", "exact_match", "token_f1", "score_answer"}]
        namespace = {"re": re, "string": string, "Counter": Counter}
        for function in functions:
            function.returns = None
            for argument in function.args.args:
                argument.annotation = None
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
        for prediction, answers in (("A cat!", ["cat"]), ("", [""]), ("cat cat dog", ["cat dog dog"]), ("USA", ["US", "USA"]), ("yes", ["yes indeed"]), ("a", [])):
            self.assertEqual(score_answer(prediction, answers), namespace["score_answer"](prediction, answers))

    def test_repeats_use_first_quality_tokens_and_all_times_once(self):
        summary = ResultSummary()
        record = {"prediction": "ignored", "answers": ["cat"], "reading_time": 99, "context_tokens": 999,
                  "runs": [{"prediction": "cat", "original_tokens": 10, "context_tokens": 5, "reading_time": 1},
                           {"prediction": "wrong", "context_tokens": 100, "reading_time": 3}]}
        scored = summary.add(record)
        result = summary.finish()
        self.assertEqual(scored["prediction"], "cat")
        self.assertEqual(scored["f1"], 1)
        self.assertEqual(result["examples"], 1)
        self.assertEqual(result["latency_seconds"]["reading_time"], {"count": 2, "mean": 2, "std": 1})
        self.assertEqual(result["tokens"]["context_tokens"]["sum"], 5)
        self.assertEqual(result["tokens"]["retained_fraction"], .5)
        self.assertEqual(result["latency_seconds"]["retrieval_time"]["mean"], None)

    def test_missing_measurements_zero_denominator_and_unlabeled(self):
        summary = ResultSummary()
        summary.add({"prediction": "", "answers": [], "original_tokens": 0, "context_tokens": 0, "reading_time": 0})
        result = summary.finish()
        self.assertEqual(result["unscored_examples"], 1)
        self.assertIsNone(result["metrics_percent"]["f1"])
        self.assertIsNone(result["tokens"]["retained_fraction"])
        self.assertEqual(result["latency_seconds"]["reading_time"]["std"], 0)
        self.assertIsNone(ResultSummary().finish()["tokens"]["output_tokens"]["mean"])

    def test_invalid_measurements(self):
        for field, value in (("reading_time", -1), ("reading_time", float("nan")), ("reading_time", True), ("context_tokens", 1.5), ("context_tokens", -1)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                ResultSummary().add({"prediction": "answer", field: value})

    def test_evaluate_reader_jsonl_cli_and_manifest_commit_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "answers.jsonl"
            source.write_text('{"question":"Q","prediction":"A cat","answers":["cat"],"context_tokens":2,"reading_time":0.5}\n', encoding="utf-8")
            output = root / "evaluation"
            script = Path(__file__).resolve().parents[1] / "evaluate.py"
            result = subprocess.run([sys.executable, "-I", str(script), "--input", str(source), "--output_dir", str(output)], cwd=root, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["metrics_percent"]["exact_match"], 100)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["complete"])
            with self.assertRaises(FileExistsError):
                evaluate_predictions(source, output)
            broken = root / "broken"
            replace = Path.replace
            def fail(path, target):
                if Path(target).name == "manifest.json":
                    raise OSError("failed commit")
                return replace(path, target)
            with patch.object(Path, "replace", fail), self.assertRaisesRegex(OSError, "failed commit"):
                evaluate_predictions(source, broken)
            self.assertEqual(list(broken.iterdir()), [])
            source.write_text('{"prediction":"ok"}\nBAD JSON\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                evaluate_predictions(source, root / "invalid")
            self.assertEqual(list((root / "invalid").iterdir()), [])


if __name__ == "__main__":
    unittest.main()

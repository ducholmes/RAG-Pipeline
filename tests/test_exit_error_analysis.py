"""Offline unit tests for EXIT root-cause error analysis and CLI."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import analyze_exit_errors
from methods.exit import analyze_exit_errors as run_analysis, format_markdown_report


class EXITErrorAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_rag_pipeline_format_root_causes_and_bridge_links(self) -> None:
        # q1: regression - Hop-2 missed gold doc ("Blue Note") with near_miss score 0.41 and forward bridge link
        # q2: regression - answer only in omitted selected-doc title ("Moonrise") + anaphora ("It ...")
        # q3: regression - answer kept but wrong, reranking by max score moves answer doc (doc 1) before doc 0
        # q4: regression - empty compressed context
        # q5: exit_gain - baseline wrong, EXIT correct
        # q6: both_correct
        ctxs_q1 = [
            {"id": "1a", "title": "Miles Davis", "text": "Miles Davis recorded for Blue Note in the 1950s."},
            {"id": "1b", "title": "Blue Note", "text": "Blue Note was founded by Alfred Lion."},
            {"id": "1c", "title": "Noise One", "text": "Blue Note is also mentioned in trivia here."},
        ]
        ctxs_q2 = [
            {"id": "2a", "title": "Moonrise", "text": "It was directed by Wes Anderson in 2012."},
            {"id": "2b", "title": "Noise Two", "text": "Unrelated film fact."},
        ]
        ctxs_q3 = [
            {"id": "3a", "title": "Filler Doc", "text": "Somewhat relevant background statement."},
            {"id": "3b", "title": "Answer Doc", "text": "The winner was Marie Curie."},
        ]
        ctxs_q4 = [
            {"id": "4a", "title": "Hidden Fact", "text": "Mount Everest sits in Nepal."},
        ]
        ctxs_q5 = [
            {"id": "5a", "title": "Target Doc", "text": "Python was created by Guido van Rossum."},
        ]
        ctxs_q6 = [
            {"id": "6a", "title": "Paris", "text": "Paris is the capital of France."},
        ]

        baseline = [
            {"id": "q1", "question": "Who founded the label Miles Davis recorded for?", "answers": ["Alfred Lion"], "prediction": "Alfred Lion", "exact_match": 1.0, "f1": 1.0, "original_tokens": 40, "ctxs": ctxs_q1},
            {"id": "q2", "question": "Which film was directed by Wes Anderson in 2012?", "answers": ["Moonrise"], "prediction": "Moonrise", "exact_match": 1.0, "f1": 1.0, "original_tokens": 30, "ctxs": ctxs_q2},
            {"id": "q3", "question": "Who won the prize?", "answers": ["Marie Curie"], "prediction": "Marie Curie", "exact_match": 1.0, "f1": 1.0, "original_tokens": 25, "ctxs": ctxs_q3},
            {"id": "q4", "question": "Where is Mount Everest?", "answers": ["Nepal"], "prediction": "Nepal", "exact_match": 1.0, "f1": 1.0, "original_tokens": 20, "ctxs": ctxs_q4},
            {"id": "q5", "question": "Who created Python?", "answers": ["Guido van Rossum"], "prediction": "Someone else", "exact_match": 0.0, "f1": 0.0, "original_tokens": 22, "ctxs": ctxs_q5},
            {"id": "q6", "question": "Capital of France?", "answers": ["Paris"], "prediction": "Paris", "exact_match": 1.0, "f1": 1.0, "original_tokens": 15, "ctxs": ctxs_q6},
        ]
        exit_preds = [
            {"id": "q1", "question": "Who founded the label Miles Davis recorded for?", "answers": ["Alfred Lion"], "prediction": "Miles Davis", "exact_match": 0.0, "f1": 0.0, "context": "Miles Davis recorded for Blue Note in the 1950s.", "context_tokens": 9, "original_tokens": 40, "ctxs": ctxs_q1},
            {"id": "q2", "question": "Which film was directed by Wes Anderson in 2012?", "answers": ["Moonrise"], "prediction": "Unknown", "exact_match": 0.0, "f1": 0.0, "context": "It was directed by Wes Anderson in 2012.", "context_tokens": 8, "original_tokens": 30, "ctxs": ctxs_q2},
            {"id": "q3", "question": "Who won the prize?", "answers": ["Marie Curie"], "prediction": "Nobody", "exact_match": 0.0, "f1": 0.0, "context": "Somewhat relevant background statement.\n\nThe winner was Marie Curie.", "context_tokens": 9, "original_tokens": 25, "ctxs": ctxs_q3},
            {"id": "q4", "question": "Where is Mount Everest?", "answers": ["Nepal"], "prediction": "Unknown", "exact_match": 0.0, "f1": 0.0, "context": "", "context_tokens": 0, "original_tokens": 20, "ctxs": ctxs_q4},
            {"id": "q5", "question": "Who created Python?", "answers": ["Guido van Rossum"], "prediction": "Guido van Rossum", "exact_match": 1.0, "f1": 1.0, "context": "Python was created by Guido van Rossum.", "context_tokens": 7, "original_tokens": 22, "ctxs": ctxs_q5},
            {"id": "q6", "question": "Capital of France?", "answers": ["Paris"], "prediction": "Paris", "exact_match": 1.0, "f1": 1.0, "context": "Paris is the capital of France.", "context_tokens": 6, "original_tokens": 15, "ctxs": ctxs_q6},
        ]
        scores = [
            {
                "query": "Who founded the label Miles Davis recorded for?",
                "doc_ids": ["1a", "1b", "1c"],
                "sentences": [
                    "Miles Davis recorded for Blue Note in the 1950s.",
                    "Blue Note was founded by Alfred Lion.",
                    "Blue Note is also mentioned in trivia here.",
                ],
                "relevance_scores": [0.92, 0.41, 0.12],
                "document_indices": [0, 1, 2],
            },
            {
                "query": "Which film was directed by Wes Anderson in 2012?",
                "doc_ids": ["2a", "2b"],
                "sentences": ["It was directed by Wes Anderson in 2012.", "Unrelated film fact."],
                "relevance_scores": [0.85, 0.05],
                "document_indices": [0, 1],
            },
            {
                "query": "Who won the prize?",
                "doc_ids": ["3a", "3b"],
                "sentences": ["Somewhat relevant background statement.", "The winner was Marie Curie."],
                "relevance_scores": [0.55, 0.94],
                "document_indices": [0, 1],
            },
            {
                "query": "Where is Mount Everest?",
                "doc_ids": ["4a"],
                "sentences": ["Mount Everest sits in Nepal."],
                "relevance_scores": [0.22],
                "document_indices": [0],
            },
            {
                "query": "Who created Python?",
                "doc_ids": ["5a"],
                "sentences": ["Python was created by Guido van Rossum."],
                "relevance_scores": [0.96],
                "document_indices": [0],
            },
            {
                "query": "Capital of France?",
                "doc_ids": ["6a"],
                "sentences": ["Paris is the capital of France."],
                "relevance_scores": [0.99],
                "document_indices": [0],
            },
        ]
        dataset = [
            {
                "_id": "q1",
                "question": "Who founded the label Miles Davis recorded for?",
                "supporting_facts": [["Miles Davis", 0], ["Blue Note", 0]],
            },
            {
                "_id": "q2",
                "question": "Which film was directed by Wes Anderson in 2012?",
                "supporting_facts": [["Moonrise", 0]],
            },
        ]

        result = run_analysis(baseline, exit_preds, score_records=scores, dataset_records=dataset, top_k=20)
        self.assertEqual(result["overview"]["paired_examples"], 6)
        self.assertEqual(result["overview"]["examples_with_scores"], 6)
        self.assertEqual(result["contingency"]["both_correct"], 1)
        self.assertEqual(result["contingency"]["exit_regression"], 4)
        self.assertEqual(result["contingency"]["exit_gain"], 1)
        self.assertEqual(result["contingency"]["both_wrong"], 0)

        rc = result["root_causes"]["exit_regression"]
        self.assertEqual(rc["total"], 4)
        self.assertEqual(rc["empty_context"], 1)
        self.assertEqual(rc["answer_only_in_selected_doc_title"], 1)
        self.assertEqual(rc["anaphora_without_title"], 1)
        self.assertEqual(rc["answer_kept_but_wrong"], 1)
        self.assertEqual(rc["rerank_improves_answer_rank"], 1)
        self.assertEqual(rc["dropped_answer_sent_buckets"]["near_miss_0.30_0.50"], 1)
        self.assertEqual(rc["dropped_answer_sent_buckets"]["soft_miss_0.15_0.30"], 1)
        self.assertEqual(rc["single_doc_selected"], 2)  # q1 and q2
        self.assertEqual(rc["single_doc_best_unselected_buckets"]["near_miss_0.30_0.50"], 1)

        sf_reg = rc["supporting_facts"]
        self.assertEqual(sf_reg["retrieved_all_gold"], 2)
        self.assertEqual(sf_reg["exit_kept_all_gold"], 1)  # q2
        self.assertEqual(sf_reg["exit_kept_partial_gold"], 1)  # q1
        self.assertEqual(sf_reg["missed_gold_score_buckets"]["near_miss_0.30_0.50"], 1)
        self.assertEqual(sf_reg["bridge_forward_title_in_kept_sentences"], 1)
        self.assertEqual(sf_reg["bridge_either_direction"], 1)
        self.assertAlmostEqual(sf_reg["mean_bridge_candidate_dropped_docs"], 1.0)

        self.assertEqual(len(result["regressions_sample"]), 4)
        self.assertEqual(len(result["gains_sample"]), 1)
        q1_sample = next(s for s in result["regressions_sample"] if s["id"] == "q1")
        self.assertIn("hop2_missed_gold", q1_sample["tags"])
        self.assertIn("bridge_forward_link", q1_sample["tags"])
        self.assertEqual(len(q1_sample["missed_gold_docs"]), 1)
        self.assertEqual(q1_sample["missed_gold_docs"][0]["title"], "Blue Note")

        report = format_markdown_report(result)
        self.assertIn("# EXIT Error Analysis Report", report)
        self.assertIn("Gold Supporting-Facts & Cross-Doc Bridge Analysis", report)
        self.assertIn("Hop-2 gold miss", report)

    def test_legacy_multipart_kaggle_cli_and_hf_supporting_facts(self) -> None:
        p0_base = self.root / "part0_orig.jsonl"
        p1_base = self.root / "part1_orig.jsonl"
        p0_exit = self.root / "part0_exit.jsonl"
        p1_exit = self.root / "part1_exit.jsonl"
        dataset_file = self.root / "hqa_meta.json"
        out_dir = self.root / "analysis_out"

        p0_base.write_text(
            json.dumps(
                {
                    "id": "k1",
                    "query": "Q1?",
                    "answers": ["Bob"],
                    "prediction": "Bob",
                    "em": 1.0,
                    "f1": 1.0,
                    "original_tokens": 50,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        p1_base.write_text(
            json.dumps(
                {
                    "id": "k2",
                    "query": "Q2?",
                    "answers": ["Alice"],
                    "prediction": "Wrong",
                    "em": 0.0,
                    "f1": 0.0,
                    "original_tokens": 40,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        p0_exit.write_text(
            json.dumps(
                {
                    "id": "k1",
                    "query": "Q1?",
                    "answers": ["Bob"],
                    "prediction": "Unknown",
                    "em": 0.0,
                    "f1": 0.0,
                    "compressed_context": "He met Doc B yesterday.",
                    "compressed_tokens": 6,
                    "sentences": ["He met Doc B yesterday.", "Doc B belongs to Bob."],
                    "relevance_scores": [0.91, 0.36],
                    "sentence_keys": [[0, 0], [1, 0]],
                    "sentence_selections": [True, False],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        p1_exit.write_text(
            json.dumps(
                {
                    "id": "k2",
                    "query": "Q2?",
                    "answers": ["Alice"],
                    "prediction": "Alice",
                    "em": 1.0,
                    "f1": 1.0,
                    "compressed_context": "Alice won the award.",
                    "compressed_tokens": 4,
                    "sentences": ["Alice won the award."],
                    "relevance_scores": [0.88],
                    "sentence_keys": [[0, 0]],
                    "sentence_selections": [True],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        dataset_file.write_text(
            json.dumps(
                [
                    {
                        "_id": "k1",
                        "question": "Q1?",
                        "ctxs": [
                            {"id": "c0", "title": "Doc A", "text": "He met Doc B yesterday."},
                            {"id": "c1", "title": "Doc B", "text": "Doc B belongs to Bob."},
                        ],
                        "supporting_facts": {"title": ["Doc A", "Doc B"], "sent_id": [0, 0]},
                    },
                    {
                        "_id": "k2",
                        "question": "Q2?",
                        "ctxs": [{"id": "c2", "title": "Doc C", "text": "Alice won the award."}],
                    },
                ]
            ),
            encoding="utf-8",
        )

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = analyze_exit_errors.main(
                [
                    "--baseline",
                    str(p0_base),
                    str(p1_base),
                    "--exit",
                    str(p0_exit),
                    str(p1_exit),
                    "--dataset",
                    str(dataset_file),
                    "--output_dir",
                    str(out_dir),
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertIn("# EXIT Error Analysis Report", stdout.getvalue())
        self.assertTrue((out_dir / "summary.json").is_file())
        self.assertTrue((out_dir / "report.md").is_file())
        self.assertTrue((out_dir / "regressions_sample.jsonl").is_file())
        self.assertTrue((out_dir / "gains_sample.jsonl").is_file())

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["overview"]["paired_examples"], 2)
        self.assertEqual(summary["contingency"]["exit_regression"], 1)
        self.assertEqual(summary["contingency"]["exit_gain"], 1)
        self.assertEqual(
            summary["root_causes"]["exit_regression"]["supporting_facts"]["bridge_forward_title_in_kept_sentences"],
            1,
        )

    def test_merge_complementary_dataset_files_with_different_ids(self) -> None:
        base_file = self.root / "base.jsonl"
        exit_file = self.root / "exit.jsonl"
        ctxs_file = self.root / "ctxs_only.jsonl"
        sf_file = self.root / "sf_only.json"
        out_dir = self.root / "merged_out"

        base_file.write_text(
            json.dumps(
                {
                    "id": "0",
                    "question": "Who founded the label Miles Davis recorded for?",
                    "answers": ["Alfred Lion"],
                    "prediction": "Alfred Lion",
                    "em": 1.0,
                    "f1": 1.0,
                    "original_tokens": 40,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        exit_file.write_text(
            json.dumps(
                {
                    "id": "0",
                    "question": "Who founded the label Miles Davis recorded for?",
                    "answers": ["Alfred Lion"],
                    "prediction": "Miles Davis",
                    "em": 0.0,
                    "f1": 0.0,
                    "compressed_context": "Miles Davis recorded for Blue Note.",
                    "compressed_tokens": 6,
                    "sentences": [
                        "Miles Davis recorded for Blue Note.",
                        "Blue Note was founded by Alfred Lion.",
                    ],
                    "relevance_scores": [0.92, 0.41],
                    "sentence_keys": [[0, 0], [1, 0]],
                    "sentence_selections": [True, False],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        ctxs_file.write_text(
            json.dumps(
                {
                    "id": "0",
                    "question": "Who founded the label Miles Davis recorded for?",
                    "ctxs": [
                        {"id": "c0", "title": "Miles Davis", "text": "Miles Davis recorded for Blue Note."},
                        {"id": "c1", "title": "Blue Note", "text": "Blue Note was founded by Alfred Lion."},
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sf_file.write_text(
            json.dumps(
                [
                    {
                        "_id": "5a8b1234",
                        "question": "Who founded the label Miles Davis recorded for?",
                        "supporting_facts": [["Miles Davis", 0], ["Blue Note", 0]],
                    }
                ]
            ),
            encoding="utf-8",
        )

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = analyze_exit_errors.main(
                [
                    "--baseline",
                    str(base_file),
                    "--exit",
                    str(exit_file),
                    "--dataset",
                    str(ctxs_file),
                    str(sf_file),
                    "--output_dir",
                    str(out_dir),
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["overview"]["examples_with_ctxs"], 1)
        sf_reg = summary["root_causes"]["exit_regression"]["supporting_facts"]
        self.assertEqual(sf_reg["examples_with_supporting_facts"], 1)
        self.assertEqual(sf_reg["retrieved_all_gold"], 1)
        self.assertEqual(sf_reg["exit_kept_partial_gold"], 1)
        self.assertEqual(sf_reg["bridge_forward_title_in_kept_sentences"], 1)

    def test_multichunk_same_title_gold_counts_as_kept(self) -> None:
        # Gold title "2014 S/S" appears in doc 0 (kept) AND doc 2 (dropped).
        # Previously all_titles_norm overwrote doc 0 with doc 2 and falsely reported Hop-2 miss.
        ctxs = [
            {"id": "c0", "title": "2014 S/S", "text": "2014 S/S is the debut album of WINNER."},
            {"id": "c1", "title": "Winner (band)", "text": "Winner was formed by YG Entertainment."},
            {"id": "c2", "title": "2014 S/S", "text": "Later track listing details."},
        ]
        baseline = [
            {
                "id": "m1",
                "question": "Who formed the group behind 2014 S/S?",
                "answers": ["YG Entertainment"],
                "prediction": "YG Entertainment",
                "em": 1.0,
                "f1": 1.0,
                "original_tokens": 30,
                "ctxs": ctxs,
            }
        ]
        exit_preds = [
            {
                "id": "m1",
                "question": "Who formed the group behind 2014 S/S?",
                "answers": ["YG Entertainment"],
                "prediction": "Unknown",
                "em": 0.0,
                "f1": 0.0,
                "context": "2014 S/S is the debut album of WINNER.\n\nWinner was formed by YG Entertainment.",
                "context_tokens": 14,
                "original_tokens": 30,
                "ctxs": ctxs,
                "sentences": [
                    "2014 S/S is the debut album of WINNER.",
                    "Winner was formed by YG Entertainment.",
                    "Later track listing details.",
                ],
                "relevance_scores": [0.98, 0.91, 0.05],
                "sentence_keys": [[0, 0], [1, 0], [2, 0]],
                "sentence_selections": [True, True, False],
            }
        ]
        dataset = [
            {
                "_id": "m1",
                "question": "Who formed the group behind 2014 S/S?",
                "supporting_facts": [["2014 S/S", 0], ["Winner (band)", 0]],
            }
        ]
        result = run_analysis(baseline, exit_preds, dataset_records=dataset)
        sf_all = result["overall_supporting_facts"]
        self.assertEqual(sf_all["retrieved_all_gold"], 1)
        self.assertEqual(sf_all["exit_kept_all_gold"], 1)
        self.assertEqual(sf_all["exit_kept_partial_gold"], 0)
        sf_reg = result["root_causes"]["exit_regression"]["supporting_facts"]
        self.assertEqual(sf_reg["exit_kept_all_gold"], 1)
        self.assertEqual(sf_reg["exit_kept_partial_gold"], 0)

    def test_imports_and_cli_help_without_optional_dependencies(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import methods.exit; "
            "assert not {'torch', 'transformers', 'peft', 'spacy', 'faiss', 'numpy'} & sys.modules.keys()"
        )
        result = subprocess.run(
            [sys.executable, "-S", "-c", code, str(repo_root)],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        help_result = subprocess.run(
            [sys.executable, "-S", str(repo_root / "analyze_exit_errors.py"), "--help"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--baseline", help_result.stdout)
        self.assertIn("--exit", help_result.stdout)
        self.assertIn("--scores", help_result.stdout)


if __name__ == "__main__":
    unittest.main()

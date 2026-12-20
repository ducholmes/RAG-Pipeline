"""Offline unit and CLI integration tests for Stage-2 bridge-conditioned rescoring."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import methods.exit as exit_package
from methods.exit import (
    VARIANT_PRESETS,
    CachedScoreEXITMethod,
    EXITMethod,
    EXITVariantConfig,
    apply_bridge_rescoring,
    assemble_context,
    extract_bridge_entity,
    prepare_candidates,
    resolve_variant_config,
    select_bridge_candidates,
)
from rag_pipeline import Document
from rag_pipeline.data import import_qa
import rag_pipeline.reader as reader_package
import run_exit


def _simple_split(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


class FakeBridgeScorer:
    """Returns low score without bridge clue and high score once clue is injected."""

    def __init__(self, *, use_triples: bool = True) -> None:
        self.use_triples = use_triples
        self.triple_calls: list[list[tuple[str, str, str]]] = []
        self.candidate_calls: list[tuple[str, list[str]]] = []
        if not use_triples:
            self.score_prompt_triples = None  # type: ignore[assignment]

    @property
    def metadata(self) -> dict:
        return {"type": "fake_bridge_scorer", "use_triples": self.use_triples}

    def _score_one(self, query: str, context: str, sentence: str) -> float:
        has_clue = ("Related fact:" in context) or ("Context clue:" in query)
        if "YG Entertainment" in sentence:
            return 0.92 if has_clue else 0.04
        if "debut album" in sentence:
            return 0.99
        return 0.12

    def score_prompt_triples(self, triples):
        self.triple_calls.append(list(triples))
        return [self._score_one(q, ctx, sent) for q, ctx, sent in triples]

    def score_candidates(self, question: str, candidates) -> list[float]:
        self.candidate_calls.append((question, [c.context for c in candidates]))
        return [self._score_one(question, c.context, c.sentence) for c in candidates]


class FakeReader:
    def __init__(self, *args, **kwargs) -> None:
        self.calls: list[tuple[str, str]] = []
        self.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())
        self.metadata = {"type": "fixture_reader", **kwargs}

    def generate_answer(self, question: str, context: str) -> dict:
        self.calls.append((question, context))
        answer = "YG Entertainment" if "YG Entertainment" in context else "Unknown"
        return {
            "answer": answer,
            "context_tokens": len(context.split()),
            "prompt_tokens": len(context.split()) + 8,
            "output_tokens": 2,
            "reading_time": 0.1,
        }


class BridgeUnitTests(unittest.TestCase):
    def test_extract_bridge_entity_disambiguation_stopwords_and_length(self) -> None:
        self.assertEqual(extract_bridge_entity("Winner (band)"), "Winner")
        self.assertEqual(extract_bridge_entity("  Planet Terror  "), "Planet Terror")
        self.assertEqual(extract_bridge_entity("A (film)"), "")
        self.assertEqual(extract_bridge_entity("The"), "")
        self.assertEqual(extract_bridge_entity("..."), "")
        self.assertEqual(extract_bridge_entity(""), "")

    def test_select_bridge_candidates_novelty_skip_selected_title_and_cap(self) -> None:
        query = "2014 S/S is the debut album of a South Korean boy group formed by who?"
        docs = [
            Document("d0", "2014 S/S", "2014 S/S is the debut album of South Korean group WINNER.", 5.0),
            Document("d1", "2014 S/S", "Another chunk of the same already-selected title.", 4.0),
            Document("d2", "South Korean", "Already in the query text, not a novel bridge.", 3.0),
            Document("d3", "Winner (band)", "Winner was formed by YG Entertainment.", 2.0),
            Document("d4", "Alpha Extra", "First anchor mentions Alpha Extra too.", 1.5),
            Document("d5", "Beta Extra", "Second anchor mentions Beta Extra.", 1.0),
            Document("d6", "Gamma Extra", "Second anchor mentions Gamma Extra.", 0.5),
        ]
        candidates = prepare_candidates(docs, _simple_split)
        # Only d0 (0.99) and d4? Wait: make d0 have 2 sentences via second chunk? Put second anchor in d0
        docs[0] = Document(
            "d0",
            "2014 S/S",
            "2014 S/S is the debut album of South Korean group WINNER. It mentions Alpha Extra, Beta Extra, and Gamma Extra.",
            5.0,
        )
        candidates = prepare_candidates(docs, _simple_split)
        # d0 s0=0.99 (mentions WINNER), d0 s1=0.70 (mentions Alpha/Beta/Gamma), all others dropped (<0.5)
        stage1_scores = [0.99, 0.70, 0.10, 0.10, 0.04, 0.25, 0.20, 0.05]

        bridges = select_bridge_candidates(
            query,
            candidates,
            stage1_scores,
            threshold=0.5,
            max_bridge_docs=2,
            min_anchor_score=0.5,
            require_novel_entity=True,
        )
        # Expected: d3 ("Winner (band)", anchor=0.99) first, then d4 ("Alpha Extra", anchor=0.70, stage1_max=0.25).
        # d1 skipped (title already selected), d2 skipped ("South Korean" already in query), d5/d6 capped out.
        self.assertEqual([b.document_index for b in bridges], [3, 4])
        self.assertEqual(bridges[0].entity, "Winner")
        self.assertAlmostEqual(bridges[0].anchor_score, 0.99)
        self.assertEqual(bridges[1].entity, "Alpha Extra")

        # When require_novel_entity=False, d2 ("South Korean") is eligible too.
        bridges_all = select_bridge_candidates(
            query,
            candidates,
            stage1_scores,
            threshold=0.5,
            max_bridge_docs=5,
            min_anchor_score=0.5,
            require_novel_entity=False,
        )
        self.assertIn(2, [b.document_index for b in bridges_all])

    def test_apply_bridge_rescoring_context_and_query_modes(self) -> None:
        query = "2014 S/S is the debut album of a South Korean boy group formed by who?"
        docs = [
            Document("d0", "2014 S/S", "2014 S/S is the debut album of South Korean group WINNER.", 5.0),
            Document("d1", "Winner (band)", "Winner was formed by YG Entertainment. Unrelated trivia.", 4.0),
        ]
        candidates = prepare_candidates(docs, _simple_split)
        stage1_scores = [0.99, 0.04, 0.02]

        # Mode A: context ("Related fact: ...")
        scorer_ctx = FakeBridgeScorer(use_triples=True)
        rescored_ctx, bridges_ctx = apply_bridge_rescoring(
            query, candidates, stage1_scores, scorer_ctx, VARIANT_PRESETS["exit_bridge_ctx"]
        )
        self.assertEqual([b.document_index for b in bridges_ctx], [1])
        self.assertGreaterEqual(rescored_ctx[1], 0.90)
        self.assertLess(rescored_ctx[2], 0.50)
        self.assertIn("Related fact:", scorer_ctx.triple_calls[0][0][1])
        self.assertIn("Winner (band)\nWinner was formed by YG Entertainment.", scorer_ctx.triple_calls[0][0][1])

        assembled, _, _ = assemble_context(candidates, rescored_ctx, VARIANT_PRESETS["exit_bridge_ctx"])
        self.assertEqual(
            assembled,
            "2014 S/S\n2014 S/S is the debut album of South Korean group WINNER.\n\n"
            "Winner (band)\nWinner was formed by YG Entertainment.",
        )

        # Mode B: query ("Context clue: ...") + fallback to score_candidates when score_prompt_triples absent
        scorer_q = FakeBridgeScorer(use_triples=False)
        rescored_q, _ = apply_bridge_rescoring(
            query, candidates, stage1_scores, scorer_q, VARIANT_PRESETS["exit_bridge_query"]
        )
        self.assertGreaterEqual(rescored_q[1], 0.90)
        self.assertEqual(len(scorer_q.candidate_calls), 1)
        self.assertIn("Context clue:", scorer_q.candidate_calls[0][0])

    def test_config_validation_guards(self) -> None:
        with self.assertRaises(ValueError):
            EXITVariantConfig(bridge_prompt_mode="invalid")
        with self.assertRaises(ValueError):
            EXITVariantConfig(bridge_max_docs=-1)
        with self.assertRaises(ValueError):
            EXITVariantConfig(bridge_threshold=1.5)
        with self.assertRaises(ValueError):
            EXITVariantConfig(bridge_min_anchor_score=-0.1)


class BridgeHybridAndCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.docs = [
            Document("p0", "2014 S/S", "2014 S/S is the debut album of South Korean group WINNER.", 5.0),
            Document("p1", "Winner (band)", "Winner was formed by YG Entertainment. Extra noise.", 4.0),
        ]
        self.query = "2014 S/S is the debut album of a South Korean boy group formed by who?"
        raw_qa = self.root / "raw.jsonl"
        raw_qa.write_text(
            json.dumps(
                {
                    "id": "h1",
                    "question": self.query,
                    "answers": ["YG Entertainment"],
                    "ctxs": [vars(doc) for doc in self.docs],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.imported = self.root / "qa.jsonl"
        import_qa(raw_qa, self.imported, dataset="hotpotqa", split="dev")

    def test_cached_method_requires_bridge_scorer_and_live_method_rescues(self) -> None:
        cache_path = self.root / "stage1_scores.jsonl"
        live_stage1 = EXITMethod(
            FakeBridgeScorer(use_triples=True),
            VARIANT_PRESETS["exit_title_dedup"],
            sentence_splitter=_simple_split,
            save_scores_path=cache_path,
        )
        out_stage1 = live_stage1(self.query, self.docs)
        self.assertNotIn("YG Entertainment", out_stage1)

        with self.assertRaisesRegex(ValueError, "bridge_scorer"):
            CachedScoreEXITMethod(cache_path, VARIANT_PRESETS["exit_bridge_ctx"])

        # Live EXITMethod with bridge_rescore enabled also rescues end-to-end
        live_bridge = EXITMethod(
            FakeBridgeScorer(use_triples=True),
            VARIANT_PRESETS["exit_bridge_ctx"],
            sentence_splitter=_simple_split,
        )
        out_live_bridge = live_bridge(self.query, self.docs)
        self.assertIn("Winner (band)\nWinner was formed by YG Entertainment.", out_live_bridge)

    def test_cli_hybrid_scores_cache_bridge_ctx_and_save_scores(self) -> None:
        stage1_cache = self.root / "stage1_scores.jsonl"
        stage1_cache.write_text(
            json.dumps(
                {
                    "query": self.query,
                    "doc_ids": ["p0", "p1"],
                    "sentences": [
                        "2014 S/S is the debut album of South Korean group WINNER.",
                        "Winner was formed by YG Entertainment.",
                        "Extra noise.",
                    ],
                    "relevance_scores": [0.99, 0.04, 0.02],
                    "document_indices": [0, 1, 1],
                    "sentence_indices": [0, 0, 1],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        saved_bridge_scores = self.root / "bridge_scores.jsonl"
        out_dir = self.root / "out_bridge"
        fake_scorer = FakeBridgeScorer(use_triples=True)

        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.dict(reader_package.__dict__, {"TransformersReader": FakeReader}),
            patch.object(exit_package, "EXITGemmaScorer", return_value=fake_scorer),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = run_exit.main(
                [
                    "--input",
                    str(self.imported),
                    "--output_dir",
                    str(out_dir),
                    "--reader_model",
                    "fixture",
                    "--top_k",
                    "2",
                    "--variant",
                    "exit_bridge_ctx",
                    "--scores_cache",
                    str(stage1_cache),
                    "--save_scores",
                    str(saved_bridge_scores),
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary["method"]["name"], "exit_bridge_ctx")
        self.assertEqual(summary["metrics_percent"]["exact_match"], 100.0)
        self.assertIn("bridge_scorer", summary["method"]["config"])

        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["pipeline"]["method"]["config"]["variant"]["bridge_rescore"])
        self.assertEqual(manifest["pipeline"]["method"]["config"]["variant"]["bridge_prompt_mode"], "context")

        saved_rows = [json.loads(line) for line in saved_bridge_scores.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(saved_rows), 1)
        self.assertGreaterEqual(saved_rows[0]["relevance_scores"][1], 0.90)
        self.assertLess(saved_rows[0]["relevance_scores"][2], 0.50)

        # CLI guard: --scores_cache + --save_scores without --bridge_rescore is still rejected
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = run_exit.main(
                [
                    "--input",
                    str(self.imported),
                    "--output_dir",
                    str(self.root / "bad_save"),
                    "--reader_model",
                    "fixture",
                    "--top_k",
                    "2",
                    "--variant",
                    "exit_title_dedup",
                    "--scores_cache",
                    str(stage1_cache),
                    "--save_scores",
                    str(self.root / "unused.jsonl"),
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("--bridge_rescore", stderr.getvalue())

    def test_imports_without_optional_dependencies(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from methods.exit import BridgeCandidate, apply_bridge_rescoring, extract_bridge_entity, select_bridge_candidates; "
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


if __name__ == "__main__":
    unittest.main()

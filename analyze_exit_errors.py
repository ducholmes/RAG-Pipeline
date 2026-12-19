"""Run offline root-cause error analysis comparing baseline RAG vs. EXIT predictions."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from methods.exit.error_analysis import analyze_exit_errors, format_markdown_report, load_records


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("expected a finite number between 0 and 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze root causes of EXIT regressions vs. uncompressed baseline predictions"
    )
    parser.add_argument(
        "--baseline",
        required=True,
        nargs="+",
        help="One or more baseline prediction JSONL/JSON files (RAG-Pipeline predictions.jsonl or Kaggle predictions_original.jsonl)",
    )
    parser.add_argument(
        "--exit",
        required=True,
        nargs="+",
        help="One or more EXIT prediction JSONL/JSON files (RAG-Pipeline predictions.jsonl or Kaggle predictions_repo.jsonl)",
    )
    parser.add_argument(
        "--scores",
        nargs="+",
        help="Optional EXIT score cache JSONL files (--save_scores or Kaggle compressed_*.jsonl)",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        help="Optional QA dataset / HotpotQA files providing ctxs and/or supporting_facts",
    )
    parser.add_argument(
        "--output_dir",
        help="Optional directory to write summary.json, report.md, regressions_sample.jsonl, gains_sample.jsonl",
    )
    parser.add_argument(
        "--threshold",
        type=_probability,
        default=0.5,
        help="Relevance threshold used when sentence_selections is absent or --ignore_recorded_selections is set",
    )
    parser.add_argument(
        "--ignore_recorded_selections",
        action="store_true",
        help="Recompute sentence selections from relevance_scores >= --threshold",
    )
    parser.add_argument("--top_k", type=_positive_int, default=20)
    parser.add_argument("--sample_limit", type=_nonnegative_int, default=50)
    return parser


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        baseline_records = load_records(args.baseline)
        exit_records = load_records(args.exit)
        score_records = load_records(args.scores) if args.scores else None
        dataset_records = load_records(args.dataset) if args.dataset else None

        analysis = analyze_exit_errors(
            baseline_records,
            exit_records,
            score_records=score_records,
            dataset_records=dataset_records,
            threshold=args.threshold,
            use_recorded_selections=not args.ignore_recorded_selections,
            top_k=args.top_k,
            sample_limit=args.sample_limit,
        )
        report = format_markdown_report(analysis)

        if args.output_dir:
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "summary.json").write_text(
                json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            (out_dir / "report.md").write_text(report, encoding="utf-8")
            _write_jsonl(out_dir / "regressions_sample.jsonl", analysis["regressions_sample"])
            _write_jsonl(out_dir / "gains_sample.jsonl", analysis["gains_sample"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

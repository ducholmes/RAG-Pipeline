"""Score JSONL predictions and aggregate first-run quality/tokens and all timings."""

from datetime import datetime, timezone
import gzip
import json
import math
from numbers import Real
import os
from pathlib import Path
import statistics

from .._artifacts import file_info, input_metadata, new_directory, runtime_versions, staged_files, write_json
from .metrics import METRIC_PROFILE, score_answer

TOKEN_FIELDS = ("original_tokens", "context_tokens", "prompt_tokens", "output_tokens")
TIME_FIELDS = ("retrieval_time", "compression_time", "reading_time", "total_time", "retrieval_inclusive_time")


def _measurement(value, name, *, tokens=False):
    if value is None:
        return None
    if isinstance(value, bool) or (tokens and not isinstance(value, int)) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative {'integer' if tokens else 'number'} or null")
    return value


class ResultSummary:
    """Accumulate per-question quality/tokens and per-run stage latency."""

    def __init__(self):
        self.examples = 0
        self.em, self.f1 = [], []
        self.tokens = {name: [] for name in TOKEN_FIELDS}
        self.times = {name: [] for name in TIME_FIELDS}
        self.pairs = []

    def add(self, record):
        if not isinstance(record, dict):
            raise ValueError("prediction record must be an object")
        runs = record.get("runs", [record])
        if not isinstance(runs, list) or not runs or any(not isinstance(run, dict) for run in runs):
            raise ValueError("runs must be a nonempty list of objects")
        first = runs[0]
        em, f1 = score_answer(first.get("prediction"), record.get("answers", record.get("answer")))
        token_values = {name: _measurement(first.get(name), name, tokens=True) for name in TOKEN_FIELDS}
        time_values = [{name: _measurement(run.get(name), name) for name in TIME_FIELDS} for run in runs]
        self.examples += 1
        if em is not None:
            self.em.append(em)
            self.f1.append(f1)
        for name, value in token_values.items():
            if value is not None:
                self.tokens[name].append(value)
        if token_values["original_tokens"] is not None and token_values["context_tokens"] is not None:
            self.pairs.append((token_values["original_tokens"], token_values["context_tokens"]))
        for values in time_values:
            for name, value in values.items():
                if value is not None:
                    self.times[name].append(float(value))
        return {**record, "prediction": first["prediction"], **token_values, "exact_match": em, "f1": f1}

    def finish(self):
        tokens = {
            name: {"count": len(values), "sum": sum(values) if values else None, "mean": statistics.fmean(values) if values else None}
            for name, values in self.tokens.items()
        }
        original = sum(pair[0] for pair in self.pairs)
        retained = sum(pair[1] for pair in self.pairs) / original if original else None
        tokens.update({"paired_examples": len(self.pairs), "retained_fraction": retained, "reduction_fraction": 1 - retained if retained is not None else None})
        return {
            "metric_profile": METRIC_PROFILE, "examples": self.examples,
            "scored_examples": len(self.em), "unscored_examples": self.examples - len(self.em),
            "metrics_percent": {
                "exact_match": 100 * statistics.fmean(self.em) if self.em else None,
                "f1": 100 * statistics.fmean(self.f1) if self.f1 else None,
            },
            "tokens": tokens,
            "latency_seconds": {
                name: {"count": len(values), "mean": statistics.fmean(values) if values else None,
                       "std": statistics.pstdev(values) if len(values) > 1 else (0.0 if values else None)}
                for name, values in self.times.items()
            },
        }


def evaluate_predictions(input_path, output_dir):
    """Write a new evaluation directory; return the summary dictionary."""
    source = Path(input_path)
    directory = new_directory(output_dir)
    before = source.stat()
    info, provenance = file_info(source), input_metadata(source)
    predictions, summary_path, manifest_path = [directory / name for name in ("predictions.jsonl", "summary.json", "manifest.json")]
    summary = ResultSummary()
    with staged_files([predictions, summary_path, manifest_path]) as stages:
        opener = gzip.open if source.name.endswith(".gz") else open
        with opener(source, "rt", encoding="utf-8-sig") as records, stages[predictions].open("w", encoding="utf-8", newline="\n") as output:
            for line_number, line in enumerate(records, 1):
                if not line.strip():
                    continue
                try:
                    scored = summary.add(json.loads(line))
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{source}:line {line_number}: {error}") from error
                output.write(json.dumps(scored, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("prediction input changed during evaluation")
        result = summary.finish()
        result["source"] = provenance
        write_json(stages[summary_path], result)
        write_json(stages[manifest_path], {
            "kind": "qa_evaluation", "format_version": 1, "complete": True,
            "metric_profile": METRIC_PROFILE,
            "input": {"path": str(source.resolve()), **info}, "source": provenance,
            "files": {path.name: file_info(stages[path]) for path in (predictions, summary_path)},
            "runtime": runtime_versions(), "created_at_utc": datetime.now(timezone.utc).isoformat(),
        })
    return result

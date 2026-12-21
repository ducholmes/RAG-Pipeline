"""Run RAG benchmarks and publish metrics and experiment artifacts."""

from contextlib import closing
from datetime import datetime, timezone
from itertools import chain
import json
import os
from pathlib import Path
import sys

from ._artifacts import file_info, input_metadata, new_directory, runtime_versions, staged_files, write_json
from .data import iter_qa
from .evaluation import METRIC_PROFILE, ResultSummary


def _positive(value, name, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f"{name} must be a {'nonnegative' if zero else 'positive'} integer")


def _labels(provenance):
    while isinstance(provenance, dict):
        if isinstance(provenance.get("dataset"), str):
            return provenance["dataset"], provenance.get("split")
        provenance = provenance.get("source")
    return None, None


def _run_record(pipeline, record, *, mode, top_k):
    try:
        if mode == "cached" and "ctxs" not in record:
            raise ValueError("cached mode requires ctxs")
        return pipeline.run(
            record["question"],
            documents=record.get("ctxs") if mode == "cached" else None,
            top_k=top_k,
        )
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"question {record['id']!r}: {error}") from error


def _score_record(accumulator, pipeline, record, *, mode, top_k, latency_repeats):
    runs = []
    for _ in range(latency_repeats):
        result = _run_record(pipeline, record, mode=mode, top_k=top_k)
        runs.append(result)
    first_run = runs[0]
    return accumulator.add({**record, **first_run, "runs": runs})


def _experiment_hardware():
    torch = sys.modules.get("torch")
    if torch is None:
        return {"cuda_runtime": None, "gpus": []}
    cuda_runtime = torch.version.cuda
    gpus = []
    if torch.cuda.is_available():
        gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {"cuda_runtime": cuda_runtime, "gpus": gpus}


def run_experiment(pipeline, input_path, output_dir, *, mode="cached", top_k=20,
                   warmup_runs=0, latency_repeats=1, limit=None, resume=False):
    """Run first-example warm-up, then R complete runs per selected question.

    Returns the summary. First-run prediction/tokens define QA statistics;
    all runs define latency statistics. No model loading or file I/O is timed.
    """
    if mode not in {"cached", "live"}:
        raise ValueError("mode must be cached or live")
    _positive(top_k, "top_k")
    _positive(warmup_runs, "warmup_runs", zero=True)
    _positive(latency_repeats, "latency_repeats")
    if limit is not None:
        _positive(limit, "limit")
    if mode == "live" and pipeline.retriever is None:
        raise ValueError("live mode requires a retriever")
    if resume:
        from .experiment_resume import run_resumable
        return run_resumable(pipeline, input_path, output_dir, mode=mode, top_k=top_k,
                             warmup_runs=warmup_runs, latency_repeats=latency_repeats, limit=limit)
    directory = new_directory(output_dir)
    source = Path(input_path)
    before = source.stat()
    info, provenance = file_info(source), input_metadata(source)
    dataset, split = _labels(provenance)
    config = {"mode": mode, "top_k": top_k, "warmup_runs": warmup_runs, "latency_repeats": latency_repeats, "limit": limit}
    predictions = directory / "predictions.jsonl"
    summary_path = directory / "summary.json"
    manifest_path = directory / "manifest.json"
    accumulator = ResultSummary()
    with closing(iter_qa(source, dataset=dataset or "custom", split=split or "dev", limit=limit)) as examples:
        first = next(examples, None)
        if first is None:
            raise ValueError("experiment input contains no questions")
        for _ in range(warmup_runs):
            _run_record(pipeline, first, mode=mode, top_k=top_k)
        with staged_files([predictions, summary_path, manifest_path]) as stages:
            with stages[predictions].open("w", encoding="utf-8", newline="\n") as stream:
                for record in chain([first], examples):
                    scored = _score_record(
                        accumulator, pipeline, record,
                        mode=mode, top_k=top_k, latency_repeats=latency_repeats,
                    )
                    stream.write(json.dumps(scored, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("QA input changed during experiment")
            result = accumulator.finish()
            result.update({"dataset": dataset, "split": split, "source": provenance,
                           "method": pipeline.metadata["method"], "config": config})
            write_json(stages[summary_path], result)
            hardware = _experiment_hardware()
            write_json(stages[manifest_path], {
                "kind": "rag_experiment", "format_version": 1, "complete": True,
                "metric_profile": METRIC_PROFILE, "dataset": dataset, "split": split,
                "input": {"path": str(source.resolve()), **info}, "source": provenance,
                "pipeline": pipeline.metadata, "config": config,
                "measurement": {
                    "total_time": "compression_time + reading_time; excludes retrieval",
                    "retrieval_inclusive_time": "sum of stage times in live mode; null for cached",
                    "excluded": ["model_index_corpus_load", "context_token_counting", "file_io", "baseline_context_formatting"],
                    "tokens": "reader tokenizer; context counts without special tokens",
                    "quality": "first run per question", "latency": "all measured runs; warm-up excluded",
                    "backend": type(pipeline.reader).__name__,
                },
                "files": {path.name: file_info(stages[path]) for path in (predictions, summary_path)},
                "runtime": runtime_versions(), "hardware": hardware,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            })
    return result

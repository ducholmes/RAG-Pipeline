"""Question-level experiment checkpoints, with durable JSONL byte offsets."""

from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path
import sys

from ._artifacts import file_info, input_metadata, runtime_versions
from .data import iter_qa
from .data.store import _atomic_json
from .evaluation import METRIC_PROFILE, ResultSummary


def run_resumable(pipeline, input_path, output_dir, *, mode, top_k, warmup_runs, latency_repeats, limit):
    from .pipeline import _labels

    source, directory = Path(input_path), Path(output_dir)
    before = source.stat()
    info, provenance = file_info(source), input_metadata(source)
    dataset, split = _labels(provenance)
    config = {"mode": mode, "top_k": top_k, "warmup_runs": warmup_runs,
              "latency_repeats": latency_repeats, "limit": limit}
    fingerprint = json.loads(json.dumps({"input": info, "source": provenance,
                                        "pipeline": pipeline.metadata, "config": config,
                                        "runtime": runtime_versions()}, allow_nan=False))
    predictions = directory / "predictions.jsonl"
    partial = directory / "predictions.jsonl.part"
    checkpoint = directory / "checkpoint.json"
    manifest = directory / "manifest.json"
    summary_path = directory / "summary.json"
    directory.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        metadata = input_metadata(predictions)
        if metadata.get("fingerprint") != fingerprint:
            raise ValueError("experiment resume configuration/input/runtime differs")
        if file_info(summary_path) != metadata["files"][summary_path.name]:
            raise ValueError("experiment summary checksum mismatch")
        return json.loads(summary_path.read_text(encoding="utf-8"))
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["fingerprint"] != fingerprint:
            raise ValueError("experiment resume configuration/input/runtime differs")
        if predictions.exists() and not partial.exists():
            predictions.replace(partial)  # Interrupted final promotion.
    else:
        if any(directory.iterdir()):
            raise FileExistsError("resumable experiment requires a new directory or its checkpoint")
        state = {"fingerprint": fingerprint, "questions": 0, "output_bytes": 0,
                 "prefix_sha256": sha256().hexdigest(), "complete": False, "sessions": []}
        partial.touch(exist_ok=False)
        _atomic_json(checkpoint, state)
    accumulator, digest = ResultSummary(), sha256()
    if not partial.exists() or partial.stat().st_size < state["output_bytes"]:
        raise ValueError("prediction checkpoint is missing committed bytes")
    with partial.open("r+b") as stream:
        stream.truncate(state["output_bytes"])  # Discard a partial/uncommitted question.
        count = 0
        for line in stream:
            digest.update(line)
            accumulator.add(json.loads(line))
            count += 1
        if count != state["questions"] or digest.hexdigest() != state["prefix_sha256"]:
            raise ValueError("prediction checkpoint prefix checksum/count mismatch")
        state["sessions"].append({"started_at_utc": datetime.now(timezone.utc).isoformat(),
                                  "start_question": state["questions"]})
        _atomic_json(checkpoint, state)

        def run(record):
            try:
                if mode == "cached" and "ctxs" not in record:
                    raise ValueError("cached mode requires ctxs")
                return pipeline.run(record["question"], documents=record.get("ctxs") if mode == "cached" else None, top_k=top_k)
            except (ValueError, RuntimeError) as error:
                raise ValueError(f"question {record['id']!r}: {error}") from error

        with closing(iter_qa(source, dataset=dataset or "custom", split=split or "dev", limit=limit)) as records:
            for _ in range(state["questions"]):
                if next(records, None) is None:
                    raise ValueError("QA source ends before checkpoint")
            first = next(records, None)
            if first is None and not state["questions"]:
                raise ValueError("experiment input contains no questions")
            if first is not None:
                # Warm the loaded model each session, outside measured repeats.
                for _ in range(warmup_runs):
                    run(first)
                for record in chain([first], records):
                    runs = [run(record) for _ in range(latency_repeats)]
                    scored = accumulator.add({**record, **runs[0], "runs": runs})
                    data = (json.dumps(scored, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    digest.update(data)
                    state.update({"questions": state["questions"] + 1, "output_bytes": stream.tell(),
                                  "prefix_sha256": digest.hexdigest()})
                    _atomic_json(checkpoint, state)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("QA input changed during experiment")
    result = accumulator.finish()
    result.update({"dataset": dataset, "split": split, "source": provenance,
                   "method": pipeline.metadata["method"], "config": config})
    _atomic_json(summary_path, result)
    torch = sys.modules.get("torch")
    hardware = {"cuda_runtime": None, "gpus": []}
    if torch is not None:
        hardware = {"cuda_runtime": torch.version.cuda,
                    "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []}
    files = {predictions.name: file_info(partial), summary_path.name: file_info(summary_path)}
    partial.replace(predictions)
    _atomic_json(manifest, {
        "kind": "rag_experiment", "format_version": 1, "complete": True,
        "metric_profile": METRIC_PROFILE, "dataset": dataset, "split": split,
        "input": {"path": str(source.resolve()), **info}, "source": provenance,
        "pipeline": pipeline.metadata, "config": config, "fingerprint": fingerprint,
        "measurement": {"total_time": "compression_time + reading_time; excludes retrieval",
                        "retrieval_inclusive_time": "sum of stage times in live mode; null for cached",
                        "excluded": ["model_index_corpus_load", "context_token_counting", "file_io", "baseline_context_formatting"],
                        "tokens": "reader tokenizer; context counts without special tokens",
                        "quality": "first run per question", "latency": "all measured runs; per-session warm-up excluded",
                        "backend": type(pipeline.reader).__name__},
        "files": files, "runtime": runtime_versions(), "hardware": hardware,
        "sessions": state["sessions"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    state["complete"] = True
    _atomic_json(checkpoint, state)
    return result

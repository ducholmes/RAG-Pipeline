"""Question-level experiment checkpoints, with durable JSONL byte offsets."""

from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from itertools import chain
import json
import logging
import os
from pathlib import Path

from ._artifacts import file_info, input_metadata, runtime_versions, write_json_atomic
from .data import iter_qa
from .evaluation import METRIC_PROFILE, ResultSummary
from .experiment import _experiment_hardware, _labels, _run_record, _score_record

logger = logging.getLogger(__name__)


def run_resumable(pipeline, input_path, output_dir, *, mode, top_k, warmup_runs, latency_repeats, limit):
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
        logger.info("RAG run already complete: %s", directory)
        return json.loads(summary_path.read_text(encoding="utf-8"))
    state = _load_checkpoint(checkpoint, predictions, partial, fingerprint)
    if not partial.exists() or partial.stat().st_size < state["output_bytes"]:
        raise ValueError("prediction checkpoint is missing committed bytes")
    logger.info("RAG run starting with %d completed questions", state["questions"])
    with partial.open("r+b") as stream:
        accumulator, digest = _restore_predictions(stream, state)
        state["sessions"].append({"started_at_utc": datetime.now(timezone.utc).isoformat(),
                                  "start_question": state["questions"]})
        write_json_atomic(checkpoint, state)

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
                    _run_record(pipeline, first, mode=mode, top_k=top_k)
                for record in chain([first], records):
                    scored = _score_record(
                        accumulator, pipeline, record,
                        mode=mode, top_k=top_k, latency_repeats=latency_repeats,
                    )
                    data = (json.dumps(scored, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    digest.update(data)
                    state.update({"questions": state["questions"] + 1, "output_bytes": stream.tell(),
                                  "prefix_sha256": digest.hexdigest()})
                    write_json_atomic(checkpoint, state)
                    logger.info("Completed question %d", state["questions"])
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("QA input changed during experiment")
    result = accumulator.finish()
    result.update({"dataset": dataset, "split": split, "source": provenance,
                   "method": pipeline.metadata["method"], "config": config})
    _publish_results(
        directory, result, pipeline=pipeline, source=source,
        source_info=info, config=config, state=state,
    )
    state["complete"] = True
    write_json_atomic(checkpoint, state)
    return result


def _load_checkpoint(checkpoint, predictions, partial, fingerprint):
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["fingerprint"] != fingerprint:
            raise ValueError("experiment resume configuration/input/runtime differs")
        if predictions.exists() and not partial.exists():
            predictions.replace(partial)  # Interrupted final promotion.
        return state

    if any(checkpoint.parent.iterdir()):
        raise FileExistsError("resumable experiment requires a new directory or its checkpoint")
    state = {
        "fingerprint": fingerprint,
        "questions": 0,
        "output_bytes": 0,
        "prefix_sha256": sha256().hexdigest(),
        "complete": False,
        "sessions": [],
    }
    partial.touch(exist_ok=False)
    write_json_atomic(checkpoint, state)
    return state


def _restore_predictions(stream, state):
    """Replay only the records that were committed to the checkpoint."""
    accumulator = ResultSummary()
    digest = sha256()
    stream.truncate(state["output_bytes"])
    count = 0
    for line in stream:
        digest.update(line)
        accumulator.add(json.loads(line))
        count += 1
    if count != state["questions"] or digest.hexdigest() != state["prefix_sha256"]:
        raise ValueError("prediction checkpoint prefix checksum/count mismatch")
    return accumulator, digest


def _publish_results(directory, result, *, pipeline, source, source_info, config, state):
    predictions = directory / "predictions.jsonl"
    partial = directory / "predictions.jsonl.part"
    summary_path = directory / "summary.json"
    write_json_atomic(summary_path, result)
    hardware = _experiment_hardware()
    files = {predictions.name: file_info(partial), summary_path.name: file_info(summary_path)}
    partial.replace(predictions)
    write_json_atomic(directory / "manifest.json", {
        "kind": "rag_experiment", "format_version": 1, "complete": True,
        "metric_profile": METRIC_PROFILE, "dataset": result["dataset"], "split": result["split"],
        "input": {"path": str(source.resolve()), **source_info}, "source": result["source"],
        "pipeline": pipeline.metadata, "config": config, "fingerprint": state["fingerprint"],
        "measurement": {
            "total_time": "compression_time + reading_time; excludes retrieval",
            "retrieval_inclusive_time": "sum of stage times in live mode; null for cached",
            "excluded": ["model_index_corpus_load", "context_token_counting", "file_io", "baseline_context_formatting"],
            "tokens": "reader tokenizer; context counts without special tokens",
            "quality": "first run per question",
            "latency": "all measured runs; per-session warm-up excluded",
            "backend": type(pipeline.reader).__name__,
        },
        "files": files, "runtime": runtime_versions(), "hardware": hardware,
        "sessions": state["sessions"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
    })

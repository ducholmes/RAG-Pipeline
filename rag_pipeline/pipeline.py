"""Importable RAG orchestration and experiment runner for paper repositories."""

from collections.abc import Mapping, Sequence
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import chain
import json
import math
import os
from pathlib import Path
import sys
import time

from ._artifacts import file_info, input_metadata, new_directory, runtime_versions, staged_files, write_json
from .data import iter_qa
from .evaluation import METRIC_PROFILE, ResultSummary
from .evaluation.results import _measurement
from .reader import format_context
from .types import Document


def _positive(value, name, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f"{name} must be a {'nonnegative' if zero else 'positive'} integer")


def _synchronize_cuda():
    # Real Transformers components already import torch. Keep pure/fake pipeline
    # use independent of the optional model stack.
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)


def _documents(documents, top_k):
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence) or len(documents) < top_k:
        raise ValueError(f"requires at least {top_k} retrieved documents")
    selected = []
    for rank, document in enumerate(documents[:top_k], 1):
        if isinstance(document, Document):
            selected.append(document)
        elif isinstance(document, Mapping):
            identifier = document.get("id", f"ctx:{rank}")
            if isinstance(identifier, bool) or not isinstance(identifier, (str, int)) or not str(identifier).strip():
                raise ValueError("document ID must be a non-empty string or integer")
            title = document.get("title")
            selected.append(Document(str(identifier), "" if title is None else title, document.get("text"), document.get("score")))
        else:
            raise ValueError("documents must contain Document objects or mappings")
    format_context(selected)  # Validate title/text without changing content.
    for document in selected:
        if not isinstance(document.id, str) or not document.id.strip():
            raise ValueError("Document.id must be a non-empty string")
        if document.score is not None and (isinstance(document.score, bool) or not isinstance(document.score, (int, float)) or not math.isfinite(document.score)):
            raise ValueError("document score must be a finite number or null")
    return selected


class RAGPipeline:
    """Compose injected components; compressor(question, list[Document]) -> str."""

    def __init__(self, reader, retriever=None, compressor=None, *, method_name=None, method_config=None):
        if compressor is not None and not callable(compressor):
            raise ValueError("compressor must be callable or None")
        self.reader, self.retriever, self.compressor = reader, retriever, compressor
        self.method_name = method_name or ("none" if compressor is None else "custom")
        if not isinstance(self.method_name, str) or not self.method_name.strip():
            raise ValueError("method_name must be a non-empty string")
        if method_config is not None and not isinstance(method_config, dict):
            raise ValueError("method_config must be a JSON object")
        self.method_config = json.loads(json.dumps(method_config or {}, allow_nan=False))

    @property
    def metadata(self):
        return {"reader": self.reader.metadata,
                "retriever": self.retriever.metadata if self.retriever is not None else None,
                "method": {"name": self.method_name, "config": deepcopy(self.method_config)}}

    def run(self, question, documents=None, top_k=20):
        _positive(top_k, "top_k")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        retrieval_time = None
        if documents is None:
            if self.retriever is None:
                raise ValueError("live retrieval requires a retriever")
            _synchronize_cuda()
            started = time.perf_counter()
            results = self.retriever.retrieve([question], top_k=top_k)
            _synchronize_cuda()
            retrieval_time = time.perf_counter() - started
            if len(results) != 1:
                raise ValueError("retriever must return one document list per question")
            documents = results[0]
        selected = _documents(documents, top_k)
        original = format_context(selected)
        context, compression_time = original, 0.0
        if self.compressor is not None:
            _synchronize_cuda()
            started = time.perf_counter()
            context = self.compressor(question, list(selected))
            _synchronize_cuda()
            compression_time = time.perf_counter() - started
            if not isinstance(context, str):
                raise ValueError("compressor must return a context string (empty is allowed)")
        result = self.reader.generate_answer(question, context)
        if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
            raise ValueError("reader must return an answer string and token/latency measurements")
        required = ("context_tokens", "prompt_tokens", "output_tokens", "reading_time")
        if any(name not in result or result[name] is None for name in required):
            raise ValueError("reader result is missing token/latency measurements")
        for name in required:
            _measurement(result[name], name, tokens=name != "reading_time")
        original_tokens = len(self.reader.tokenizer.encode(original, add_special_tokens=False))
        total = compression_time + result["reading_time"]
        return {
            "question": question, "ctxs": [asdict(document) for document in selected],
            "original_context": original, "context": context, "prediction": result["answer"],
            "original_tokens": original_tokens,
            **{name: result[name] for name in required},
            "retrieval_time": retrieval_time, "compression_time": compression_time,
            "total_time": total,
            "retrieval_inclusive_time": retrieval_time + total if retrieval_time is not None else None,
        }


def _labels(provenance):
    while isinstance(provenance, dict):
        if isinstance(provenance.get("dataset"), str):
            return provenance["dataset"], provenance.get("split")
        provenance = provenance.get("source")
    return None, None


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
    predictions, summary_path, manifest_path = [directory / name for name in ("predictions.jsonl", "summary.json", "manifest.json")]
    accumulator = ResultSummary()
    def run(record):
        try:
            if mode == "cached" and "ctxs" not in record:
                raise ValueError("cached mode requires ctxs")
            return pipeline.run(record["question"], documents=record.get("ctxs") if mode == "cached" else None, top_k=top_k)
        except (ValueError, RuntimeError) as error:
            raise ValueError(f"question {record['id']!r}: {error}") from error
    with closing(iter_qa(source, dataset=dataset or "custom", split=split or "dev", limit=limit)) as examples:
        first = next(examples, None)
        if first is None:
            raise ValueError("experiment input contains no questions")
        for _ in range(warmup_runs):
            run(first)
        with staged_files([predictions, summary_path, manifest_path]) as stages:
            with stages[predictions].open("w", encoding="utf-8", newline="\n") as stream:
                for record in chain([first], examples):
                    runs = [run(record) for _ in range(latency_repeats)]
                    scored = accumulator.add({**record, **runs[0], "runs": runs})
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
            torch = sys.modules.get("torch")
            hardware = {"cuda_runtime": None, "gpus": []}
            if torch is not None:
                hardware = {"cuda_runtime": torch.version.cuda,
                            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []}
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

"""HF benchmark adapters and model-independent normalized QA JSONL I/O."""

from contextlib import closing
from datetime import datetime, timezone
import gzip
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from .._artifacts import file_info, runtime_versions, staged_files, write_json


BENCHMARKS = {
    "nq": {"dataset_id": "google-research-datasets/nq_open", "config": "nq_open"},
    "triviaqa": {"dataset_id": "mandarjoshi/trivia_qa", "config": "unfiltered.nocontext"},
    "hotpotqa": {"dataset_id": "hotpotqa/hotpot_qa", "config": "fullwiki"},
    "2wiki": {"dataset_id": "xanhho/2WikiMultihopQA", "config": None},
}


def _limit(value):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("limit must be a positive integer or None")


def _split(split):
    if split == "validation":
        split = "dev"
    if split not in {"train", "dev", "test"}:
        raise ValueError("split must be train, dev/validation or test")
    return split


def _id(value, fallback):
    if value is None:
        return fallback
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError("id must be a non-empty string or integer")
    return str(value)


def _normalize(record, dataset, split, row_index):
    if not isinstance(record, dict):
        raise ValueError("QA record must be an object")
    question = record.get("question", record.get("query"))
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    identifier = _id(record.get("id", record.get("_id", record.get("question_id"))), f"{dataset}:{split}:{row_index}")
    answers = record.get("answers", record.get("answer"))
    if answers is None:
        answers = []
    if isinstance(answers, str):
        answers = [answers]
    if not isinstance(answers, list) or any(not isinstance(answer, str) for answer in answers):
        raise ValueError("answers must be a string, list of strings or null")
    normalized = {**record, "id": identifier, "question": question, "answers": answers}
    if "ctxs" in record:
        if not isinstance(record["ctxs"], list):
            raise ValueError("ctxs must be a list")
        contexts = []
        for rank, context in enumerate(record["ctxs"], 1):
            if not isinstance(context, dict):
                raise ValueError(f"ctxs[{rank - 1}] must be an object")
            text, title = context.get("text"), context.get("title")
            if title is None:
                title = ""
            if not isinstance(text, str) or not text.strip() or not isinstance(title, str):
                raise ValueError(f"ctxs[{rank - 1}] needs non-empty text and a string/null title")
            score = context.get("score")
            if score is not None:
                if isinstance(score, bool) or not isinstance(score, (int, float, str)):
                    raise ValueError("context score must be a finite number or null")
                score = float(score)
                if not math.isfinite(score):
                    raise ValueError("context score must be finite")
            contexts.append({**context, "id": _id(context.get("id"), f"{identifier}:ctx:{rank}"), "title": title, "text": text, "score": score})
        normalized["ctxs"] = contexts
    return normalized


def _raw_records(path):
    path = Path(path)
    name = path.name.lower()
    opener = gzip.open if name.endswith(".gz") else open
    if name.endswith(".gz"):
        name = name[:-3]
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        if name.endswith(".jsonl"):
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield line_number, json.loads(line)
                    except ValueError as error:
                        raise ValueError(f"{path}:line {line_number}: invalid JSON") from error
        elif name.endswith(".json"):
            records = json.load(stream)
            if isinstance(records, dict):
                records = records.get("data")
            if not isinstance(records, list):
                raise ValueError(f"{path}: expected a JSON list or object with data list")
            yield from enumerate(records, 1)
        else:
            raise ValueError(f"{path}: expected .json/.jsonl, optionally gzip compressed")


def iter_qa(path, *, dataset="custom", split="dev", limit=None):
    """Yield normalized dictionaries; validate duplicate IDs in selected rows."""
    _limit(limit)
    split = _split(split)
    # IDs, like query vectors in full retrieval, must not accumulate in RAM.
    with tempfile.TemporaryDirectory(prefix="rag-qa-ids-") as temporary, closing(
        sqlite3.connect(Path(temporary) / "ids.sqlite")
    ) as seen, closing(_raw_records(path)) as records:
        seen.execute("PRAGMA cache_size=-4096")
        seen.execute("CREATE TABLE ids(id TEXT PRIMARY KEY)")
        selected = records if limit is None else islice(records, limit)
        for row_index, (line_number, record) in enumerate(selected):
            try:
                normalized = _normalize(record, dataset, split, row_index)
                try:
                    seen.execute("INSERT INTO ids VALUES (?)", (normalized["id"],))
                except sqlite3.IntegrityError:
                    raise ValueError(f"duplicate question id {normalized['id']!r}")
                if row_index % 1000 == 0:
                    seen.commit()
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}:record/line {line_number}: {error}") from error
            yield normalized


def validate_qa(path, *, require_ctxs=False, top_k=None):
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    total = labeled = with_contexts = 0
    for record in iter_qa(path):
        total += 1
        labeled += bool(record["answers"])
        contexts = record.get("ctxs")
        with_contexts += contexts is not None
        if (require_ctxs or top_k is not None) and contexts is None:
            raise ValueError(f"{record['id']}: missing ctxs")
        if top_k is not None and len(contexts) < top_k:
            raise ValueError(f"{record['id']}: requires at least {top_k} contexts")
    return {"examples": total, "labeled_examples": labeled, "unlabeled_examples": total - labeled, "with_contexts": with_contexts}


def _write_qa(records, output, metadata):
    output = Path(output)
    manifest = output.with_name(output.name + ".manifest.json")
    seen, total = set(), 0
    with staged_files([output, manifest]) as stages:
        with stages[output].open("w", encoding="utf-8", newline="\n") as stream:
            for record in records:
                if record["id"] in seen:
                    raise ValueError(f"duplicate question id {record['id']!r}")
                seen.add(record["id"])
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                total += 1
            stream.flush()
            os.fsync(stream.fileno())
        write_json(stages[manifest], {
            "kind": "qa_dataset", "format_version": 1, "complete": True,
            **metadata, "examples": total, "adapter_version": 1,
            "output": {"path": str(output.resolve()), **file_info(stages[output])},
            "runtime": runtime_versions(), "created_at_utc": datetime.now(timezone.utc).isoformat(),
        })
    return output


def import_qa(input_path, output_path, *, dataset, split, limit=None):
    """Normalize a local QA/retrieved artifact while retaining extra fields."""
    _limit(limit)
    split = _split(split)
    source = Path(input_path)
    before = source.stat()
    metadata = {"dataset": dataset, "split": split, "source_split": split, "limit": limit,
                "source": {"path": str(source.resolve()), **file_info(source)}}
    def records():
        with closing(iter_qa(source, dataset=dataset, split=split, limit=limit)) as selected:
            yield from selected
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("QA input changed during import")
    return _write_qa(records(), output_path, metadata)


def prepare_qa(dataset, output_path, *, split="dev", revision="main", cache_dir=None, limit=None):
    """Load a pinned HF benchmark and export labeled question/answer JSONL."""
    _limit(limit)
    split = _split(split)
    if dataset not in BENCHMARKS:
        raise ValueError(f"dataset must be one of {', '.join(BENCHMARKS)}")
    output = Path(output_path)
    for path in (output, output.with_name(output.name + ".manifest.json")):
        if path.exists() or path.with_name(path.name + ".part").exists():
            raise FileExistsError(f"{path}: output and .part paths must be new")
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi, hf_hub_download
    except ModuleNotFoundError as error:
        raise ImportError('HF QA loading requires: pip install -e ".[qa]"') from error
    settings = BENCHMARKS[dataset]
    repo = settings["dataset_id"]
    commit = HfApi().dataset_info(repo, revision=revision).sha
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40,64}", commit):
        raise ValueError("HF did not resolve a valid dataset commit SHA")
    cache_dir = str(cache_dir) if cache_dir is not None else None
    source_split = "validation" if split == "dev" and dataset != "2wiki" else split
    metadata = {
        "dataset": dataset, "dataset_id": repo, "config": settings["config"],
        "requested_revision": revision, "resolved_revision": commit,
        "split": split, "source_split": source_split, "limit": limit,
    }
    if dataset == "2wiki":
        filename = f"{source_split}.parquet"
        path = Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename, revision=commit, cache_dir=cache_dir))
        loaded = load_dataset("parquet", data_files={source_split: str(path)}, split=source_split, cache_dir=cache_dir)
        metadata.update({"loader": "parquet_file", "source_file": filename, "source": file_info(path)})
    else:
        loaded = load_dataset(repo, name=settings["config"], split=source_split, revision=commit, cache_dir=cache_dir)
        metadata["loader"] = "hf_dataset"
    metadata.update({"source_examples": len(loaded), "hf_fingerprint": getattr(loaded, "_fingerprint", None)})
    if not len(loaded):
        raise ValueError("HF benchmark split contains no examples")
    def records():
        count = len(loaded) if limit is None else min(limit, len(loaded))
        for row_index in range(count):
            row = loaded[row_index]
            if dataset == "triviaqa":
                answer = row.get("answer")
                if not isinstance(answer, dict) or not isinstance(answer.get("value"), str) or not isinstance(answer.get("aliases"), list):
                    raise ValueError(f"HF row {row_index}: expected TriviaQA answer.value and aliases")
                values = [answer["value"], *answer["aliases"]]
                if any(not isinstance(value, str) for value in values):
                    raise ValueError(f"HF row {row_index}: answer aliases must be strings")
                answers = list(dict.fromkeys(value for value in values if value.strip()))
            else:
                answers = row.get("answer")
                if isinstance(answers, str):
                    answers = [answers]
            minimal = {"question": row.get("question"), "answers": answers,
                       "id": row.get("id", row.get("_id", row.get("question_id")))}
            normalized = _normalize(minimal, dataset, split, row_index)
            if not normalized["answers"] or any(not answer.strip() for answer in normalized["answers"]):
                raise ValueError(f"HF row {row_index}: split has missing/empty answer labels")
            yield normalized
    return _write_qa(records(), output, metadata)

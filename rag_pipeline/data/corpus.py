"""Streaming passage readers, full validation, and deterministic subsets."""

import csv
from datetime import datetime, timezone
import gzip
from itertools import islice
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Iterator
import zlib

from .. import Document
from .._artifacts import file_sha256, write_json


class CorpusError(ValueError):
    """A corpus record or compressed stream is invalid."""


def _corpus_format(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    if name.endswith(".tsv"):
        return "tsv"
    if name.endswith(".jsonl"):
        return "jsonl"
    raise CorpusError(f"{path}: expected .tsv, .tsv.gz, .jsonl, or .jsonl.gz")


def _check_limit(limit: int | None) -> None:
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
    ):
        raise ValueError("limit must be a positive integer or None")


def _document(record: dict, location: str) -> Document:
    identifier = record.get("id")
    if isinstance(identifier, bool) or not isinstance(identifier, (str, int)):
        raise CorpusError(f"{location}: id must be a non-empty string or integer")
    identifier = str(identifier)
    if not identifier.strip():
        raise CorpusError(f"{location}: id must not be empty")
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        raise CorpusError(f"{location}: text must be a non-empty string")
    title = record.get("title")
    if title is None:
        title = ""
    if not isinstance(title, str):
        raise CorpusError(f"{location}: title must be a string or null")
    return Document(id=identifier, title=title, text=text)


def _tsv_records(stream, path: Path) -> Iterator[Document]:
    reader = csv.reader(stream, delimiter="\t", strict=True)
    try:
        header = next(reader, None)
        if header is None:
            return
        if len(set(header)) != len(header):
            raise CorpusError(f"{path}:line 1: duplicate TSV column names")
        if not {"id", "text", "title"}.issubset(header):
            raise CorpusError(f"{path}:line 1: TSV header requires id, text, title")
        for row in reader:
            if not row:
                continue
            location = f"{path}:line {reader.line_num}"
            if len(row) != len(header):
                raise CorpusError(f"{location}: TSV field count does not match header")
            yield _document(dict(zip(header, row)), location)
    except csv.Error as error:
        raise CorpusError(f"{path}:line {reader.line_num}: {error}") from error


def _jsonl_records(stream, path: Path) -> Iterator[Document]:
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        location = f"{path}:line {line_number}"
        try:
            record = json.loads(line)
        except ValueError as error:
            raise CorpusError(f"{location}: invalid JSON: {error}") from error
        if not isinstance(record, dict):
            raise CorpusError(f"{location}: JSON record must be an object")
        yield _document(record, location)


def _iter_corpus(
    path: Path, limit: int | None = None, *, format_name: str | None = None
) -> Iterator[Document]:
    # format_name lets the downloader inspect a staged .part file before promotion.
    name = Path(format_name) if format_name is not None else path
    corpus_format = _corpus_format(name)
    opener = gzip.open if name.name.lower().endswith(".gz") else open
    try:
        with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
            records = (
                _tsv_records(stream, path)
                if corpus_format == "tsv"
                else _jsonl_records(stream, path)
            )
            try:
                yield from records if limit is None else islice(records, limit)
            finally:
                records.close()
    except FileNotFoundError:
        raise
    except (OSError, EOFError, UnicodeError, zlib.error) as error:
        raise CorpusError(f"{path}: cannot read corpus: {error}") from error


def iter_corpus(path: str | Path, limit: int | None = None) -> Iterator[Document]:
    """Yield passages in source order, preserving text and converting IDs to str.

    No deduplication or chunking is performed. Use validate_corpus for a full
    integrity/uniqueness scan. A limited read does not validate the unread tail.
    Close the returned iterator if abandoning it before exhaustion.
    """

    _check_limit(limit)
    return _iter_corpus(Path(path), limit)


def load_passages(path: str | Path, limit: int | None = None) -> dict[str, Document]:
    """Load passages into RAM for ID lookup, rejecting duplicate IDs.

    Uses the same formats and first-N limit as iter_corpus. Unlike streaming
    readers, this holds all selected titles/text in memory.
    """
    passages = {}
    for document in iter_corpus(path, limit=limit):
        if document.id in passages:
            raise CorpusError(f"{path}: duplicate passage id {document.id!r}")
        passages[document.id] = document
    return passages


def validate_corpus(path: str | Path) -> dict:
    """Fully scan a corpus, including gzip integrity and unique passage IDs.

    ID uniqueness uses a temporary disk-backed SQLite table. Text and all IDs
    are never accumulated in a Python list or set.
    """

    path = Path(path)
    corpus_format = _corpus_format(path)
    count = 0
    with tempfile.TemporaryDirectory(prefix="rag-corpus-validation-") as directory:
        connection = sqlite3.connect(str(Path(directory) / "ids.sqlite"))
        try:
            connection.execute("CREATE TABLE ids (id TEXT PRIMARY KEY) WITHOUT ROWID")
            records = iter_corpus(path)
            try:
                for count, document in enumerate(records, 1):
                    try:
                        connection.execute("INSERT INTO ids VALUES (?)", (document.id,))
                    except sqlite3.IntegrityError as error:
                        raise CorpusError(
                            f"{path}: document {count}: duplicate id {document.id!r}"
                        ) from error
            finally:
                records.close()
        finally:
            connection.close()
    if count == 0:
        raise CorpusError(f"{path}: corpus contains no passages")
    return {
        "path": str(path.resolve()),
        "format": corpus_format,
        "documents": count,
        "valid": True,
    }


def sample_corpus(
    input_path: str | Path, output_path: str | Path, limit: int
) -> Path:
    """Write the first N passages as JSONL, with a source/output hash manifest.

    Existing outputs are never overwritten. If the source is shorter than N,
    all available passages are written. The source hash scans the full file,
    but only the selected records are parsed; this is not full validation.
    """

    _check_limit(limit)
    if limit is None:
        raise ValueError("limit must be a positive integer")
    source = Path(input_path)
    output = Path(output_path)
    if source.resolve() == output.resolve() or (
        output.exists() and source.exists() and os.path.samefile(source, output)
    ):
        raise ValueError("subset output must differ from the input corpus")
    if output.suffix.lower() != ".jsonl":
        raise ValueError("subset output must have a .jsonl extension")
    manifest = output.with_suffix(".manifest.json")
    if output.exists() or manifest.exists():
        raise FileExistsError(f"{output}: output or manifest already exists")
    _corpus_format(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_name(output.name + ".part")
    staged_manifest = manifest.with_name(manifest.name + ".part")
    try:
        count = 0
        records = iter_corpus(source, limit=limit)
        try:
            with staged.open("w", encoding="utf-8", newline="\n") as stream:
                for count, document in enumerate(records, 1):
                    json.dump(
                        {"id": document.id, "title": document.title, "text": document.text},
                        stream,
                        ensure_ascii=False,
                    )
                    stream.write("\n")
        finally:
            records.close()
        if count == 0:
            raise CorpusError(f"{source}: corpus contains no passages")
        write_json(
            staged_manifest,
            {
                "kind": "corpus_subset",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_path": str(source.resolve()),
                "source_sha256": file_sha256(source),
                "filename": output.name,
                "sha256": file_sha256(staged),
                "size_bytes": staged.stat().st_size,
                "selection": "first_n",
                "requested_limit": limit,
                "documents": count,
            },
            sync=False,
        )
        staged.replace(output)
        staged_manifest.replace(manifest)
    finally:
        staged.unlink(missing_ok=True)
        staged_manifest.unlink(missing_ok=True)
    return output

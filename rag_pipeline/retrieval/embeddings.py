"""Persist Contriever-style (IDs, NumPy array) files with resumable generation.

The manifest is the commit record: only files listed in it may be consumed.
Readers use NumPy without importing Torch, Transformers, or the model modules.
Pickle inputs must be artifacts produced locally or obtained from a trusted source.
"""

from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
import json
import logging
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
from typing import Iterator

import numpy as np

from ..data import iter_corpus, SQLitePassageStore
from .._resources import check_memory, check_disk
from .._artifacts import file_sha256
from . import DEFAULT_BATCH_SIZE


logger = logging.getLogger(__name__)
FORMAT_VERSION = 1


class EmbeddingError(ValueError):
    """An embedding artifact, configuration, or encoder batch is invalid."""


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise EmbeddingError(f"{name} must be a positive integer")


def _check_prefix(prefix):
    if not isinstance(prefix, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", prefix):
        raise EmbeddingError("prefix must start with a letter/digit and contain only letters, digits, _, - or .")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _runtime_versions():
    versions = {}
    for package in ("rag-pipeline", "numpy", "torch", "transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _git_sha():
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _write_manifest(path, manifest):
    """Replace the commit record only after all bytes have been flushed."""
    staged = path.with_name(path.name + ".part")
    try:
        with staged.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _read_manifest(directory):
    path = directory / "manifest.json"
    try:
        with path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (OSError, ValueError) as error:
        raise EmbeddingError(f"{path}: cannot read embedding manifest: {error}") from error
    try:
        if not isinstance(manifest, dict) or manifest["kind"] != "passage_embeddings":
            raise EmbeddingError("not a passage embedding manifest")
        if type(manifest["format_version"]) is not int or manifest["format_version"] != FORMAT_VERSION:
            raise EmbeddingError("unsupported embedding manifest version")
        for field in ("source", "encoder", "config", "runtime"):
            if not isinstance(manifest[field], dict):
                raise EmbeddingError(f"{field} must be an object")
        config = manifest["config"]
        _check_prefix(config["prefix"])
        for field in ("batch_size", "passages_per_file", "dimension"):
            _positive_integer(config[field], field)
        if config["output_dtype"] != "float32":
            raise EmbeddingError("output_dtype must be float32")
        limit = manifest["source"]["limit"]
        if limit is not None:
            _positive_integer(limit, "limit")
        if not isinstance(manifest["source"]["sha256"], str) or not re.fullmatch(
            r"[0-9a-f]{64}", manifest["source"]["sha256"]
        ):
            raise EmbeddingError("invalid source SHA-256")
        total = manifest["total_passages"]
        if type(total) is not int or total < 0 or type(manifest["complete"]) is not bool:
            raise EmbeddingError("invalid total_passages or complete flag")
        files = manifest["files"]
        if not isinstance(files, list):
            raise EmbeddingError("files must be a list")
        count = 0
        for index, entry in enumerate(files):
            expected_name = f"{config['prefix']}_{index:05d}.pkl"
            if entry["filename"] != expected_name:
                raise EmbeddingError(f"expected ordered filename {expected_name}")
            _positive_integer(entry["passages"], "file passage count")
            _positive_integer(entry["size_bytes"], "file byte count")
            if entry["passages"] > config["passages_per_file"] or (
                index < len(files) - 1 and entry["passages"] != config["passages_per_file"]
            ):
                raise EmbeddingError("invalid file passage boundary")
            if not isinstance(entry["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
                raise EmbeddingError("invalid file SHA-256")
            count += entry["passages"]
        if count != total or (limit is not None and total > limit):
            raise EmbeddingError("manifest passage totals do not match")
        if manifest["complete"] and not files:
            raise EmbeddingError("a completed corpus must contain passages")
    except (KeyError, TypeError, EmbeddingError) as error:
        raise EmbeddingError(f"{path}: invalid manifest: {error}") from error
    return manifest


def _validate_batch(ids, embeddings, dimension, location):
    if not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item.strip() for item in ids):
        raise EmbeddingError(f"{location}: IDs must be a nonempty list of nonempty strings")
    if not isinstance(embeddings, np.ndarray) or embeddings.shape != (len(ids), dimension):
        raise EmbeddingError(f"{location}: embedding shape must match ID count and dimension {dimension}")
    if embeddings.dtype != np.dtype("float32"):
        raise EmbeddingError(f"{location}: embeddings must have dtype float32")
    if not np.isfinite(embeddings).all():
        raise EmbeddingError(f"{location}: embeddings contain non-finite values")


def _read_file(directory, entry, dimension):
    path = directory / entry["filename"]
    try:
        if path.stat().st_size != entry["size_bytes"] or file_sha256(path) != entry["sha256"]:
            raise EmbeddingError(f"{path}: embedding size/SHA-256 mismatch")
        with path.open("rb") as stream:
            payload = pickle.load(stream)
            if stream.read(1):
                raise EmbeddingError(f"{path}: unexpected bytes after pickle payload")
        if not isinstance(payload, tuple) or len(payload) != 2:
            raise EmbeddingError(f"{path}: expected (document_ids, embeddings) tuple")
        ids, embeddings = payload
        _validate_batch(ids, embeddings, dimension, path)
        if len(ids) != entry["passages"]:
            raise EmbeddingError(f"{path}: passage count does not match manifest")
    except EmbeddingError:
        raise
    except (OSError, EOFError, pickle.UnpicklingError, ImportError, AttributeError, TypeError, ValueError) as error:
        raise EmbeddingError(f"{path}: cannot load embeddings: {error}") from error
    return ids, np.ascontiguousarray(embeddings)


def iter_embeddings(
    output_dir: str | Path, *, allow_incomplete: bool = False
) -> Iterator[tuple[list[str], np.ndarray]]:
    """Read verified files in manifest order, loading one file at a time.

    Only load pickle artifacts you created or trust. A manifest hash checks
    integrity, not whether a pickle came from a trusted source.
    """
    directory = Path(output_dir)
    manifest = _read_manifest(directory)
    if not manifest["complete"] and not allow_incomplete:
        raise EmbeddingError(f"{directory}: embedding generation is incomplete; resume it before indexing")
    for entry in manifest["files"]:
        ids, embeddings = _read_file(directory, entry, manifest["config"]["dimension"])
        yield ids, embeddings
        del ids, embeddings


def _commit_file(directory, manifest, ids, embeddings):
    filename = f"{manifest['config']['prefix']}_{len(manifest['files']):05d}.pkl"
    target = directory / filename
    staged = target.with_name(target.name + ".part")
    try:
        with staged.open("wb") as stream:
            # Protocol 5 supports in-band contiguous NumPy buffers without an
            # additional full-sized Python bytes copy. Python 3.10+ can read it.
            pickle.dump((ids, embeddings), stream, protocol=5)
            stream.flush()
            os.fsync(stream.fileno())
        entry = {
            "filename": filename,
            "passages": len(ids),
            "size_bytes": staged.stat().st_size,
            "sha256": file_sha256(staged),
        }
        staged.replace(target)
        updated = {
            **manifest,
            "files": [*manifest["files"], entry],
            "total_passages": manifest["total_passages"] + len(ids),
            "updated_at_utc": _now(),
        }
        _write_manifest(directory / "manifest.json", updated)
    finally:
        staged.unlink(missing_ok=True)
    logger.info("Saved %s: %d passages committed", filename, updated["total_passages"])
    return updated


def _semantic_encoder(metadata):
    metadata = json.loads(json.dumps(metadata))
    for name in ("query_encoder", "doc_encoder"):
        if isinstance(metadata.get(name), dict):
            metadata[name].pop("device", None)
    return metadata


def _source_documents(source, limit, start_row, sqlite_source):
    if sqlite_source:
        with SQLitePassageStore(source) as store:
            yield from store.iter_documents(start_row=start_row, stop_row=limit)
    else:
        with closing(iter_corpus(source, limit=limit)) as corpus:
            for _ in range(start_row):
                if next(corpus, None) is None:
                    raise EmbeddingError("corpus ended before the committed passage count")
            yield from corpus


def _distributed_context():
    torch = sys.modules.get("torch")
    if torch is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed
    return None


def _embedding_worker(encoder, batch_size, distributed):
    error = None
    while True:
        message = [None]
        distributed.broadcast_object_list(message, src=0)
        command, payload = message[0]
        if command == "batch":
            try:
                encoder.encode_corpus(payload, batch_size=batch_size)
            except Exception as caught:
                # The encoder reports rank errors collectively; wait for rank 0's stop.
                error = caught
        elif command == "error":
            raise EmbeddingError(payload) from error
        elif command == "done":
            if error is not None:
                raise EmbeddingError("worker encoding failed") from error
            return Path(payload)
        else:
            raise EmbeddingError(f"unknown embedding worker command: {command}")


def _distributed_batches(encoder, corpus, batch_size, distributed):
    iterator = iter(corpus)
    while batch := list(islice(iterator, batch_size * distributed.get_world_size())):
        distributed.broadcast_object_list([("batch", batch)], src=0)
        embeddings = encoder.encode_corpus(batch, batch_size=batch_size)
        yield [document.id for document in batch], embeddings


def embed_passages(
    encoder,
    corpus_path: str | Path,
    output_dir: str | Path,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    passages_per_file: int = 100000,
    prefix: str = "passages",
    limit: int | None = None,
    resume: bool = False,
    memory_budget_mb: float | None = None,
) -> Path:
    """Stream embeddings; initialized distributed groups use rank 0 as sole writer.

    All ranks must call this function with the same encoder and options.
    batch_size is per rank; each streaming window holds at most batch_size *
    world_size passages. Model inference/gather uses all ranks; only rank 0
    opens the corpus or artifacts and reports completion or I/O failure.
    """
    distributed = _distributed_context()
    if distributed is not None and distributed.get_rank() != 0:
        return _embedding_worker(encoder, batch_size, distributed)
    try:
        result = _write_embeddings(
            encoder, corpus_path, output_dir, batch_size=batch_size,
            passages_per_file=passages_per_file, prefix=prefix, limit=limit,
            resume=resume, memory_budget_mb=memory_budget_mb, distributed=distributed,
        )
    except BaseException as error:
        if distributed is not None:
            distributed.broadcast_object_list([("error", f"{type(error).__name__}: {error}")], src=0)
        raise
    if distributed is not None:
        distributed.broadcast_object_list([("done", str(result))], src=0)
    return result


def _write_embeddings(
    encoder,
    corpus_path: str | Path,
    output_dir: str | Path,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    passages_per_file: int = 100000,
    prefix: str = "passages",
    limit: int | None = None,
    resume: bool = False,
    memory_budget_mb: float | None = None,
    distributed=None,
) -> Path:
    """Stream corpus encoding into bounded pickle files and a commit manifest.

    Resume verifies corpus/config/runtime and every committed file, then skips
    those source passages without encoding them. Gzip skipping reads from the
    start. One writer is supported per output directory. Uncommitted payloads
    can be overwritten at the next deterministic filename on resume.
    """
    _positive_integer(batch_size, "batch_size")
    _positive_integer(passages_per_file, "passages_per_file")
    _check_prefix(prefix)
    if limit is not None:
        _positive_integer(limit, "limit")
    world_size = distributed.get_world_size() if distributed is not None else 1
    directory = Path(output_dir)
    manifest_path = directory / "manifest.json"
    if resume:
        manifest = _read_manifest(directory)
    elif directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"{directory}: output must be new/empty; use resume=True for an existing run")

    source = Path(corpus_path)
    source_stat = source.stat()
    fingerprint = (source_stat.st_size, source_stat.st_mtime_ns)
    sqlite_source = source.suffix.lower() in {".sqlite", ".sqlite3", ".db"}
    store_identity = None
    if sqlite_source:
        with SQLitePassageStore(source) as store:
            store_identity = store.identity
    source_metadata = {
        "path": str(source.resolve()),
        "sha256": store_identity["database"]["sha256"] if sqlite_source else file_sha256(source),
        "size_bytes": source_stat.st_size,
        "limit": limit,
    }
    if sqlite_source:
        source_metadata.update({"kind": "sqlite_passage_store", "store": store_identity})
    if (source.stat().st_size, source.stat().st_mtime_ns) != fingerprint:
        raise EmbeddingError("corpus changed while computing its SHA-256")
    # Snapshot metadata before encoding; the encoder API remains unchanged.
    encoder_metadata = json.loads(json.dumps(encoder.metadata, allow_nan=False))
    dimension = encoder.dimension
    _positive_integer(dimension, "dimension")
    check_memory(int(passages_per_file * dimension * 5 + batch_size * world_size * dimension * 8), memory_budget_mb)
    if sqlite_source:
        selected_rows = min(store_identity["rows"], limit) if limit is not None else store_identity["rows"]
        committed_rows = manifest["total_passages"] if resume else 0
        check_disk(directory, max(0, selected_rows - committed_rows) * dimension * 4)
    config = {
        "batch_size": batch_size,
        "passages_per_file": passages_per_file,
        "prefix": prefix,
        "dimension": dimension,
        "output_dtype": "float32",
        "world_size": world_size,
    }
    runtime = _runtime_versions()
    if resume:
        same_source = all(manifest["source"].get(key) == source_metadata[key] for key in ("sha256", "size_bytes", "limit"))
        same_encoder = manifest["encoder"] == encoder_metadata
        saved_config = {"world_size": 1, **manifest["config"]}
        same_config = saved_config == config
        if sqlite_source:
            same_source = same_source and manifest["source"].get("store") == store_identity
            same_encoder = _semantic_encoder(manifest["encoder"]) == _semantic_encoder(encoder_metadata)
            same_config = all(saved_config.get(key) == value for key, value in config.items() if key != "batch_size" or world_size > 1)
        if not same_source or not same_encoder or not same_config or manifest["runtime"] != runtime:
            raise EmbeddingError("resume requires matching corpus, encoder configuration, file settings and library versions")
        for ids, embeddings in iter_embeddings(directory, allow_incomplete=True):
            del ids, embeddings
        if manifest["complete"]:
            logger.info("Embedding run is already complete: %d passages", manifest["total_passages"])
            return manifest_path
        logger.info("Resuming after %d committed passages", manifest["total_passages"])
    else:
        directory.mkdir(parents=True, exist_ok=True)
        now = _now()
        manifest = {
            "kind": "passage_embeddings",
            "format_version": FORMAT_VERSION,
            "source": source_metadata,
            "encoder": encoder_metadata,
            "config": config,
            "runtime": runtime,
            "git_sha": _git_sha(),
            "created_at_utc": now,
            "updated_at_utc": now,
            "complete": False,
            "total_passages": 0,
            "files": [],
        }
        _write_manifest(manifest_path, manifest)

    if sqlite_source or distributed is not None:
        manifest.setdefault("sessions", []).append({
            "at_utc": _now(), "batch_size": batch_size, "world_size": world_size,
            "partition_scope": "streaming_window", "encoder": encoder_metadata, "runtime": runtime,
        })
        _write_manifest(manifest_path, manifest)

    buffer = None
    buffered_ids = []
    buffered = 0
    with closing(_source_documents(source, limit, manifest["total_passages"], sqlite_source)) as corpus:
        batches = (
            _distributed_batches(encoder, corpus, batch_size, distributed)
            if distributed is not None else encoder.iter_encode_corpus(corpus, batch_size=batch_size)
        )
        try:
            for batch_number, (ids, embeddings) in enumerate(batches, 1):
                _validate_batch(ids, embeddings, dimension, "encoder batch")
                if len(ids) > batch_size * world_size:
                    raise EmbeddingError("encoder batch exceeds requested batch_size")
                if limit is not None and manifest["total_passages"] + buffered + len(ids) > limit:
                    raise EmbeddingError("encoder produced more passages than the selected corpus limit")
                if buffer is None:
                    if manifest["files"] and manifest["files"][-1]["passages"] < passages_per_file:
                        raise EmbeddingError("partial final file already committed but corpus still has unprocessed passages")
                    capacity = min(passages_per_file, limit - manifest["total_passages"]) if limit is not None else passages_per_file
                    buffer = np.empty((capacity, dimension), dtype=np.float32)
                offset = 0
                while offset < len(ids):
                    take = min(passages_per_file - buffered, len(ids) - offset, len(buffer) - buffered)
                    if take <= 0:
                        raise EmbeddingError("encoder produced more passages than the selected corpus limit")
                    buffer[buffered:buffered + take] = embeddings[offset:offset + take]
                    buffered_ids.extend(ids[offset:offset + take])
                    buffered += take
                    offset += take
                    if buffered == passages_per_file:
                        manifest = _commit_file(directory, manifest, buffered_ids, buffer[:buffered])
                        buffered_ids, buffered = [], 0
                if batch_number % 100 == 0:
                    logger.info("Encoded %d passages", manifest["total_passages"] + buffered)
        finally:
            close = getattr(batches, "close", None)
            if close is not None:
                close()
    if (source.stat().st_size, source.stat().st_mtime_ns) != fingerprint:
        raise EmbeddingError("corpus changed during encoding; run remains incomplete")
    if buffered:
        manifest = _commit_file(directory, manifest, buffered_ids, buffer[:buffered])
    if manifest["total_passages"] == 0:
        raise EmbeddingError("corpus contains no passages; run remains incomplete")
    manifest = {**manifest, "complete": True, "updated_at_utc": _now()}
    _write_manifest(manifest_path, manifest)
    logger.info("Complete: %d passages in %d files", manifest["total_passages"], len(manifest["files"]))
    return manifest_path

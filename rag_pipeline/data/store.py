"""Resumable, immutable SQLite passage artifacts with stable zero-based rows."""

from collections.abc import Mapping
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from numbers import Integral
from pathlib import Path
import sqlite3
import time
import uuid

from .._artifacts import file_info
from ..types import Document
from .loaders import iter_corpus


logger = logging.getLogger(__name__)


def _atomic_json(path, value):
    from .._artifacts import write_json
    path = Path(path)
    staged = path.with_name(path.name + ".part")
    try:
        write_json(staged, value)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _state(connection):
    try:
        row = connection.execute("SELECT value FROM metadata WHERE key='state'").fetchone()
        result = json.loads(row[0])
        if result["kind"] != "passage_store" or result["format_version"] != 1 or type(result["rows"]) is not int or result["rows"] < 0:
            raise ValueError("invalid passage store state")
        return result
    except (sqlite3.Error, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid SQLite passage store: {error}") from error


def _save_state(connection, state):
    connection.execute("INSERT OR REPLACE INTO metadata VALUES ('state', ?)", (json.dumps(state, allow_nan=False),))


def _id_hash(connection):
    digest, count = sha256(), 0
    reported_at = time.monotonic()
    for row_idx, identifier in connection.execute("SELECT row_idx,id FROM passages ORDER BY row_idx"):
        if row_idx != count:
            raise ValueError("passage row indices must be contiguous from zero")
        data = identifier.encode("utf-8")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
        count += 1
        if count % 10000 == 0 and time.monotonic() - reported_at >= 15:
            logger.info("ID order check: %s passages scanned", count)
            reported_at = time.monotonic()
    return count, digest.hexdigest()


def _seal(path, state):
    logger.info("Computing completed SQLite checksum: %s", path)
    metadata = {**state, "database": file_info(path), "database_mtime_ns": path.stat().st_mtime_ns,
                "created_at_utc": datetime.now(timezone.utc).isoformat()}
    _atomic_json(path.with_name(path.name + ".manifest.json"), metadata)


def build_passage_store(corpus_path, store_path, *, batch_size=5000, resume=False):
    """Build a disk-backed corpus; only completed insert batches survive a crash.

    Gzip resume replays committed source rows. Encoding from the completed
    store instead seeks by row_idx and does not replay the source gzip.
    """
    _positive(batch_size, "batch_size")
    source, target = Path(corpus_path), Path(store_path)
    if source.resolve() == target.resolve():
        raise ValueError("store must differ from source")
    source_stat = source.stat()
    logger.info("Checking source checksum: %s (%s bytes)", source, source_stat.st_size)
    fingerprint = {"path": str(source.resolve()), **file_info(source)}
    logger.info("Source checksum complete")
    if (source.stat().st_size, source.stat().st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
        raise ValueError("source changed while computing corpus checksum")
    staged = target.with_name(target.name + ".part")
    manifest = target.with_name(target.name + ".manifest.json")
    if target.exists():
        if not resume:
            raise FileExistsError(f"{target}: store already exists")
        logger.info("Checking existing completed store: %s", target)
        with closing(sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True)) as connection:
            state = _state(connection)
        if not state["complete"] or any(state["source"][key] != fingerprint[key] for key in ("sha256", "size_bytes")):
            raise ValueError("completed store/source mismatch")
        if not manifest.exists():
            _seal(target, state)  # Recover a crash between DB promotion and manifest.
        verify_passage_store(target)
        logger.info("Reusing completed store: %s committed passages", state["rows"])
        return target
    if manifest.exists() or (staged.exists() and not resume):
        raise FileExistsError(f"{target}: existing store state requires resume=True")
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Opening SQLite work file: %s", staged)
    connection = sqlite3.connect(staged)
    try:
        connection.execute("PRAGMA cache_size=-65536")
        connection.execute("PRAGMA synchronous=FULL")
        logger.info("Reading checkpoint; SQLite may first recover an interrupted transaction")
        if connection.execute("SELECT name FROM sqlite_master WHERE name='metadata'").fetchone():
            state = _state(connection)
            if any(state["source"][key] != fingerprint[key] for key in ("sha256", "size_bytes")):
                raise ValueError("resume requires the same source corpus")
        else:
            connection.execute("CREATE TABLE passages(row_idx INTEGER PRIMARY KEY,id TEXT NOT NULL UNIQUE,title TEXT NOT NULL,text TEXT NOT NULL)")
            connection.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            state = {"kind": "passage_store", "format_version": 1, "store_id": str(uuid.uuid4()),
                     "source": fingerprint, "rows": 0, "complete": False}
            _save_state(connection, state)
            connection.commit()
        if not state["complete"]:
            logger.info("Checkpoint: %s committed passages; replaying source to this row", state["rows"])
            reported_at = time.monotonic()
            with closing(iter_corpus(source)) as documents:
                for row in range(state["rows"]):
                    if next(documents, None) is None:
                        raise ValueError("source ends before store checkpoint")
                    if (row + 1) % 10000 == 0 and time.monotonic() - reported_at >= 15:
                        logger.info("Replayed %s / %s source passages", row + 1, state["rows"])
                        reported_at = time.monotonic()
                logger.info("Replay complete; inserting passages in batches of %s", batch_size)
                reported_at = time.monotonic()
                batch = []
                for document in documents:
                    batch.append((state["rows"] + len(batch), document.id, document.title, document.text))
                    if len(batch) == batch_size:
                        _insert_batch(connection, state, batch)
                        batch = []
                        if time.monotonic() - reported_at >= 15:
                            logger.info("SQLite checkpoint: %s passages committed", state["rows"])
                            reported_at = time.monotonic()
                if batch:
                    _insert_batch(connection, state, batch)
            if (source.stat().st_size, source.stat().st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
                raise ValueError("source changed while building passage store")
            logger.info("All %s passages inserted; checking ID order and SQLite integrity", state["rows"])
            rows, digest = _id_hash(connection)
            if not rows or rows != state["rows"] or connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("store row count/integrity check failed")
            state.update({"complete": True, "id_order_sha256": digest})
            _save_state(connection, state)
            connection.commit()
    except sqlite3.IntegrityError as error:
        raise ValueError(f"duplicate or invalid passage ID: {error}") from error
    finally:
        connection.close()
    logger.info("Publishing completed SQLite store: %s", target)
    staged.replace(target)
    _seal(target, state)
    logger.info("SQLite store complete: %s passages", state["rows"])
    return target


def _insert_batch(connection, state, batch):
    updated = {**state, "rows": state["rows"] + len(batch)}
    with connection:
        connection.executemany("INSERT INTO passages VALUES (?,?,?,?)", batch)
        _save_state(connection, updated)
    state.update(updated)


class SQLitePassageStore(Mapping):
    """Read-only lookup with completion, size and embedded metadata checks.

    Drive remounts may change mtime without changing the database. By default
    mtime is not an integrity check and opening never rewrites the manifest.
    Use strict_mtime=True for the old timestamp check, or verify_passage_store
    for full checksum/row/integrity validation. Fast opening cannot detect
    same-size content changes that leave the embedded metadata unchanged.
    """

    def __init__(self, path, *, cache_mb=64, strict_mtime=False):
        _positive(cache_mb, "cache_mb")
        self.path = Path(path)
        with self.path.with_name(self.path.name + ".manifest.json").open(encoding="utf-8") as stream:
            self.manifest = json.load(stream)
        stat = self.path.stat()
        if self.manifest.get("complete") is not True or stat.st_size != self.manifest["database"]["size_bytes"]:
            raise ValueError("passage store size changed or incomplete; run verify-store")
        if strict_mtime and stat.st_mtime_ns != self.manifest["database_mtime_ns"]:
            raise ValueError("passage store changed or incomplete; run verify-store (and refresh metadata for an identical relocated file)")
        self.connection = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            self.connection.execute(f"PRAGMA cache_size={-int(cache_mb) * 1024}")
            state = _state(self.connection)
            if any(state.get(key) != self.manifest.get(key) for key in ("store_id", "rows", "complete", "id_order_sha256", "source")):
                raise ValueError("store metadata disagrees with manifest")
        except BaseException:
            self.connection.close()
            raise

    @property
    def identity(self):
        return deepcopy({key: self.manifest[key] for key in ("store_id", "rows", "id_order_sha256", "source", "database")})

    def __len__(self):
        return self.manifest["rows"]

    def __iter__(self):
        cursor = self.connection.execute("SELECT id FROM passages ORDER BY row_idx")
        try:
            for row in cursor:
                yield row[0]
        finally:
            cursor.close()

    def __getitem__(self, identifier):
        return self.get_many([identifier])[0]

    def get_many(self, ids):
        identifiers = []
        for value in ids:
            if isinstance(value, bool) or not isinstance(value, (str, Integral)) or not str(value).strip():
                raise ValueError("passage IDs must be nonempty strings or integers")
            identifiers.append(str(value))
        return self._get_many(identifiers, "id")

    def get_rows(self, rows):
        rows = list(rows)
        if any(isinstance(row, bool) or not isinstance(row, Integral) or row < 0 for row in rows):
            raise ValueError("row indices must be nonnegative integers")
        return self._get_many([int(row) for row in rows], "row_idx")

    def _get_many(self, values, column):
        found = {}
        for start in range(0, len(values), 900):
            batch = values[start:start + 900]
            for row_idx, identifier, title, text in self.connection.execute(
                f"SELECT row_idx,id,title,text FROM passages WHERE {column} IN ({','.join('?' for _ in batch)})", batch,
            ):
                found[identifier if column == "id" else row_idx] = Document(identifier, title, text)
        try:
            return [found[value] for value in values]
        except KeyError as error:
            raise KeyError(f"missing passage {column}={error.args[0]!r}") from error

    def iter_documents(self, *, start_row=0, batch_size=1000, stop_row=None):
        _positive(batch_size, "batch_size")
        if type(start_row) is not int or start_row < 0:
            raise ValueError("start_row must be nonnegative")
        end = len(self) if stop_row is None else min(stop_row, len(self))
        cursor = self.connection.execute("SELECT id,title,text FROM passages WHERE row_idx>=? AND row_idx<? ORDER BY row_idx", (start_row, end))
        try:
            while rows := cursor.fetchmany(batch_size):
                for row in rows:
                    yield Document(*row)
        finally:
            cursor.close()

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def verify_passage_store(path, *, refresh=False):
    """Full checksum/row/integrity verification, optionally refreshing relocation mtime."""
    path = Path(path)
    manifest = path.with_name(path.name + ".manifest.json")
    with manifest.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    logger.info("Verifying SQLite checksum: %s", path)
    if file_info(path) != metadata["database"] or metadata.get("complete") is not True:
        raise ValueError("passage store checksum/size mismatch")
    logger.info("SQLite checksum matches; checking metadata and ID order")
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        state = _state(connection)
        rows, digest = _id_hash(connection)
        if any(state.get(key) != metadata.get(key) for key in ("store_id", "rows", "id_order_sha256", "source", "complete")) or (rows, digest) != (metadata["rows"], metadata["id_order_sha256"]):
            raise ValueError("passage store integrity/row metadata mismatch")
        logger.info("ID order verified: %s passages; checking SQLite structure", rows)
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("passage store integrity/row metadata mismatch")
    finally:
        connection.close()
    if refresh:
        metadata["database_mtime_ns"] = path.stat().st_mtime_ns
        _atomic_json(manifest, metadata)
        logger.info("SQLite verified; manifest mtime refreshed")
    return {"valid": True, "rows": rows, "store_id": metadata["store_id"]}

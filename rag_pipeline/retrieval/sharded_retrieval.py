"""Shard-first retrieval with query vectors/candidates/checkpoints on disk."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np

from .._artifacts import file_info, input_metadata, runtime_versions, staged_files, write_json
from .._resources import check_memory, check_disk
from ..data import iter_qa
from . import DEFAULT_BATCH_SIZE
from .index import _positive_int


def _save(connection, state):
    connection.execute("INSERT OR REPLACE INTO metadata VALUES ('state',?)", (json.dumps(state, allow_nan=False),))


def retrieve_to_file(retriever, questions_path, output_path, *, top_k=20, batch_size=DEFAULT_BATCH_SIZE,
                     work_dir=None, resume=False, memory_budget_mb=None):
    """Search each shard once for all query batches, returning the JSONL path.

    Timing is job/phase wall time, never claimed as individual-query latency.
    The workspace survives interruptions; final JSONL/manifest are atomic.
    """
    if not getattr(retriever.index, "is_sharded", False):
        raise ValueError("disk-workspace retrieval requires a sharded index")
    top_k = _positive_int(top_k, "top_k")
    batch_size = _positive_int(batch_size, "batch_size")
    index, store = retriever.index, retriever.passages
    k = min(top_k, index.metadata["vectors"])
    if index.execution.gpu_id is not None and min(k, index.metadata["shard_size"]) > 2048:
        raise ValueError("GPU effective shard Top-k must be <=2048")
    largest_shard = max(entry["row_count"] for entry in index.metadata["shards"])
    check_memory(largest_shard * index.vector_sz * 8 + batch_size * (index.vector_sz * 8 + k * 64), memory_budget_mb)
    source, output = Path(questions_path), Path(output_path)
    manifest = output.with_name(output.name + ".manifest.json")
    initial_stat = source.stat()
    source_info = file_info(source)
    index_identity = (index.metadata if index.metadata.get("kind") == "prebuilt_sharded_faiss_index"
                      else file_info(index.directory / "manifest.json"))
    fingerprint = {"input": source_info, "index": index_identity,
                   "encoder": retriever.encoder.metadata, "device": index.device, "output_path": str(output.resolve()),
                   "top_k": top_k, "batch_size": batch_size, "runtime": runtime_versions()}
    if output.exists() or manifest.exists():
        if resume and output.exists() and manifest.exists():
            metadata = input_metadata(output)
            if metadata.get("fingerprint") == fingerprint:
                return output
        if not resume or manifest.exists():
            raise FileExistsError("retrieval output exists or does not match the resumed job")
    workspace = Path(work_dir) if work_dir is not None else output.with_name(output.name + ".work")
    workspace.mkdir(parents=True, exist_ok=True)
    database = workspace / "workspace.sqlite"
    if output.exists() and not database.exists():
        raise FileExistsError("uncommitted output has no matching retrieval workspace")
    if database.exists() and not resume:
        raise FileExistsError("retrieval workspace exists; use resume=True")
    connection = sqlite3.connect(database)
    try:
        connection.execute("PRAGMA cache_size=-65536")
        connection.execute("PRAGMA synchronous=FULL")
        if connection.execute("SELECT name FROM sqlite_master WHERE name='metadata'").fetchone():
            state = json.loads(connection.execute("SELECT value FROM metadata WHERE key='state'").fetchone()[0])
            if state["fingerprint"] != fingerprint:
                raise ValueError("retrieval resume requires matching input, index, encoder, batches, device and runtime")
        else:
            connection.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
            connection.execute("CREATE TABLE queries(idx INTEGER PRIMARY KEY,record TEXT NOT NULL,vector BLOB NOT NULL)")
            connection.execute("CREATE TABLE candidates(idx INTEGER PRIMARY KEY,rows BLOB NOT NULL,scores BLOB NOT NULL)")
            state = {"fingerprint": fingerprint, "encoded": 0, "queries_complete": False, "next_shard": 0,
                     "query_encoding_seconds": 0., "shard_search_seconds": 0.}
            _save(connection, state)
            connection.commit()
        if not state["queries_complete"]:
            _encode_queries(connection, state, retriever, source, batch_size, workspace)
            current = source.stat()
            if (current.st_size, current.st_mtime_ns) != (initial_stat.st_size, initial_stat.st_mtime_ns):
                raise ValueError("query source changed during encoding")
            with connection:
                state["queries_complete"] = True
                _save(connection, state)
        # Candidate payload plus one rollback copy; SQLite overhead is additional.
        check_disk(workspace, state["encoded"] * k * 24)
        for number in range(state["next_shard"], len(index.metadata["shards"])):
            started = time.perf_counter()
            with index.load_shard(number) as shard:
                cursor = connection.execute("SELECT q.idx,q.vector,c.rows,c.scores FROM queries q LEFT JOIN candidates c ON c.idx=q.idx ORDER BY q.idx")
                try:
                    connection.execute("BEGIN")
                    while batch := cursor.fetchmany(batch_size):
                        queries = np.stack([np.frombuffer(row[1], dtype=np.float32) for row in batch])
                        scores, labels = shard.index.search(queries, min(k, shard.entry["row_count"]))
                        if np.any(labels >= shard.entry["row_count"]) or np.any(labels < -1) or not np.isfinite(scores[labels >= 0]).all():
                            raise ValueError("invalid FAISS labels/scores")
                        updates = []
                        for row, new_scores, local_rows in zip(batch, scores, labels):
                            valid = local_rows >= 0
                            old_rows = np.frombuffer(row[2], dtype=np.int64) if row[2] is not None else np.empty(0, dtype=np.int64)
                            old_scores = np.frombuffer(row[3], dtype=np.float32) if row[3] is not None else np.empty(0, dtype=np.float32)
                            global_rows = np.concatenate((old_rows, local_rows[valid] + shard.entry["row_start"]))
                            combined_scores = np.concatenate((old_scores, new_scores[valid]))
                            order = np.argsort(-combined_scores, kind="stable")[:k]
                            updates.append((row[0], global_rows[order].astype(np.int64).tobytes(), combined_scores[order].astype(np.float32).tobytes()))
                        connection.executemany("INSERT OR REPLACE INTO candidates VALUES (?,?,?)", updates)
                    updated = {**state, "next_shard": number + 1,
                               "shard_search_seconds": state["shard_search_seconds"] + time.perf_counter() - started}
                    _save(connection, updated)
                    connection.commit()
                    state = updated
                except BaseException:
                    connection.rollback()
                    raise
                finally:
                    cursor.close()
        started = time.perf_counter()
        if state.get("exporting"):
            # Only this validated job owns these deterministic export paths.
            output.unlink(missing_ok=True)
            for path in (output, manifest):
                path.with_name(path.name + ".part").unlink(missing_ok=True)
        elif output.exists():
            raise FileExistsError("existing output is not owned by this workspace export")
        with connection:
            state["exporting"] = True
            _save(connection, state)
        with staged_files([output, manifest]) as stages:
            with stages[output].open("w", encoding="utf-8", newline="\n") as stream:
                cursor = connection.execute("SELECT q.record,c.rows,c.scores FROM queries q JOIN candidates c ON c.idx=q.idx ORDER BY q.idx")
                try:
                    while batch := cursor.fetchmany(batch_size):
                        all_rows = [np.frombuffer(row[1], dtype=np.int64).tolist() for row in batch]
                        documents = store.get_rows([identifier for rows in all_rows for identifier in rows])
                        offset = 0
                        for row, rows in zip(batch, all_rows):
                            selected = documents[offset:offset + len(rows)]
                            offset += len(rows)
                            scores = np.frombuffer(row[2], dtype=np.float32)
                            record = json.loads(row[0])
                            record["ctxs"] = [{"id": doc.id, "title": doc.title, "text": doc.text, "score": float(score)} for doc, score in zip(selected, scores)]
                            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                finally:
                    cursor.close()
                stream.flush()
                os.fsync(stream.fileno())
            current = source.stat()
            if (current.st_size, current.st_mtime_ns) != (initial_stat.st_size, initial_stat.st_mtime_ns):
                raise ValueError("query source changed during retrieval")
            write_json(stages[manifest], {
                "kind": "retrieved_qa", "format_version": 1, "complete": True,
                "input": {"path": str(source.resolve()), **source_info}, "source": input_metadata(source),
                "output": {"path": str(output.resolve()), **file_info(stages[output])},
                "fingerprint": fingerprint, "retriever": retriever.metadata, "examples": state["encoded"],
                "config": {"top_k": top_k, "batch_size": batch_size, "layout": "sharded", "dtype": "float32"},
                "job_timing": {"query_encoding_seconds": state["query_encoding_seconds"], "shard_search_seconds": state["shard_search_seconds"],
                               "materialize_seconds": time.perf_counter() - started,
                               "scope": "committed phase wall time; not individual-query latency"},
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            })
    finally:
        connection.close()
    return output


def _encode_queries(connection, state, retriever, source, batch_size, workspace):
    from contextlib import closing
    from itertools import islice
    with closing(iter_qa(source)) as records:
        for _ in range(state["encoded"]):
            if next(records, None) is None:
                raise ValueError("queries end before encoding checkpoint")
        while batch := list(islice(records, batch_size)):
            check_disk(workspace, sum(len(json.dumps(record).encode("utf-8")) for record in batch)
                       + len(batch) * retriever.encoder.dimension * 4)
            started = time.perf_counter()
            vectors = retriever.encoder.encode_queries([record["question"] for record in batch], batch_size=batch_size)
            if vectors.shape != (len(batch), retriever.encoder.dimension) or vectors.dtype != np.float32 or not np.isfinite(vectors).all():
                raise ValueError("invalid query embeddings")
            updated = {**state, "encoded": state["encoded"] + len(batch),
                       "query_encoding_seconds": state["query_encoding_seconds"] + time.perf_counter() - started}
            with connection:
                connection.executemany("INSERT INTO queries VALUES (?,?,?)", [
                    (state["encoded"] + i, json.dumps(record, ensure_ascii=False, allow_nan=False), vector.tobytes())
                    for i, (record, vector) in enumerate(zip(batch, vectors))
                ])
                _save(connection, updated)
            state.update(updated)

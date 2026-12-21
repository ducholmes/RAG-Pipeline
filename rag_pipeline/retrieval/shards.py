"""Float32 Flat shards with implicit global-row labels and bounded lifetimes."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
from types import SimpleNamespace

import faiss
import numpy as np

from .._artifacts import file_info, runtime_versions, write_json_atomic
from .._resources import check_disk, check_memory
from ..data import SQLitePassageStore
from .embeddings import _read_manifest, _read_file
from .index import _device, _check_gpu, _positive_int, _vectors

logger = logging.getLogger(__name__)


class _Device:
    def __init__(self, dimension, device):
        self.dimension = dimension
        self.device, self.gpu_id = _device(device)
        self.resources = None
        if self.gpu_id is not None:
            _check_gpu(self.gpu_id)
            self.resources = faiss.StandardGpuResources()

    def runtime(self, cpu):
        if self.gpu_id is None:
            return cpu
        options = faiss.GpuClonerOptions()
        options.useFloat16 = False
        if hasattr(options, "use_cuvs"):
            options.use_cuvs = False
        return faiss.index_cpu_to_gpu(self.resources, self.gpu_id, cpu, options)

    def new(self):
        return self.runtime(faiss.IndexFlatIP(self.dimension))

    def snapshot(self, index):
        return index if self.gpu_id is None else faiss.index_gpu_to_cpu(index)


def _verify_file(directory, entry):
    path = directory / entry["filename"]
    if file_info(path) != {key: entry[key] for key in ("size_bytes", "sha256")}:
        raise ValueError(f"{path}: shard size/SHA-256 mismatch")


def read_shard_manifest(directory, *, incomplete=False):
    path = Path(directory) / "manifest.json"
    try:
        with path.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        if metadata["kind"] != "sharded_faiss_index" or metadata["format_version"] != 1 or metadata["index_type"] != "IndexFlatIP" or metadata["metric"] != "inner_product" or metadata["dtype"] != "float32":
            raise ValueError("expected float32 sharded Flat IP index")
        _positive_int(metadata["dimension"], "dimension")
        _positive_int(metadata["expected_vectors"], "expected_vectors")
        _positive_int(metadata["shard_size"], "shard_size")
        if type(metadata["complete"]) is not bool or (not incomplete and not metadata["complete"]):
            raise ValueError("sharded index is incomplete")
        offset = 0
        for number, entry in enumerate(metadata["shards"]):
            if entry["filename"] != f"shard_{number:05d}.faiss" or entry["row_start"] != offset:
                raise ValueError("invalid shard filename/range order")
            _positive_int(entry["row_count"], "row_count")
            if entry["row_count"] > metadata["shard_size"] or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
                raise ValueError("invalid shard count/hash")
            offset += entry["row_count"]
        if offset != metadata["vectors"] or offset > metadata["expected_vectors"] or (metadata["complete"] and offset != metadata["expected_vectors"]):
            raise ValueError("shard totals differ from manifest")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: invalid shard manifest: {error}") from error
    return metadata


def build_sharded_index(embeddings_dir, output_dir, passages, *, shard_size=100000, indexing_batch_size=100000,
                        device="cpu", resume=False, memory_budget_mb=None):
    shard_size = _positive_int(shard_size, "shard_size")
    indexing_batch_size = _positive_int(indexing_batch_size, "indexing_batch_size")
    source_dir, directory = Path(embeddings_dir), Path(output_dir)
    source_info = file_info(source_dir / "manifest.json")
    embedding = _read_manifest(source_dir)
    if file_info(source_dir / "manifest.json") != source_info:
        raise ValueError("embedding manifest changed while reading")
    if not embedding["complete"]:
        raise ValueError("embedding generation must be complete before index build")
    dimension, expected = embedding["config"]["dimension"], embedding["total_passages"]
    largest = max(entry["passages"] for entry in embedding["files"])
    check_memory((largest * 5 + 2 * shard_size * 4) * dimension, memory_budget_mb)
    with SQLitePassageStore(passages) as store:
        identity = store.identity
        if expected > len(store):
            raise ValueError("embedding count exceeds passage store")
        source = embedding["source"]
        if source.get("kind") == "sqlite_passage_store":
            if source["store"] != identity:
                raise ValueError("embedding/store identity mismatch")
        elif any(source[key] != identity["source"][key] for key in ("sha256", "size_bytes")):
            raise ValueError("raw embedding source differs from passage store source")
        if directory.exists() and any(directory.iterdir()):
            if not resume:
                raise FileExistsError("sharded output must be new/empty or resumed explicitly")
            manifest = read_shard_manifest(directory, incomplete=True)
            if manifest["source"]["embedding_manifest_sha256"] != source_info["sha256"] or manifest["store"] != identity or manifest["shard_size"] != shard_size:
                raise ValueError("resume requires the same embeddings, store and shard layout")
            for entry in manifest["shards"]:
                _verify_file(directory, entry)
            if manifest["complete"]:
                return directory / "manifest.json"
        else:
            directory.mkdir(parents=True, exist_ok=True)
            manifest = {"kind": "sharded_faiss_index", "format_version": 1, "complete": False,
                        "index_type": "IndexFlatIP", "metric": "inner_product", "dtype": "float32",
                        "dimension": dimension, "expected_vectors": expected, "vectors": 0,
                        "shard_size": shard_size, "shards": [], "store": identity,
                        "source": {"embedding_manifest_sha256": source_info["sha256"], "embedding_manifest": embedding}}
            write_json_atomic(directory / "manifest.json", manifest)
        check_disk(directory, (expected - manifest["vectors"]) * dimension * 4)
        execution = _Device(dimension, device)
        manifest.setdefault("sessions", []).append({"at_utc": datetime.now(timezone.utc).isoformat(),
                                                    "device": execution.device, "dtype": "float32",
                                                    "indexing_batch_size": indexing_batch_size,
                                                    "runtime": runtime_versions()})
        write_json_atomic(directory / "manifest.json", manifest)
        current = None
        offset = 0
        try:
            for entry in embedding["files"]:
                count = entry["passages"]
                if offset + count <= manifest["vectors"]:
                    offset += count
                    continue
                ids, vectors = _read_file(source_dir, entry, dimension)
                expected_ids = [doc.id for doc in store.iter_documents(start_row=offset, stop_row=offset + count)]
                if ids != expected_ids:
                    raise ValueError("embedding IDs do not match passage store row order")
                start = max(0, manifest["vectors"] - offset)
                while start < count:
                    if current is None:
                        current = execution.new()
                    take = min(count - start, shard_size - current.ntotal, indexing_batch_size)
                    current.add(vectors[start:start + take])
                    start += take
                    if current.ntotal == shard_size:
                        _commit_shard(directory, manifest, execution, current)
                        current = None
                offset += count
                del ids, vectors, expected_ids
            if current is not None:
                _commit_shard(directory, manifest, execution, current)
                current = None
        finally:
            current = None
        if manifest["vectors"] != expected or file_info(source_dir / "manifest.json") != source_info:
            raise ValueError("embedding totals/source changed during shard build")
        manifest["complete"] = True
        write_json_atomic(directory / "manifest.json", manifest)
    return directory / "manifest.json"


def _commit_shard(directory, manifest, execution, index):
    name = f"shard_{len(manifest['shards']):05d}.faiss"
    target, staged = directory / name, directory / (name + ".part")
    cpu = execution.snapshot(index)
    try:
        faiss.write_index(cpu, str(staged))
        with staged.open("r+b") as stream:
            os.fsync(stream.fileno())
        info = file_info(staged)
        staged.replace(target)
        updated = {**manifest, "shards": [*manifest["shards"], {
            "filename": name, "row_start": manifest["vectors"], "row_count": index.ntotal, **info,
        }], "vectors": manifest["vectors"] + index.ntotal}
        write_json_atomic(directory / "manifest.json", updated)
        manifest.update(updated)
        logger.info("Committed %s: %d vectors", name, updated["vectors"])
    finally:
        cpu = None
        staged.unlink(missing_ok=True)


def merge_topk(old_rows, old_scores, new_rows, new_scores, k):
    rows = np.concatenate((old_rows, new_rows), axis=1)
    scores = np.concatenate((old_scores, new_scores), axis=1)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(rows, order, axis=1), np.take_along_axis(scores, order, axis=1)


def _inspect_prebuilt_shards(directory, store):
    manifest = directory / "manifest.json"
    if manifest.exists() or manifest.is_symlink():
        raise ValueError(f"{manifest}: use the standard index loader when a manifest is present")
    if any(directory.glob("*.part")):
        raise ValueError(f"{directory}: unfinished .part files are present")

    filenames = {path.name for path in directory.glob("shard-*.faiss")}
    if not filenames:
        raise ValueError(f"{directory}: expected shard-000.faiss and subsequent shards")
    entries = []
    dimension, row_start = None, 0
    for number in range(len(filenames)):
        filename = f"shard-{number:03d}.faiss"
        if filename not in filenames:
            raise ValueError(f"{directory}: missing {filename}; shard numbering must be consecutive")
        path = directory / filename
        before = path.stat()
        info = file_info(path)
        native = faiss.read_index(str(path))
        if (not isinstance(native, faiss.IndexFlatIP) or native.metric_type != faiss.METRIC_INNER_PRODUCT
                or native.d < 1 or native.ntotal < 1):
            raise ValueError(f"{path}: expected a nonempty IndexFlatIP shard")
        shard_dimension, row_count = native.d, native.ntotal
        del native
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"{path}: shard changed while inspecting it")
        if dimension is not None and dimension != shard_dimension:
            raise ValueError(f"{path}: dimension differs from the other shards")
        dimension = shard_dimension
        entries.append({"filename": filename, "row_start": row_start, "row_count": row_count, **info})
        row_start += row_count
    if row_start != len(store):
        raise ValueError(f"shard vector count ({row_start}) must equal passage store row count ({len(store)})")
    return {
        "kind": "prebuilt_sharded_faiss_index",
        "index_type": "IndexFlatIP", "metric": "inner_product", "dtype": "float32",
        "dimension": dimension, "vectors": row_start,
        "shard_size": max(entry["row_count"] for entry in entries),
        "shards": entries, "store": store.identity,
        "row_mapping": "caller_confirmed_store_order",
    }


class ShardedIndex:
    is_sharded = True
    use_float16 = False
    float16_quantized = False

    def __init__(self, directory, store, *, device="cpu", memory_budget_mb=None, _prebuilt=False):
        self.directory = Path(directory)
        if _prebuilt:
            self.metadata = _inspect_prebuilt_shards(self.directory, store)
        else:
            self.metadata = read_shard_manifest(self.directory)
            if store.identity != self.metadata["store"]:
                raise ValueError("sharded index and passage store identities differ")
        self.store = store
        self.vector_sz = self.metadata["dimension"]
        self.execution = _Device(self.vector_sz, device)
        self.device = self.execution.device
        self.memory_budget_mb = memory_budget_mb
        self.active_shards = 0

    @contextmanager
    def load_shard(self, number):
        if self.active_shards:
            raise RuntimeError("only one shard may be loaded at a time")
        entry = self.metadata["shards"][number]
        check_memory(entry["row_count"] * self.vector_sz * 8, self.memory_budget_mb)
        _verify_file(self.directory, entry)
        handle = SimpleNamespace(index=None, entry=entry)
        cpu = None
        self.active_shards = 1
        try:
            cpu = faiss.read_index(str(self.directory / entry["filename"]))
            if not isinstance(cpu, faiss.IndexFlatIP) or cpu.d != self.vector_sz or cpu.ntotal != entry["row_count"] or cpu.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise ValueError("native shard type/dimension/count/metric mismatch")
            handle.index = self.execution.runtime(cpu)
            cpu = None
            yield handle
        finally:
            handle.index = None
            cpu = None
            self.active_shards = 0

    def search_knn(self, query_vectors, top_docs, index_batch_size=2048):
        vectors = _vectors(query_vectors, self.vector_sz, "query_vectors")
        k = min(_positive_int(top_docs, "top_docs"), self.metadata["vectors"])
        batch_size = _positive_int(index_batch_size, "index_batch_size")
        if self.execution.gpu_id is not None and min(k, self.metadata["shard_size"]) > 2048:
            raise ValueError("GPU effective Top-k must be <=2048")
        results = []
        # Finite API: the file-based retrieval workspace is the efficient route
        # for a complete QA benchmark (shard outside, all query batches inside).
        for start in range(0, len(vectors), batch_size):
            query = vectors[start:start + batch_size]
            rows = np.empty((len(query), 0), dtype=np.int64)
            scores = np.empty((len(query), 0), dtype=np.float32)
            for number, entry in enumerate(self.metadata["shards"]):
                with self.load_shard(number) as shard:
                    new_scores, labels = shard.index.search(query, min(k, entry["row_count"]))
                    if np.any(labels < 0) or np.any(labels >= entry["row_count"]) or not np.isfinite(new_scores).all():
                        raise ValueError("invalid FAISS labels/scores")
                    rows, scores = merge_topk(rows, scores, labels + entry["row_start"], new_scores, k)
            for row_ids, row_scores in zip(rows, scores):
                documents = self.store.get_rows(row_ids.tolist())
                results.append(([doc.id for doc in documents], row_scores))
        return results

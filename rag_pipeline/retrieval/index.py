# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Adapted from EXIT-RAG/utils/src/index.py and
# https://github.com/facebookresearch/contriever/blob/main/src/index.py.
# Licensed under CC BY-NC 4.0; see LICENSE-contriever.txt and NOTICE.md.
# Changes: CPU/CUDA Flat index, validation, bounded builds, safe Top-k handling,
# atomic artifact commits, provenance, and transactional loading.

"""EXIT-style CPU/CUDA Flat inner-product search, with optional half storage."""

from collections.abc import Iterable, Mapping
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import logging
from numbers import Integral
import os
from pathlib import Path
import pickle
import re

import faiss
import numpy as np

from ..data._io import file_sha256
from .embeddings import _read_manifest as _read_embedding_manifest
from .embeddings import _write_manifest, iter_embeddings


logger = logging.getLogger(__name__)
FORMAT_VERSION = 1
INDEX_FILE = "index.faiss"
MAPPING_FILE = "index_meta.faiss"
GPU_MAX_K = 2048


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _new_output(directory):
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"{directory}: index output must be new or empty")


def _ids(values):
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise ValueError("ids must be an iterable of strings or integers")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (str, Integral)) or not str(value).strip():
            raise ValueError("each id must be a nonempty string or integer")
        result.append(str(value))
    return result


def _vectors(values, dimension, name):
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != dimension:
        raise ValueError(f"{name} must have shape (N, {dimension})")
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numeric values")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite float32 values")
    return array


def _device(value):
    if value == "cpu":
        return "cpu", None
    if value == "cuda":
        return "cuda:0", 0
    if isinstance(value, str) and re.fullmatch(r"cuda:[0-9]+", value):
        number = int(value.split(":")[1])
        return f"cuda:{number}", number
    raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N' with a nonnegative GPU ID")


def _check_gpu(device_id):
    required = ("StandardGpuResources", "GpuClonerOptions", "GpuIndexFlat", "index_cpu_to_gpu", "index_gpu_to_cpu", "get_num_gpus")
    if any(not callable(getattr(faiss, name, None)) for name in required):
        raise RuntimeError(
            "CUDA indexing requires a GPU-enabled FAISS build; faiss-cpu and PyTorch CUDA alone are not sufficient. "
            'Install a compatible FAISS GPU build with pip install -e ".[index-gpu]" '
            "(CUDA 12), replacing faiss-cpu first; see the README."
        )
    try:
        count = faiss.get_num_gpus()
    except RuntimeError as error:
        raise RuntimeError(f"could not query FAISS CUDA devices: {error}") from error
    if device_id >= count:
        raise ValueError(f"CUDA device {device_id} is unavailable; FAISS reports {count} GPU(s)")


def _check_half_range(values, name):
    if values.size:
        smallest, largest = values.min(), values.max()
        maximum = np.finfo(np.float16).max
        if not np.isfinite(smallest) or not np.isfinite(largest) or smallest < -maximum or largest > maximum:
            raise ValueError(f"{name} cannot be represented as finite float16 values")


def _versions():
    result = {"faiss": faiss.__version__, "numpy": np.__version__}
    try:
        result["rag-pipeline"] = version("rag-pipeline")
    except PackageNotFoundError:
        result["rag-pipeline"] = None
    return result


def _read_index_manifest(directory):
    path = directory / "manifest.json"
    try:
        with path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        if not isinstance(manifest, dict) or manifest["kind"] != "faiss_index":
            raise ValueError("not a FAISS index manifest")
        if type(manifest["format_version"]) is not int or manifest["format_version"] != FORMAT_VERSION:
            raise ValueError("unsupported index manifest version")
        if manifest["complete"] is not True:
            raise ValueError("index is incomplete")
        if manifest["index_type"] != "IndexFlatIP" or manifest["metric"] != "inner_product":
            raise ValueError("only IndexFlatIP inner-product indexes are supported")
        _positive_int(manifest["dimension"], "dimension")
        if type(manifest["vectors"]) is not int or manifest["vectors"] < 0:
            raise ValueError("invalid vector count")
        if not isinstance(manifest["files"], dict) or set(manifest["files"]) != {INDEX_FILE, MAPPING_FILE}:
            raise ValueError("manifest must describe index.faiss and index_meta.faiss")
        for name, entry in manifest["files"].items():
            _positive_int(entry["size_bytes"], "file byte count")
            digest = entry["sha256"]
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"invalid SHA-256 for {name}")
        if manifest["source"] is not None and not isinstance(manifest["source"], dict):
            raise ValueError("source metadata must be an object or null")
        if type(manifest.get("float16_quantized", False)) is not bool:
            raise ValueError("float16_quantized must be a boolean")
        if "execution" in manifest:
            execution = manifest["execution"]
            if not isinstance(execution, dict):
                raise ValueError("execution must be an object")
            _, gpu_id = _device(execution["device"])
            if type(execution["use_float16"]) is not bool or (gpu_id is None and execution["use_float16"]):
                raise ValueError("invalid recorded execution precision")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{path}: cannot load a complete index manifest: {error}") from error
    return manifest


class Indexer:
    """Flat-only version of EXIT's Indexer API, with no model dependencies.

    `index` and `index_id_to_db_id` retain the reference attribute names.
    Duplicate external IDs are preserved as distinct vector positions.
    """

    def __init__(self, vector_sz, *, device="cpu", use_float16=False):
        self.vector_sz = _positive_int(vector_sz, "vector_sz")
        self._device, self._gpu_id = _device(device)
        if type(use_float16) is not bool:
            raise ValueError("use_float16 must be a boolean")
        if self._gpu_id is None and use_float16:
            raise ValueError("use_float16 is supported only for CUDA indexes")
        self._use_float16 = use_float16
        self._gpu_resources = None
        self._float16_quantized = False
        if self._gpu_id is not None:
            _check_gpu(self._gpu_id)
        self.index, self._gpu_resources = self._runtime_index(faiss.IndexFlatIP(self.vector_sz))
        self.index_id_to_db_id = []
        self.metadata = None

    @property
    def device(self):
        """Actual selected device, independent of the saved manifest's history."""
        return self._device

    @property
    def use_float16(self):
        return self._use_float16

    @property
    def float16_quantized(self):
        """Whether any stored vectors have passed through float16 storage."""
        return self._float16_quantized

    def _runtime_index(self, cpu_index):
        if self._gpu_id is None:
            return cpu_index, None
        if self.use_float16 and cpu_index.ntotal:
            # Read-only view: validate range without copying the whole CPU index.
            values = faiss.rev_swig_ptr(cpu_index.get_xb(), cpu_index.ntotal * cpu_index.d)
            _check_half_range(values, "saved index vectors")
        try:
            resources = self._gpu_resources
            if resources is None:
                resources = faiss.StandardGpuResources()
            options = faiss.GpuClonerOptions()
            options.useFloat16 = self.use_float16
            if hasattr(options, "use_cuvs"):
                options.use_cuvs = False  # Use the classic backend and its documented limits.
            gpu_index = faiss.index_cpu_to_gpu(resources, self._gpu_id, cpu_index, options)
        except RuntimeError as error:
            raise RuntimeError(f"FAISS clone to {self.device} failed: {error}") from error
        if (
            not isinstance(gpu_index, faiss.GpuIndexFlat)
            or gpu_index.metric_type != faiss.METRIC_INNER_PRODUCT
            or gpu_index.d != self.vector_sz
            or gpu_index.ntotal != cpu_index.ntotal
            or gpu_index.getDevice() != self._gpu_id
        ):
            raise ValueError("FAISS GPU clone has inconsistent type, metric, dimension, count or device")
        return gpu_index, resources

    def _cpu_snapshot(self):
        if self._gpu_id is None:
            return self.index
        try:
            cpu_index = faiss.index_gpu_to_cpu(self.index)
        except RuntimeError as error:
            raise RuntimeError(f"FAISS snapshot from {self.device} failed: {error}") from error
        # FAISS's GPU cloner returns a base IndexFlat with metric=IP, not
        # necessarily the IndexFlatIP Python subclass. Its disk format is IxFI
        # and read_index reconstructs an IndexFlatIP, preserving old artifacts.
        if (
            not isinstance(cpu_index, faiss.IndexFlat)
            or cpu_index.metric_type != faiss.METRIC_INNER_PRODUCT
            or cpu_index.d != self.vector_sz
            or cpu_index.ntotal != self.index.ntotal
        ):
            raise ValueError("FAISS GPU-to-CPU snapshot is inconsistent")
        return cpu_index

    def _check_state(self):
        expected_type = faiss.IndexFlatIP if self._gpu_id is None else getattr(faiss, "GpuIndexFlat", ())
        if (
            not isinstance(self.index, expected_type)
            or self.index.d != self.vector_sz
            or self.index.metric_type != faiss.METRIC_INNER_PRODUCT
            or self.index.ntotal != len(self.index_id_to_db_id)
        ):
            raise ValueError("FAISS index and document ID mapping are inconsistent")
        if self._gpu_id is not None and self.index.getDevice() != self._gpu_id:
            raise ValueError("FAISS GPU index is on a different device")

    def index_data(self, ids, embeddings):
        """Add a batch after validation; update IDs only after FAISS succeeds."""
        self._check_state()
        identifiers = _ids(ids)
        vectors = _vectors(embeddings, self.vector_sz, "embeddings")
        if len(identifiers) != len(vectors):
            raise ValueError("ID count must match the number of embeddings")
        if not identifiers:
            return
        if self.use_float16:
            _check_half_range(vectors, "embeddings")
        try:
            self.index.add(vectors)
        except RuntimeError as error:
            if self._gpu_id is not None:
                raise RuntimeError(f"FAISS add on {self.device} failed: {error}") from error
            raise
        self.index_id_to_db_id.extend(identifiers)
        self._float16_quantized = self.float16_quantized or self.use_float16
        self.metadata = None  # Previous serialized provenance no longer describes this index.
        logger.info("Indexed %d vectors", self.index.ntotal)

    def search_knn(self, query_vectors, top_docs, index_batch_size=2048):
        """Return one (list[str], NumPy float32 scores) pair per query.

        Scores are descending inner products; ties use FAISS's native ordering.
        Top-k is clamped to the vector count and padded -1 labels are never mapped.
        """
        self._check_state()
        top_docs = _positive_int(top_docs, "top_docs")
        index_batch_size = _positive_int(index_batch_size, "index_batch_size")
        queries = _vectors(query_vectors, self.vector_sz, "query_vectors")
        if not len(queries):
            return []
        k = min(top_docs, self.index.ntotal)
        if not k:
            return [([], np.empty(0, dtype=np.float32)) for _ in queries]
        if self._gpu_id is not None and k > GPU_MAX_K:
            raise ValueError(f"FAISS CUDA search supports effective Top-k <= {GPU_MAX_K}; select a smaller Top-k or CPU")
        if self.use_float16:
            _check_half_range(queries, "query_vectors")
        results = []
        for start in range(0, len(queries), index_batch_size):
            try:
                scores, positions = self.index.search(queries[start:start + index_batch_size], k)
            except RuntimeError as error:
                if self._gpu_id is not None:
                    raise RuntimeError(f"FAISS search on {self.device} failed: {error}") from error
                raise
            for row_scores, row_positions in zip(scores, positions):
                if np.any(row_positions >= len(self.index_id_to_db_id)) or np.any(row_positions < -1):
                    raise ValueError("FAISS returned an invalid vector position")
                valid = row_positions >= 0
                kept_scores = np.ascontiguousarray(row_scores[valid], dtype=np.float32)
                if not np.isfinite(kept_scores).all():
                    raise ValueError("FAISS returned non-finite inner-product scores")
                ids = [self.index_id_to_db_id[int(position)] for position in row_positions[valid]]
                results.append((ids, kept_scores))
        return results

    def serialize(self, dir_path, source_metadata=None):
        """Commit a new index directory, writing its manifest last.

        An interrupted directory has no valid manifest and must be rebuilt in
        another new/empty output directory. One writer per directory is supported.
        """
        self._check_state()
        identifiers = _ids(self.index_id_to_db_id)
        if source_metadata is None and self.metadata is not None:
            source_metadata = self.metadata.get("source")
        if source_metadata is not None and not isinstance(source_metadata, dict):
            raise ValueError("source_metadata must be a dictionary or None")
        source = json.loads(json.dumps(source_metadata, allow_nan=False))
        directory = Path(dir_path)
        _new_output(directory)
        # GPU-to-CPU conversion is temporary; keep the active GPU index/resources.
        cpu_index = self._cpu_snapshot()
        directory.mkdir(parents=True, exist_ok=True)
        staged_index = directory / (INDEX_FILE + ".part")
        staged_mapping = directory / (MAPPING_FILE + ".part")
        try:
            faiss.write_index(cpu_index, str(staged_index))
            with staged_index.open("ab") as stream:
                stream.flush()
                os.fsync(stream.fileno())
            with staged_mapping.open("wb") as stream:
                pickle.dump(identifiers, stream, protocol=5)
                stream.flush()
                os.fsync(stream.fileno())
            files = {
                name: {"size_bytes": staged.stat().st_size, "sha256": file_sha256(staged)}
                for name, staged in ((INDEX_FILE, staged_index), (MAPPING_FILE, staged_mapping))
            }
            staged_index.replace(directory / INDEX_FILE)
            staged_mapping.replace(directory / MAPPING_FILE)
            manifest = {
                "kind": "faiss_index",
                "format_version": FORMAT_VERSION,
                "complete": True,
                "index_type": "IndexFlatIP",
                "metric": "inner_product",
                "dimension": self.vector_sz,
                "vectors": self.index.ntotal,
                "files": files,
                "source": source,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "runtime": _versions(),
                "execution": {"device": self.device, "use_float16": self.use_float16},
                "float16_quantized": self.float16_quantized,
            }
            _write_manifest(directory / "manifest.json", manifest)
        finally:
            staged_index.unlink(missing_ok=True)
            staged_mapping.unlink(missing_ok=True)
        self.metadata = manifest
        logger.info("Saved index: %d vectors in %s", self.index.ntotal, directory)

    def deserialize_from(self, dir_path):
        """Verify and load a complete artifact, replacing state only on success.

        As with the reference mapping pickle, load only artifacts you trust.
        Checksums establish integrity, not trust in externally supplied files.
        """
        directory = Path(dir_path)
        manifest = _read_index_manifest(directory)
        if manifest["dimension"] != self.vector_sz:
            raise ValueError("saved index dimension does not match this Indexer")
        for name, entry in manifest["files"].items():
            path = directory / name
            if not path.is_file() or path.stat().st_size != entry["size_bytes"] or file_sha256(path) != entry["sha256"]:
                raise ValueError(f"{path}: index file is missing or has a size/SHA-256 mismatch")
        try:
            loaded_index = faiss.read_index(str(directory / INDEX_FILE))
            if (
                not isinstance(loaded_index, faiss.IndexFlatIP)
                or loaded_index.metric_type != faiss.METRIC_INNER_PRODUCT
                or loaded_index.d != self.vector_sz
                or loaded_index.ntotal != manifest["vectors"]
            ):
                raise ValueError("saved FAISS type, metric, dimension or vector count does not match manifest")
            with (directory / MAPPING_FILE).open("rb") as stream:
                mapping = pickle.load(stream)
                if stream.read(1):
                    raise ValueError("unexpected bytes after mapping pickle")
            if not isinstance(mapping, list):
                raise ValueError("saved document ID mapping must be a list")
            identifiers = _ids(mapping)
            if len(identifiers) != loaded_index.ntotal:
                raise ValueError("saved document ID count does not match FAISS vector count")
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ImportError, AttributeError, TypeError, ValueError) as error:
            raise ValueError(f"{directory}: cannot load index payloads: {error}") from error
        runtime_index, resources = self._runtime_index(loaded_index)
        quantized = manifest.get("float16_quantized", False) or (self.use_float16 and bool(loaded_index.ntotal))
        # Drop the old GPU index before replacing its resource reference.
        self.index = runtime_index
        self._gpu_resources = resources
        self.index_id_to_db_id = identifiers
        self.metadata = manifest
        self._float16_quantized = quantized
        logger.info("Loaded index: %d vectors", self.index.ntotal)


def build_index(
    embeddings_dir, output_dir, indexing_batch_size=100000, *, device="cpu", use_float16=False,
    layout="flat", passages=None, shard_size=100000, resume=False, memory_budget_mb=None,
) -> Indexer | Path:
    """Build a CPU/CUDA Flat index from completed embeddings, without models.

    Flat returns an in-memory Indexer. Sharded returns the manifest Path and
    requires a SQLite passage store; only this layout supports build resume.
    """
    if layout == "sharded":
        if use_float16:
            raise ValueError("full-corpus shards use float32 only")
        if passages is None:
            raise ValueError("sharded build requires a SQLite passage store")
        from .shards import build_sharded_index
        return build_sharded_index(embeddings_dir, output_dir, passages, shard_size=shard_size,
                                   indexing_batch_size=indexing_batch_size, device=device, resume=resume,
                                   memory_budget_mb=memory_budget_mb)
    if layout != "flat" or resume:
        raise ValueError("layout must be flat/sharded; build resume requires sharded layout")
    indexing_batch_size = _positive_int(indexing_batch_size, "indexing_batch_size")
    directory = Path(output_dir)
    _new_output(directory)
    source_dir = Path(embeddings_dir)
    source_manifest_path = source_dir / "manifest.json"
    source_manifest = _read_embedding_manifest(source_dir)
    if not source_manifest["complete"]:
        raise ValueError("embedding generation is incomplete; resume it before building an index")
    source_hash = file_sha256(source_manifest_path)
    dimension = source_manifest["config"]["dimension"]
    expected = source_manifest["total_passages"]
    indexer = Indexer(dimension, device=device, use_float16=use_float16)
    bytes_per_value = 2 if use_float16 else 4
    logger.info(
        "Building Flat IP on %s (%s): %d vectors, dimension %d, approximately %.1f MB of vector %s plus IDs/scratch",
        indexer.device, "float16" if use_float16 else "float32", expected, dimension,
        expected * dimension * bytes_per_value / 1_000_000, "RAM" if indexer.device == "cpu" else "VRAM",
    )
    if indexer.device != "cpu":
        logger.info("GPU serialization also needs approximately %.1f MB for its float32 CPU snapshot", expected * dimension * 4 / 1_000_000)
    with closing(iter_embeddings(source_dir)) as batches:
        for ids, vectors in batches:
            for start in range(0, len(ids), indexing_batch_size):
                indexer.index_data(ids[start:start + indexing_batch_size], vectors[start:start + indexing_batch_size])
            del ids, vectors
    if indexer.index.ntotal != expected or len(indexer.index_id_to_db_id) != expected:
        raise ValueError("built vector/ID count does not match the embedding manifest")
    if file_sha256(source_manifest_path) != source_hash:
        raise ValueError("embedding manifest changed during index build")
    indexer.serialize(directory, source_metadata={
        "embedding_manifest_path": str(source_manifest_path.resolve()),
        "embedding_manifest_sha256": source_hash,
        "embedding_manifest": source_manifest,
    })
    return indexer

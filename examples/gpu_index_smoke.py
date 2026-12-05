"""Check real single-GPU FAISS FP32/FP16, precision history, and CPU disk I/O.

Run in a compatible Linux/Colab FAISS GPU environment. This is a correctness
smoke test, not a performance benchmark. It fails when GPU support is absent.
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile


def run_smoke(device="cuda:0") -> dict:
    if not isinstance(device, str) or not device.startswith("cuda"):
        raise ValueError("GPU smoke test requires a CUDA device")
    from rag_pipeline.retrieval import Indexer
    import faiss
    import numpy as np

    dimension, count, query_count, k = 32, 128, 4, 5
    gpu = Indexer(dimension, device=device)  # Fail before allocating data if GPU APIs are unavailable.
    rng = np.random.default_rng(42)
    vectors = rng.normal(0, 0.01, (count, dimension)).astype(np.float32)
    queries = rng.normal(0, 0.01, (query_count, dimension)).astype(np.float32)
    # A dominant coordinate separates scores, avoiding ambiguous near-tied IDs.
    vectors[:, 0] = 0.12345 + np.arange(count, dtype=np.float32) * 0.25
    queries[:, 0] = 1 + np.arange(query_count, dtype=np.float32) * 0.01
    ids = [f"passage-{i:04d}" for i in range(count)]
    checks = []

    def compare(actual, expected, half):
        max_error = 0.0
        for (actual_ids, scores), (expected_ids, reference_scores) in zip(actual, expected):
            if actual_ids != expected_ids:
                raise AssertionError("GPU/CPU document ranking mismatch on separated scores")
            np.testing.assert_allclose(
                scores, reference_scores,
                rtol=1e-2 if half else 1e-4, atol=1e-2 if half else 1e-5,
            )
            if scores.dtype != np.float32 or not np.isfinite(scores).all():
                raise AssertionError("GPU scores must be finite float32")
            max_error = max(max_error, float(np.max(np.abs(scores - reference_scores))))
        return max_error

    with tempfile.TemporaryDirectory(prefix="rag-gpu-smoke-") as temporary:
        root = Path(temporary)
        for half in (False, True):
            if half:
                gpu = Indexer(dimension, device=device, use_float16=True)
            stored_vectors = vectors.astype(np.float16).astype(np.float32) if half else vectors
            reference_queries = queries.astype(np.float16).astype(np.float32) if half else queries
            reference = Indexer(dimension)
            reference.index_data(ids, stored_vectors)
            expected = reference.search_knn(reference_queries, k)
            gpu.index_data(ids[:73], vectors[:73])
            gpu.index_data(ids[73:], vectors[73:])
            actual = gpu.search_knn(queries, k, index_batch_size=2)
            error = compare(actual, expected, half)

            directory = root / ("float16" if half else "float32")
            gpu.serialize(directory, source_metadata={"smoke_seed": 42})
            compare(gpu.search_knn(queries, k), expected, half)

            cpu = Indexer(dimension)
            cpu.deserialize_from(directory)
            if cpu.index_id_to_db_id != ids or cpu.index.ntotal != count:
                raise AssertionError("save/load lost document IDs or vector count")
            np.testing.assert_array_equal(cpu.index.reconstruct_n(0, count), stored_vectors)
            if cpu.float16_quantized != half or cpu.metadata["execution"]["use_float16"] != half:
                raise AssertionError("precision history was not preserved")

            reloaded_gpu = Indexer(dimension, device=device, use_float16=half)
            reloaded_gpu.deserialize_from(directory)
            compare(reloaded_gpu.search_knn(queries, k), expected, half)
            del reloaded_gpu

            # Also cover loading an existing CPU artifact onto GPU (including
            # promotion of half-rounded vectors to GPU float32, not restoration).
            cpu_directory = root / ("cpu-from-half" if half else "cpu-full")
            cpu.serialize(cpu_directory)
            promoted = Indexer(dimension, device=device)
            promoted.deserialize_from(cpu_directory)
            compare(promoted.search_knn(queries, k), cpu.search_knn(queries, k), False)
            if promoted.float16_quantized != half:
                raise AssertionError("GPU float32 lost the persisted half-precision history")
            del promoted

            checks.append({
                "use_float16": half,
                "float16_quantized": gpu.float16_quantized,
                "max_abs_score_error": error,
                "cpu_disk_round_trip": True,
                "gpu_reload": True,
                "cpu_to_gpu_reload": True,
            })
            del gpu
    return {
        "status": "passed",
        "faiss_version": faiss.__version__,
        "device": device,
        "gpu_count": faiss.get_num_gpus(),
        "dimension": dimension,
        "vectors": count,
        "checks": checks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify real FAISS GPU correctness; no model dependencies")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    try:
        result = run_smoke(args.device)
    except (ValueError, RuntimeError, ImportError, AssertionError) as error:
        print(f"GPU smoke test failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

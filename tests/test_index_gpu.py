"""CUDA control-flow tests on CPU, plus explicitly optional real-GPU tests.

The test double rounds half vectors/queries and uses real CPU FAISS for scores.
It does not demonstrate GPU performance or substitute for the GPU smoke script.
"""

from contextlib import contextmanager, redirect_stdout
import gc
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref


HAS_INDEX = all(importlib.util.find_spec(name) is not None for name in ("numpy", "faiss"))
HAS_GPU = False
if HAS_INDEX:
    import faiss
    import numpy as np

    from rag_pipeline.retrieval import Indexer, build_index
    import rag_pipeline.retrieval.index as index_module

    try:
        HAS_GPU = hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0
    except RuntimeError:
        pass


@contextmanager
def fake_gpu_backend():
    state = {"resources": [], "clones": []}

    class Resources:
        def __init__(self):
            state["resources"].append(weakref.ref(self))

    class Options:
        useFloat16 = False
        use_cuvs = True

    class GpuFlat:
        def __init__(self, resources, device, cpu_index, use_half):
            self._resources = weakref.ref(resources)
            self._device = device
            self._half = use_half
            self.cpu = faiss.IndexFlatIP(cpu_index.d)
            if cpu_index.ntotal:
                self.add(cpu_index.reconstruct_n(0, cpu_index.ntotal))

        @property
        def d(self):
            return self.cpu.d

        @property
        def metric_type(self):
            return self.cpu.metric_type

        @property
        def ntotal(self):
            return self.cpu.ntotal

        def getDevice(self):
            return self._device

        def add(self, vectors):
            assert self._resources() is not None, "GPU resources were released"
            if self._half:
                vectors = vectors.astype(np.float16).astype(np.float32)
            self.cpu.add(vectors)

        def search(self, queries, k):
            assert self._resources() is not None, "GPU resources were released"
            if self._half:
                queries = queries.astype(np.float16).astype(np.float32)
            return self.cpu.search(queries, k)

    class GpuPQ(GpuFlat):
        def __init__(self, resources, device, cpu_index, use_half):
            self._resources = weakref.ref(resources)
            self._device = device
            self._half = use_half  # Lookup precision only, never round input vectors.
            self.cpu = faiss.clone_index(cpu_index)

        @property
        def is_trained(self):
            return self.cpu.is_trained

        @property
        def nprobe(self):
            return self.cpu.nprobe

        @nprobe.setter
        def nprobe(self, value):
            self.cpu.nprobe = value

        def getNumLists(self):
            return self.cpu.nlist

        def getNumSubQuantizers(self):
            return self.cpu.pq.M

        def getBitsPerCode(self):
            return self.cpu.pq.nbits

        def add_with_ids(self, vectors, ids):
            assert self._resources() is not None, "GPU resources were released"
            self.cpu.add_with_ids(vectors, ids)

        def search(self, queries, k):
            assert self._resources() is not None, "GPU resources were released"
            return self.cpu.search(queries, k)

    def to_gpu(resources, device, cpu_index, options):
        state["clones"].append((device, options.useFloat16, options.use_cuvs))
        cls = GpuPQ if isinstance(cpu_index, faiss.IndexIVFPQ) else GpuFlat
        return cls(resources, device, cpu_index, options.useFloat16)

    def to_cpu(index):
        if isinstance(index, GpuPQ):
            return faiss.clone_index(index.cpu)
        # Match upstream GPU cloner behavior: a base IndexFlat, with IP metric.
        snapshot = faiss.IndexFlat(index.d, faiss.METRIC_INNER_PRODUCT)
        if index.ntotal:
            snapshot.add(index.cpu.reconstruct_n(0, index.ntotal))
        return snapshot

    with patch.multiple(
        faiss, create=True, StandardGpuResources=Resources, GpuClonerOptions=Options,
        GpuIndexFlat=GpuFlat, GpuIndexIVFPQ=GpuPQ, index_cpu_to_gpu=to_gpu, index_gpu_to_cpu=to_cpu,
        get_num_gpus=lambda: 2,
    ):
        yield state


@unittest.skipUnless(HAS_INDEX, 'install ".[index]" to test GPU control flow')
class GpuControlFlowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.vectors = np.array([[1.23456, 0.1, -0.3], [-0.55, 2.34567, 1.1], [0.25, -0.1, 3.12345]], dtype=np.float32)
        self.queries = np.array([[1.1, 0.2, -0.4], [-0.1, 0.3, 1.2]], dtype=np.float32)
        self.ids = ["001", "002", "003"]

    def assert_results_match(self, actual, reference):
        self.assertEqual(len(actual), len(reference))
        for (ids, scores), (expected_ids, expected_scores) in zip(actual, reference):
            self.assertEqual(ids, expected_ids)
            np.testing.assert_allclose(scores, expected_scores, rtol=1e-5, atol=1e-6)
            self.assertEqual(scores.dtype, np.float32)

    def test_device_validation_and_missing_capabilities(self):
        for device in (None, "gpu", "cuda:-1", "cuda:one", "cpu:0", 0):
            with self.subTest(device=device), self.assertRaises(ValueError):
                Indexer(3, device=device)
        with self.assertRaisesRegex(ValueError, "only for CUDA"):
            Indexer(3, use_float16=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            Indexer(3, use_float16="yes")
        with patch.object(faiss, "StandardGpuResources", None, create=True):
            with self.assertRaisesRegex(RuntimeError, "GPU-enabled FAISS"):
                Indexer(3, device="cuda")
        with fake_gpu_backend():
            with self.assertRaisesRegex(ValueError, "unavailable"):
                Indexer(3, device="cuda:2")
            with patch.object(faiss, "get_num_gpus", return_value=0):
                with self.assertRaisesRegex(ValueError, "reports 0"):
                    Indexer(3, device="cuda:0")

    def test_resources_stay_alive_and_device_is_canonical(self):
        with fake_gpu_backend() as state:
            indexer = Indexer(3, device="cuda", use_float16=True)
            gc.collect()
            self.assertEqual(indexer.device, "cuda:0")
            self.assertTrue(indexer.use_float16)
            self.assertIsNotNone(state["resources"][0]())
            self.assertEqual(state["clones"], [(0, True, False)])
            indexer.index_data(self.ids, self.vectors)
            indexer.search_knn(self.queries, 2)
            self.assertTrue(indexer.float16_quantized)
            with self.assertRaises(AttributeError):
                indexer.device = "cpu"

    def test_pq_gpu_cpu_training_add_search_and_canonical_round_trip(self):
        # Small repeated fixture meets the 256-centroid minimum; no corpus/model IO.
        training = np.tile(self.vectors, (86, 1))[:256]
        ids = [str(i) for i in range(len(training))]
        output = self.root / "pq"
        with fake_gpu_backend() as state:
            gpu = Indexer(3, 1, device="cuda:1", use_float16=True)
            self.assertIsInstance(gpu.index, faiss.IndexPQ)
            gpu.serialize(self.root / "empty-pq")
            self.assertFalse(gpu.index.is_trained)
            self.assertEqual(state["clones"], [])
            gpu.index_data(ids, training)
            gpu.index_data(self.ids, self.vectors)
            self.assertIsInstance(gpu.index, faiss.GpuIndexIVFPQ)
            self.assertEqual(state["clones"], [(1, True, False)])
            self.assertEqual(gpu.index.getNumLists(), 1)
            self.assertEqual(gpu.index.nprobe, 1)
            self.assertFalse(gpu.float16_quantized)
            self.assertEqual(gpu.index_id_to_db_id, ids + self.ids)
            native = gpu.index
            expected = gpu.search_knn(self.queries, 2)
            gpu.serialize(output)
            self.assertIs(gpu.index, native)
            self.assertEqual(gpu.metadata["index_type"], "IndexPQ")
            self.assertEqual(gpu.metadata["execution"]["backend"], "GpuIndexIVFPQ")
            self.assertEqual(gpu.metadata["execution"]["float16_scope"], "pq_lookup_tables")
            cpu = Indexer(3)
            cpu.deserialize_from(output)
            self.assertIsInstance(cpu.index, faiss.IndexPQ)
            # Identical codes can have tied scores; compare scores, then round-trip codes.
            for (_, scores), (_, reference) in zip(cpu.search_knn(self.queries, 2), expected):
                np.testing.assert_allclose(scores, reference, atol=1e-6)
            loaded = Indexer(3, device="cuda:0")
            loaded.deserialize_from(output)
            self.assertEqual((loaded.n_subquantizers, loaded.n_bits), (1, 8))
            loaded.serialize(self.root / "reloaded")
            round_trip = faiss.read_index(str(self.root / "reloaded" / "index.faiss"))
            np.testing.assert_array_equal(faiss.vector_to_array(round_trip.codes), faiss.vector_to_array(cpu.index.codes))
            np.testing.assert_array_equal(faiss.vector_to_array(round_trip.pq.centroids), faiss.vector_to_array(cpu.index.pq.centroids))
            self.assertEqual(loaded.index_id_to_db_id, ids + self.ids)

    def test_pq_gpu_rejects_unsupported_bits_and_preserves_state_on_clone_failure(self):
        with fake_gpu_backend():
            with self.assertRaisesRegex(ValueError, "n_bits=8"):
                Indexer(3, 1, 1, device="cuda")
            with patch.object(faiss, "GpuIndexIVFPQ", None):
                with self.assertRaisesRegex(RuntimeError, "GPU-enabled FAISS"):
                    Indexer(3, 1, device="cuda")
            cpu = Indexer(3, 1, 1)
            cpu.index_data(self.ids, self.vectors)
            cpu.serialize(self.root / "bits1")
            gpu = Indexer(3, device="cuda")
            previous = gpu.index
            with self.assertRaisesRegex(ValueError, "n_bits=8"):
                gpu.deserialize_from(self.root / "bits1")
            self.assertIs(gpu.index, previous)
            self.assertEqual(gpu.n_subquantizers, 0)
            pending = Indexer(3, 1, device="cuda")
            training = np.tile(self.vectors, (86, 1))[:256]
            with patch.object(faiss, "index_cpu_to_gpu", side_effect=RuntimeError("unsupported PQ configuration")):
                with self.assertRaisesRegex(RuntimeError, "unsupported PQ configuration"):
                    pending.index_data([str(i) for i in range(256)], training)
            self.assertFalse(pending.index.is_trained)
            self.assertEqual(pending.index_id_to_db_id, [])
            self.assertEqual(pending.search_knn(self.queries, 1)[0][0], [])

    def test_gpu_float32_add_search_and_cpu_snapshot(self):
        reference = Indexer(3)
        reference.index_data(self.ids, self.vectors)
        with fake_gpu_backend():
            indexer = Indexer(3, device="cuda:1")
            indexer.index_data(self.ids[:2], self.vectors[:2])
            indexer.index_data(self.ids[2:], self.vectors[2:])
            self.assert_results_match(indexer.search_knn(self.queries, 5, 1), reference.search_knn(self.queries, 5))
            native = indexer.index
            output = self.root / "gpu32"
            indexer.serialize(output)
            self.assertIs(indexer.index, native)
            self.assertEqual(indexer.device, "cuda:1")
            self.assertFalse(indexer.float16_quantized)
            loaded = Indexer(3)
            loaded.deserialize_from(output)
            self.assertIsInstance(loaded.index, faiss.IndexFlatIP)
            self.assert_results_match(loaded.search_knn(self.queries, 5), reference.search_knn(self.queries, 5))
            self.assertEqual(loaded.metadata["execution"], {"device": "cuda:1", "use_float16": False})

    def test_float16_rounding_is_persisted_and_cannot_be_undone(self):
        rounded = self.vectors.astype(np.float16).astype(np.float32)
        rounded_queries = self.queries.astype(np.float16).astype(np.float32)
        reference = Indexer(3)
        reference.index_data(self.ids, rounded)
        with fake_gpu_backend():
            gpu = Indexer(3, device="cuda:0", use_float16=True)
            gpu.index_data(self.ids, self.vectors)
            self.assert_results_match(gpu.search_knn(self.queries, 3), reference.search_knn(rounded_queries, 3))
            gpu.serialize(self.root / "half", source_metadata={"origin": "full-precision embeddings"})
            cpu = Indexer(3)
            cpu.deserialize_from(self.root / "half")
            np.testing.assert_array_equal(cpu.index.reconstruct_n(0, 3), rounded)
            self.assertFalse(np.array_equal(cpu.index.reconstruct_n(0, 3), self.vectors))
            self.assertFalse(cpu.use_float16)
            self.assertTrue(cpu.float16_quantized)
            cpu.serialize(self.root / "cpu-again")
            saved = json.loads((self.root / "cpu-again" / "manifest.json").read_text())
            self.assertTrue(saved["float16_quantized"])
            self.assertEqual(saved["execution"]["device"], "cpu")
            self.assertEqual(saved["source"], {"origin": "full-precision embeddings"})
            gpu32 = Indexer(3, device="cuda:1")
            gpu32.deserialize_from(self.root / "cpu-again")
            self.assertTrue(gpu32.float16_quantized)
            self.assert_results_match(gpu32.search_knn(self.queries, 3), cpu.search_knn(self.queries, 3))
            cpu.index_data(["new-full-precision"], self.vectors[:1])
            self.assertTrue(cpu.float16_quantized)
            self.assertIsNone(cpu.metadata)

    def test_old_cpu_artifact_loads_on_both_gpu_precisions(self):
        cpu = Indexer(3)
        cpu.index_data(self.ids, self.vectors)
        directory = self.root / "old-cpu"
        cpu.serialize(directory)
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest.pop("execution")
        manifest.pop("float16_quantized")
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with fake_gpu_backend() as state:
            for half in (False, True):
                with self.subTest(half=half):
                    gpu = Indexer(3, device="cuda", use_float16=half)
                    resources = gpu._gpu_resources
                    gpu.deserialize_from(directory)
                    self.assertIs(gpu._gpu_resources, resources)
                    self.assertEqual(gpu.use_float16, half)
                    self.assertEqual(gpu.float16_quantized, half)
                    # Saved metadata remains a snapshot, not the active runtime config.
                    self.assertNotIn("execution", gpu.metadata)
            self.assertEqual(len(state["resources"]), 2)

    def test_failed_clone_load_preserves_existing_gpu_state(self):
        cpu = Indexer(3)
        cpu.index_data(self.ids, self.vectors)
        cpu.serialize(self.root / "source")
        with fake_gpu_backend():
            gpu = Indexer(3, device="cuda")
            gpu.index_data(["keep"], self.vectors[:1])
            original = gpu.index
            resources = gpu._gpu_resources
            with patch.object(faiss, "index_cpu_to_gpu", side_effect=RuntimeError("cudaMalloc failure")):
                with self.assertRaisesRegex(RuntimeError, "clone to cuda:0"):
                    gpu.deserialize_from(self.root / "source")
            self.assertIs(gpu.index, original)
            self.assertIs(gpu._gpu_resources, resources)
            self.assertEqual(gpu.index_id_to_db_id, ["keep"])
            self.assertFalse(gpu.float16_quantized)

    def test_gpu_errors_do_not_switch_to_cpu_or_half(self):
        with fake_gpu_backend():
            gpu = Indexer(3, device="cuda")
            original = gpu.index
            with patch.object(gpu.index, "add", side_effect=RuntimeError("out of memory")):
                with self.assertRaisesRegex(RuntimeError, "add on cuda:0"):
                    gpu.index_data(self.ids, self.vectors)
            self.assertEqual(gpu.index_id_to_db_id, [])
            gpu.index_data(self.ids, self.vectors)
            with patch.object(gpu.index, "search", side_effect=RuntimeError("search failure")):
                with self.assertRaisesRegex(RuntimeError, "search on cuda:0"):
                    gpu.search_knn(self.queries, 2)
            with patch.object(faiss, "index_gpu_to_cpu", side_effect=RuntimeError("snapshot failure")):
                with self.assertRaisesRegex(RuntimeError, "snapshot from cuda:0"):
                    gpu.serialize(self.root / "failed")
            self.assertFalse((self.root / "failed").exists())
            self.assertIs(gpu.index, original)
            self.assertFalse(gpu.use_float16)

    def test_half_overflow_is_rejected_before_add_search_and_clone(self):
        too_large = np.array([[70000, 0, 0]], dtype=np.float32)
        cpu = Indexer(3)
        cpu.index_data(["too-large"], too_large)
        cpu.serialize(self.root / "large")
        with fake_gpu_backend():
            gpu = Indexer(3, device="cuda", use_float16=True)
            with self.assertRaisesRegex(ValueError, "finite float16"):
                gpu.index_data(["overflow"], too_large)
            self.assertEqual(gpu.index_id_to_db_id, [])
            gpu.index_data(self.ids, self.vectors)
            original = gpu.index
            with self.assertRaisesRegex(ValueError, "finite float16"):
                gpu.search_knn(too_large, 1)
            with self.assertRaisesRegex(ValueError, "finite float16"):
                gpu.deserialize_from(self.root / "large")
            self.assertIs(gpu.index, original)

    def test_gpu_empty_inputs_and_effective_top_k_limit(self):
        with fake_gpu_backend():
            gpu = Indexer(3, device="cuda", use_float16=True)
            gpu.index_data([], np.empty((0, 3)))
            self.assertFalse(gpu.float16_quantized)
            self.assertEqual(gpu.search_knn(self.queries, 5)[0][0], [])
            gpu.index_data(self.ids, self.vectors)
            self.assertEqual(len(gpu.search_knn(self.queries, 100000)[0][0]), 3)
            count = 2050
            gpu.index_data([f"new-{i}" for i in range(count)], np.ones((count, 3), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "2048"):
                gpu.search_knn(self.queries, 2049)
            self.assertEqual(gpu.search_knn(np.empty((0, 3)), 2049), [])

    def test_gpu_build_and_cli_options(self):
        from tests.test_index import IndexTests
        from build_index import main

        fixture = IndexTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        source = fixture.make_embeddings()
        with fake_gpu_backend():
            gpu = build_index(source, self.root / "build", indexing_batch_size=2, device="cuda:1", use_float16=True)
            self.assertEqual(gpu.device, "cuda:1")
            self.assertTrue(gpu.float16_quantized)
            self.assertEqual(gpu.index_id_to_db_id, fixture.ids)
            self.assertEqual(gpu.metadata["source"]["embedding_manifest"]["config"]["dimension"], 3)
            with redirect_stdout(io.StringIO()) as output, patch("rag_pipeline.cli.build_index.logging.basicConfig"):
                result = main([
                    "--embeddings_dir", str(source), "--output_dir", str(self.root / "cli"),
                    "--device", "cuda:0", "--use_float16", "--indexing_batch_size", "2",
                ])
            self.assertEqual(result, 0)
            self.assertEqual(Path(output.getvalue().strip()).resolve(), (self.root / "cli" / "manifest.json").resolve())
            saved = json.loads((self.root / "cli" / "manifest.json").read_text())
            self.assertEqual(saved["execution"], {"device": "cuda:0", "use_float16": True})

    def test_smoke_script_flow_with_gpu_double(self):
        from examples.gpu_index_smoke import run_smoke

        with fake_gpu_backend():
            result = run_smoke("cuda:0")
        self.assertEqual(result["status"], "passed")
        self.assertEqual([check["use_float16"] for check in result["checks"]], [False, True])
        self.assertTrue(all(check["gpu_reload"] for check in result["checks"]))

    @unittest.skipIf(HAS_GPU, "this check targets environments without a real GPU")
    def test_smoke_script_fails_clearly_without_gpu(self):
        script = Path(__file__).resolve().parents[1] / "examples" / "gpu_index_smoke.py"
        result = subprocess.run(
            [sys.executable, str(script)], cwd=self.root,
            capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("GPU smoke test failed", result.stderr)
        self.assertNotIn('"status": "passed"', result.stdout)

    def test_invalid_precision_metadata_is_rejected(self):
        cpu = Indexer(3)
        cpu.index_data(self.ids, self.vectors)
        directory = self.root / "metadata"
        cpu.serialize(directory)
        path = directory / "manifest.json"
        original = json.loads(path.read_text())
        for fields in (
            {"float16_quantized": "yes"},
            {"execution": {"device": "cpu", "use_float16": True}},
            {"execution": {"device": "cuda:-1", "use_float16": False}},
        ):
            path.write_text(json.dumps({**original, **fields}), encoding="utf-8")
            with self.assertRaises(ValueError):
                Indexer(3).deserialize_from(directory)


@unittest.skipUnless(HAS_GPU, "requires a GPU-enabled FAISS build and a CUDA device")
class RealGpuIndexTests(unittest.TestCase):
    def test_real_gpu_float32_and_float16_round_trips(self):
        from examples.gpu_index_smoke import run_smoke

        result = run_smoke("cuda:0")
        self.assertEqual(result["status"], "passed")
        self.assertEqual([check["use_float16"] for check in result["checks"]], [False, True])


if __name__ == "__main__":
    unittest.main()

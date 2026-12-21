"""CPU FAISS tests: NumPy reference scores, persistence, and bounded builds."""

from copy import deepcopy
import gc
from hashlib import sha256
import importlib.util
from itertools import islice
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref


HAS_INDEX = all(importlib.util.find_spec(name) is not None for name in ("numpy", "faiss"))
if HAS_INDEX:
    import faiss
    import numpy as np

    from rag_pipeline.retrieval import Indexer, build_index, embed_passages
    import rag_pipeline.retrieval.index as index_module


@unittest.skipUnless(HAS_INDEX, 'install ".[index]" to run FAISS tests')
class IndexTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.output = self.root / "index"
        self.vectors = np.asarray([
            [2.0, 0.0, 0.0], [-0.5, 2.0, 1.0], [0.0, 0.0, 3.0],
            [1.0, -1.0, 0.5], [2.5, 0.1, -1.0],
        ], dtype=np.float32)
        self.queries = np.asarray([[1.0, 0.2, 0.1], [0.1, 0.4, 1.0], [-0.4, 0.8, 0.2]], dtype=np.float32)
        self.ids = [f"{i:03d}" for i in range(len(self.vectors))]
        self.indexer = Indexer(3)

    def add(self):
        self.indexer.index_data(self.ids, self.vectors)

    def manifest(self):
        return json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))

    def refresh_manifest_hash(self, filename):
        manifest = self.manifest()
        path = self.output / filename
        manifest["files"][filename] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
        (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def assert_matches_numpy(self, indexer, *, k=3, batch_size=2048):
        expected = self.queries @ self.vectors.T
        order = np.argsort(-expected, axis=1)[:, :min(k, len(self.vectors))]
        results = indexer.search_knn(self.queries, top_docs=k, index_batch_size=batch_size)
        self.assertEqual(len(results), len(self.queries))
        for row, (ids, scores) in enumerate(results):
            self.assertEqual(ids, [self.ids[i] for i in order[row]])
            self.assertEqual(scores.dtype, np.float32)
            np.testing.assert_allclose(scores, expected[row, order[row]], rtol=1e-5, atol=1e-6)

    def make_embeddings(self):
        source = self.root / "corpus.jsonl"
        source.write_text("".join(json.dumps({"id": identifier, "title": "T", "text": "passage"}) + "\n" for identifier in self.ids), encoding="utf-8")
        vectors = self.vectors

        class VectorEncoder:
            dimension = 3
            metadata = {"doc_encoder": {"model_name": "test-vectors", "dimension": 3}}

            def iter_encode_corpus(self, corpus, batch_size):
                iterator = iter(corpus)
                while batch := list(islice(iterator, batch_size)):
                    ids = [document.id for document in batch]
                    yield ids, vectors[[int(identifier) for identifier in ids]]

        directory = self.root / "embeddings"
        embed_passages(VectorEncoder(), source, directory, batch_size=3, passages_per_file=2)
        return directory

    def test_scores_and_rankings_match_numpy_without_normalizing(self):
        self.add()
        self.assert_matches_numpy(self.indexer)
        norm_index = Indexer(2)
        norm_index.index_data(["long", "short"], np.array([[10, 0], [1, 1]]))
        ids, scores = norm_index.search_knn(np.array([[1, 1]]), 2)[0]
        self.assertEqual(ids, ["long", "short"])
        np.testing.assert_array_equal(scores, [10, 2])

    def test_multiple_add_batches_query_batches_and_float_conversion(self):
        self.indexer.index_data(self.ids[:2], self.vectors[:2].astype(np.float64))
        self.indexer.index_data(self.ids[2:], self.vectors[2:])
        for batch_size in (1, 2, 2048):
            with self.subTest(batch_size=batch_size):
                self.assert_matches_numpy(self.indexer, batch_size=batch_size)
        queries = self.queries.astype(np.float16)
        results = self.indexer.search_knn(queries, 3)
        expected = queries.astype(np.float32) @ self.vectors.T
        for row, (ids, scores) in enumerate(results):
            order = np.argsort(-expected[row])[:3]
            self.assertEqual(ids, [self.ids[i] for i in order])
            np.testing.assert_allclose(scores, expected[row, order], rtol=1e-5, atol=1e-6)

    def test_pq_cpu_training_batches_and_round_trip(self):
        pq = Indexer(3, 1, 1)
        self.assertFalse(pq.index.is_trained)
        with patch.object(pq.index, "train", wraps=pq.index.train) as train:
            pq.index_data([], np.empty((0, 3)))
            pq.index_data(self.ids[:3], self.vectors[:3].astype(np.float64))
            pq.index_data(self.ids[3:], self.vectors[3:])
            self.assertEqual(train.call_count, 1)
        self.assertEqual(pq.index_id_to_db_id, self.ids)
        expected_scores, positions = pq.index.search(self.queries, 5)
        for row, (ids, scores) in enumerate(pq.search_knn(self.queries, 100, 1)):
            self.assertEqual(ids, [self.ids[i] for i in positions[row]])
            np.testing.assert_allclose(scores, expected_scores[row])
        pq.serialize(self.output, {"experiment": "pq"})
        loaded = Indexer(3)
        loaded.deserialize_from(self.output)
        self.assertIsInstance(loaded.index, faiss.IndexPQ)
        self.assertEqual((loaded.n_subquantizers, loaded.n_bits), (1, 1))
        self.assertEqual(loaded.metadata["index_type"], "IndexPQ")
        self.assertEqual(loaded.metadata["source"], {"experiment": "pq"})
        self.assertEqual(loaded.metadata["execution"]["backend"], "IndexPQ")
        np.testing.assert_array_equal(faiss.vector_to_array(loaded.index.codes), faiss.vector_to_array(pq.index.codes))
        np.testing.assert_array_equal(faiss.vector_to_array(loaded.index.pq.centroids), faiss.vector_to_array(pq.index.pq.centroids))
        np.testing.assert_array_equal(loaded.index.search(self.queries, 5)[1], positions)
        # An artifact, rather than the constructor's previous algorithm, selects the type.
        self.add()
        self.indexer.serialize(self.root / "flat")
        loaded.deserialize_from(self.root / "flat")
        self.assertEqual(loaded.n_subquantizers, 0)
        self.assert_matches_numpy(loaded)

    def test_pq_ivf_adapter_preserves_codes_scores_and_internal_ids(self):
        pq = Indexer(3, 1, 1)
        pq.index_data(self.ids, self.vectors)
        native = pq.index
        ivf = index_module._pq_to_ivf(native)
        self.assertEqual((ivf.nlist, ivf.nprobe), (1, 1))
        self.assertTrue(ivf.by_residual)
        np.testing.assert_array_equal(ivf.quantizer.reconstruct(0), np.zeros(3))
        np.testing.assert_allclose(ivf.search(self.queries, 5)[0], native.search(self.queries, 5)[0], atol=1e-6)
        ids = faiss.rev_swig_ptr(ivf.invlists.get_ids(0), len(self.ids))
        codes = faiss.rev_swig_ptr(ivf.invlists.get_codes(0), len(self.ids) * ivf.code_size).reshape(len(self.ids), ivf.code_size)
        ids[:] = ids[::-1].copy()
        codes[:] = codes[::-1].copy()
        restored = index_module._ivf_to_pq(ivf)
        np.testing.assert_array_equal(faiss.vector_to_array(restored.codes), faiss.vector_to_array(native.codes))
        np.testing.assert_array_equal(faiss.vector_to_array(restored.pq.centroids), faiss.vector_to_array(native.pq.centroids))
        np.testing.assert_array_equal(restored.search(self.queries, 5)[1], native.search(self.queries, 5)[1])
        ids[0] = ids[1]
        with self.assertRaisesRegex(ValueError, "duplicate or missing"):
            index_module._ivf_to_pq(ivf)
        ids[0] = len(self.ids)
        with self.assertRaisesRegex(ValueError, "invalid internal IDs"):
            index_module._ivf_to_pq(ivf)

    def test_pq_invalid_config_insufficient_training_and_corrupt_manifest(self):
        for m, bits in ((-1, 8), (True, 8), (1.5, 8), (2, 8), (1, 0), (1, True), (1, 25)):
            with self.subTest(m=m, bits=bits), self.assertRaises(ValueError):
                Indexer(3, m, bits)
        pq = Indexer(3, 1)
        with self.assertRaises(RuntimeError):
            pq.index_data(self.ids, self.vectors)
        self.assertEqual(pq.index_id_to_db_id, [])
        self.assertEqual(pq.index.ntotal, 0)
        pq.serialize(self.output)
        loaded = Indexer(3)
        loaded.deserialize_from(self.output)
        self.assertFalse(loaded.index.is_trained)
        self.assertEqual(loaded.search_knn(self.queries, 1)[0][0], [])
        original = self.manifest()
        previous = loaded.index
        for fields in ({"n_bits": 1}, {"n_subquantizers": 0}, {"n_subquantizers": 2}, {"float16_quantized": True}):
            (self.output / "manifest.json").write_text(json.dumps({**original, **fields}), encoding="utf-8")
            with self.assertRaises(ValueError):
                loaded.deserialize_from(self.output)
            self.assertIs(loaded.index, previous)

    def test_pq_build_cli_provenance_and_unsupported_layouts(self):
        from build_index import main
        from contextlib import redirect_stdout
        import io

        directory = self.make_embeddings()
        with redirect_stdout(io.StringIO()), patch("rag_pipeline.cli.build_index.logging.basicConfig"):
            result = main(["--embeddings_dir", str(directory), "--output_dir", str(self.output),
                           "--n_subquantizers", "1", "--n_bits", "1", "--indexing_batch_size", "2"])
        self.assertEqual(result, 0)
        loaded = Indexer(3)
        loaded.deserialize_from(self.output)
        self.assertEqual(loaded.index_id_to_db_id, self.ids)
        self.assertEqual(loaded.metadata["source"]["embedding_manifest"]["total_passages"], 5)
        for kwargs in ({"layout": "sharded"}, {"resume": True}):
            with self.assertRaises(ValueError):
                build_index(directory, self.root / "invalid", n_subquantizers=1, **kwargs)
        self.assertFalse((self.root / "invalid").exists())

    def test_noncontiguous_numeric_inputs(self):
        storage = np.zeros((len(self.vectors), 6), dtype=np.float64)
        storage[:, ::2] = self.vectors
        self.indexer.index_data(self.ids, storage[:, ::2])
        self.assert_matches_numpy(self.indexer)

    def test_preserves_string_integer_and_duplicate_ids(self):
        self.indexer.index_data(["0001", np.int64(7), "0001"], np.eye(3, dtype=np.float32))
        self.assertEqual(self.indexer.index_id_to_db_id, ["0001", "7", "0001"])
        results = self.indexer.search_knn(np.array([[1, 2, 3]]), 3)
        self.assertEqual(results[0][0], ["0001", "7", "0001"])
        np.testing.assert_array_equal(results[0][1], [3, 2, 1])

    def test_empty_batches_indexes_queries_and_excessive_top_k(self):
        self.indexer.index_data([], np.empty((0, 3)))
        self.assertEqual(self.indexer.index.ntotal, 0)
        for ids, scores in self.indexer.search_knn(self.queries, 10):
            self.assertEqual(ids, [])
            self.assertEqual(scores.shape, (0,))
            self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(self.indexer.search_knn(np.empty((0, 3)), 10), [])
        self.add()
        self.assert_matches_numpy(self.indexer, k=100)
        self.assertEqual(self.indexer.search_knn(np.empty((0, 3)), 10), [])

    def test_padded_negative_one_label_is_never_mapped_to_last_document(self):
        self.add()
        with patch.object(self.indexer.index, "search", return_value=(
            np.asarray([[1.0, -np.inf]], dtype=np.float32), np.asarray([[0, -1]], dtype=np.int64),
        )):
            ids, scores = self.indexer.search_knn(self.queries[:1], 2)[0]
        self.assertEqual(ids, ["000"])
        np.testing.assert_array_equal(scores, [1.0])

    def test_invalid_add_inputs_leave_state_unchanged(self):
        self.add()
        previous_ids = list(self.indexer.index_id_to_db_id)
        invalid = [
            (["x"], np.ones((1, 2))),
            (["x"], np.ones((2, 3))),
            (["x"], np.ones(3)),
            (["x"], np.full((1, 3), np.nan)),
            (["x"], np.full((1, 3), np.inf)),
            (["x"], np.full((1, 3), 1e100)),
            (["x"], np.full((1, 3), "1")),
            (["x"], np.ones((1, 3), dtype=complex)),
            (["x"], np.ones((1, 3), dtype=object)),
            ([True], np.ones((1, 3))),
            ([1.5], np.ones((1, 3))),
            ([" "], np.ones((1, 3))),
            ("id", np.ones((1, 3))),
        ]
        for ids, vectors in invalid:
            with self.subTest(ids=ids, shape=np.shape(vectors)), self.assertRaises(ValueError):
                self.indexer.index_data(ids, vectors)
            self.assertEqual(self.indexer.index.ntotal, 5)
            self.assertEqual(self.indexer.index_id_to_db_id, previous_ids)
        self.assert_matches_numpy(self.indexer)

    def test_faiss_add_failure_does_not_append_mapping(self):
        with patch.object(self.indexer.index, "add", side_effect=RuntimeError("injected add failure")):
            with self.assertRaises(RuntimeError):
                self.indexer.index_data(self.ids, self.vectors)
        self.assertEqual(self.indexer.index_id_to_db_id, [])
        self.assertEqual(self.indexer.index.ntotal, 0)

    def test_invalid_dimensions_and_search_arguments(self):
        for dimension in (0, -1, True, 1.5):
            with self.subTest(dimension=dimension), self.assertRaises(ValueError):
                Indexer(dimension)
        self.add()
        for kwargs in ({"top_docs": 0}, {"top_docs": True}, {"top_docs": 1.5}, {"top_docs": 1, "index_batch_size": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.indexer.search_knn(self.queries, **kwargs)
        for query in (np.ones((1, 2)), np.ones(3), np.full((1, 3), np.nan), np.full((1, 3), "x")):
            with self.subTest(shape=query.shape), self.assertRaises(ValueError):
                self.indexer.search_knn(query, 3)

    def test_inconsistent_public_mapping_is_detected(self):
        self.indexer.index.add(self.vectors)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.indexer.search_knn(self.queries, 1)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.indexer.serialize(self.output)

    def test_round_trip_metadata_and_reference_mapping_format(self):
        self.add()
        source = {"experiment": "example", "nested": {"revision": "abc"}}
        self.indexer.serialize(self.output, source_metadata=source)
        manifest = self.manifest()
        self.assertEqual(manifest["dimension"], 3)
        self.assertEqual(manifest["vectors"], 5)
        self.assertEqual(manifest["metric"], "inner_product")
        self.assertEqual(manifest["index_type"], "IndexFlatIP")
        self.assertEqual(manifest["source"], source)
        self.assertIn("faiss", manifest["runtime"])
        self.assertTrue(manifest["created_at_utc"].endswith("+00:00"))
        with (self.output / "index_meta.faiss").open("rb") as stream:
            self.assertEqual(pickle.load(stream), self.ids)
        self.assertIsInstance(faiss.read_index(str(self.output / "index.faiss")), faiss.IndexFlatIP)
        loaded = Indexer(3)
        loaded.deserialize_from(self.output)
        self.assertEqual(loaded.metadata, manifest)
        self.assert_matches_numpy(loaded)
        self.assertEqual(list(self.output.glob("*.part")), [])

    def test_empty_index_serialization(self):
        self.indexer.serialize(self.output)
        loaded = Indexer(3)
        loaded.deserialize_from(self.output)
        self.assertEqual(loaded.index.ntotal, 0)
        self.assertEqual(loaded.index_id_to_db_id, [])

    def test_missing_or_changed_payload_fails_before_state_replacement(self):
        self.add()
        self.indexer.serialize(self.output)
        loaded = Indexer(3)
        loaded.index_data(["keep"], np.ones((1, 3)))
        previous_index = loaded.index
        for name in ("index.faiss", "index_meta.faiss"):
            path = self.output / name
            original = path.read_bytes()
            path.write_bytes(b"x" * len(original))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "SHA-256"):
                loaded.deserialize_from(self.output)
            self.assertIs(loaded.index, previous_index)
            self.assertEqual(loaded.index_id_to_db_id, ["keep"])
            path.unlink()
            with self.assertRaises(ValueError):
                loaded.deserialize_from(self.output)
            path.write_bytes(original)

    def test_wrong_native_type_dimension_count_and_mapping_are_rejected(self):
        self.add()
        self.indexer.serialize(self.output)
        original_index = (self.output / "index.faiss").read_bytes()
        original_mapping = (self.output / "index_meta.faiss").read_bytes()
        original_manifest = self.manifest()
        bad_indices = [faiss.IndexFlatL2(3), faiss.IndexFlatIP(4), faiss.IndexFlatIP(3)]
        for native in bad_indices:
            faiss.write_index(native, str(self.output / "index.faiss"))
            self.refresh_manifest_hash("index.faiss")
            with self.assertRaises(ValueError):
                Indexer(3).deserialize_from(self.output)
        (self.output / "index.faiss").write_bytes(original_index)
        (self.output / "manifest.json").write_text(json.dumps(original_manifest), encoding="utf-8")
        for payload in (["too-short"], {"not": "a list"}, [None] * 5):
            (self.output / "index_meta.faiss").write_bytes(pickle.dumps(payload, protocol=5))
            self.refresh_manifest_hash("index_meta.faiss")
            with self.assertRaises(ValueError):
                Indexer(3).deserialize_from(self.output)
        (self.output / "index_meta.faiss").write_bytes(original_mapping)
        (self.output / "manifest.json").write_text(json.dumps(original_manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "dimension"):
            Indexer(4).deserialize_from(self.output)

    def test_corrupt_native_bytes_with_updated_hash_are_rejected(self):
        self.add()
        self.indexer.serialize(self.output)
        (self.output / "index.faiss").write_bytes(b"invalid FAISS index")
        self.refresh_manifest_hash("index.faiss")
        with self.assertRaises(ValueError):
            Indexer(3).deserialize_from(self.output)

    def test_manifest_validation(self):
        self.add()
        self.indexer.serialize(self.output)
        original = self.manifest()
        for name, value in (("complete", False), ("format_version", 999), ("vectors", -1), ("metric", "l2"), ("index_type", "IndexPQ"), ("dimension", 0)):
            manifest = deepcopy(original)
            manifest[name] = value
            (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.subTest(name=name), self.assertRaises(ValueError):
                Indexer(3).deserialize_from(self.output)

    def test_output_is_not_overwritten(self):
        self.add()
        self.indexer.serialize(self.output)
        before = (self.output / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.indexer.serialize(self.output)
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)
        with self.assertRaises(ValueError):
            self.indexer.serialize(self.root / "bad-source", source_metadata={"value": float("nan")})
        self.assertFalse((self.root / "bad-source").exists())

    def test_interrupt_before_manifest_never_looks_complete(self):
        self.add()
        with patch.object(index_module, "_write_manifest", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.indexer.serialize(self.output)
        self.assertTrue((self.output / "index.faiss").exists())
        self.assertTrue((self.output / "index_meta.faiss").exists())
        self.assertFalse((self.output / "manifest.json").exists())
        with self.assertRaises(ValueError):
            Indexer(3).deserialize_from(self.output)
        with self.assertRaises(FileExistsError):
            self.indexer.serialize(self.output)

    def test_interrupt_during_payload_write_does_not_commit(self):
        self.add()

        def interrupted(payload, stream, **kwargs):
            stream.write(b"unfinished mapping")
            raise KeyboardInterrupt

        with patch.object(index_module.pickle, "dump", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.indexer.serialize(self.output)
        self.assertFalse((self.output / "manifest.json").exists())
        self.assertEqual(list(self.output.glob("*.part")), [])

    def test_build_from_multiple_embedding_files_with_source_provenance(self):
        directory = self.make_embeddings()
        built = build_index(directory, self.output, indexing_batch_size=1)
        self.assertEqual(built.index_id_to_db_id, self.ids)
        self.assert_matches_numpy(built)
        source = self.manifest()["source"]
        self.assertEqual(source["embedding_manifest_sha256"], sha256((directory / "manifest.json").read_bytes()).hexdigest())
        self.assertEqual(source["embedding_manifest"]["total_passages"], 5)
        self.assertEqual(source["embedding_manifest"]["encoder"]["doc_encoder"]["model_name"], "test-vectors")
        loaded = Indexer(3)
        loaded.deserialize_from(self.output)
        self.assert_matches_numpy(loaded)

    def test_build_releases_each_input_file_before_reading_next(self):
        directory = self.make_embeddings()
        references = []

        def batches(_directory):
            for start in range(0, len(self.ids), 2):
                gc.collect()
                self.assertTrue(all(reference() is None for reference in references))
                vectors = self.vectors[start:start + 2].copy()
                references.append(weakref.ref(vectors))
                yield self.ids[start:start + 2], vectors
                del vectors

        with patch.object(index_module, "iter_embeddings", side_effect=batches):
            built = build_index(directory, self.output, indexing_batch_size=1)
        self.assert_matches_numpy(built)

    def test_build_refuses_incomplete_corrupt_or_mismatched_embedding_artifacts(self):
        directory = self.make_embeddings()
        path = directory / "manifest.json"
        original = path.read_bytes()
        manifest = json.loads(original)
        manifest["complete"] = False
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            build_index(directory, self.output)
        self.assertFalse(self.output.exists())
        path.write_bytes(original)
        with patch.object(index_module, "iter_embeddings", return_value=(item for item in ())):
            with self.assertRaises(ValueError):
                build_index(directory, self.output)
        self.assertFalse(self.output.exists())
        (directory / "passages_00000.pkl").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            build_index(directory, self.output)
        self.assertFalse(self.output.exists())

    def test_build_cli_from_another_directory_and_no_model_imports(self):
        directory = self.make_embeddings()
        script = Path(__file__).resolve().parents[1] / "build_index.py"
        code = """
import runpy, sys
class NoModels:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'transformers'}:
            raise AssertionError('index operation imported ' + fullname)
sys.meta_path.insert(0, NoModels())
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name='__main__')
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, str(script), "--embeddings_dir", str(directory),
             "--output_dir", str(self.output), "--indexing_batch_size", "1"],
            cwd=self.root, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(result.stdout.strip()).resolve(), (self.output / "manifest.json").resolve())
        self.assertIn("dimension 3", result.stderr)
        self.assertIn("Indexed 5 vectors", result.stderr)
        loaded = Indexer(3)
        loaded.deserialize_from(self.output)
        self.assert_matches_numpy(loaded)


if __name__ == "__main__":
    unittest.main()

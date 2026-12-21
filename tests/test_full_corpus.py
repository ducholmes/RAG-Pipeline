"""Disk corpus/shards, exact search equivalence, and transactional recovery."""

from contextlib import closing, contextmanager
from copy import deepcopy
import importlib.util
import gzip
from itertools import islice
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rag_pipeline.data import SQLitePassageStore, build_passage_store, verify_passage_store
import rag_pipeline.data.passage_store as stores

HAS_INDEX = all(importlib.util.find_spec(name) for name in ("numpy", "faiss"))
if HAS_INDEX:
    import faiss
    import numpy as np
    from rag_pipeline.retrieval import DenseRetriever, ShardedIndex, build_index, embed_passages, retrieve_to_file
    import rag_pipeline.retrieval.shards as shards


class StoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source, self.store_path = self.root / "corpus.jsonl", self.root / "passages.sqlite"
        self.source.write_text("".join(json.dumps({"id": f"{i:03d}", "title": "Tiêu đề", "text": f"passage {i}"}, ensure_ascii=False) + "\n" for i in range(11)), encoding="utf-8")

    def build_store(self):
        return build_passage_store(self.source, self.store_path, batch_size=2)

    def test_lookup_seek_duplicates_missing_and_bounded_sql_parameters(self):
        self.build_store()
        with SQLitePassageStore(self.store_path, cache_mb=1) as store:
            self.assertEqual(len(store), 11)
            self.assertEqual([d.id for d in store.get_many(["010", "000", "010"])], ["010", "000", "010"])
            self.assertEqual([d.id for d in store.get_rows(iter([10, 0]))], ["010", "000"])
            self.assertEqual(len(store.get_rows([0] * 2000)), 2000)
            self.assertEqual([d.id for d in store.iter_documents(start_row=8, stop_row=10, batch_size=1)], ["008", "009"])
            self.assertEqual(store["000"].title, "Tiêu đề")
            with self.assertRaises(KeyError):
                store.get_rows([11])
            with self.assertRaises(ValueError):
                store.get_rows([-1])
        self.assertEqual(verify_passage_store(self.store_path)["rows"], 11)

    def test_build_resume_commits_only_complete_batches_and_recovers_manifest(self):
        original = stores._insert_batch
        calls = 0
        def insert(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("interrupted")
            return original(*args)
        with patch.object(stores, "_insert_batch", side_effect=insert), self.assertRaises(RuntimeError):
            self.build_store()
        self.assertFalse(self.store_path.exists())
        with closing(sqlite3.connect(str(self.store_path) + ".part")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM passages").fetchone()[0], 2)
        build_passage_store(self.source, self.store_path, batch_size=3, resume=True)
        self.store_path.with_name(self.store_path.name + ".manifest.json").unlink()
        build_passage_store(self.source, self.store_path, resume=True)
        self.assertEqual(verify_passage_store(self.store_path)["rows"], 11)

    def test_duplicate_ids_never_complete_and_source_change_rejects_resume(self):
        with self.source.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"id": "000", "text": "duplicate"}) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.build_store()
        self.assertFalse(self.store_path.exists())
        with self.source.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "same source"):
            build_passage_store(self.source, self.store_path, resume=True)

    def test_gzip_resume_after_worker_exits_with_an_uncommitted_transaction(self):
        source = self.root / "corpus.jsonl.gz"
        with gzip.open(source, "wb") as stream:
            stream.write(self.source.read_bytes())
        # First batch commits; the process dies while writing the second.
        script = """
import os
import sys
import rag_pipeline.data.passage_store as stores
original = stores._insert_batch
def insert(connection, state, batch):
    if state['rows']:
        connection.execute('INSERT INTO passages VALUES (?,?,?,?)', batch[0])
        stores._save_state(connection, {**state, 'rows': state['rows'] + 1})
        os._exit(87)
    return original(connection, state, batch)
stores._insert_batch = insert
stores.build_passage_store(sys.argv[1], sys.argv[2], batch_size=2)
"""
        worker = subprocess.run(
            [sys.executable, "-c", script, str(source), str(self.store_path)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(worker.returncode, 87, worker.stderr)
        self.assertFalse(self.store_path.exists())
        self.assertTrue(Path(str(self.store_path) + ".part").exists())
        build_passage_store(source, self.store_path, batch_size=3, resume=True)
        self.assertEqual(verify_passage_store(self.store_path)["rows"], 11)
        with SQLitePassageStore(self.store_path) as store:
            self.assertEqual(list(store), [f"{i:03d}" for i in range(11)])

    def test_changed_database_rejected_and_relocated_identical_database_refreshes(self):
        self.build_store()
        import os
        stat = self.store_path.stat()
        os.utime(self.store_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10000000))
        with self.assertRaisesRegex(ValueError, "verify-store"):
            SQLitePassageStore(self.store_path, strict_mtime=True)
        verify_passage_store(self.store_path, refresh=True)
        with SQLitePassageStore(self.store_path) as store:
            self.assertEqual(len(store), 11)
        with closing(sqlite3.connect(self.store_path)) as db:
            with db:
                db.execute("UPDATE passages SET text='modified' WHERE row_idx=0")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_passage_store(self.store_path, refresh=True)

    def test_fast_open_accepts_mtime_drift_without_scanning_or_rewriting_manifest(self):
        self.build_store()
        manifest = self.store_path.with_name(self.store_path.name + ".manifest.json")
        original = manifest.read_bytes()
        import os
        stat = self.store_path.stat()
        os.utime(self.store_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10000000))
        with patch.object(stores, "file_info", side_effect=AssertionError("full checksum scan")), \
             patch.object(stores, "_id_hash", side_effect=AssertionError("full ID scan")):
            with SQLitePassageStore(self.store_path) as store:
                self.assertEqual(len(store), 11)
                self.assertEqual(store["010"].text, "passage 10")
                identity = store.identity
        self.assertEqual(manifest.read_bytes(), original)
        verify_passage_store(self.store_path, refresh=True)
        with SQLitePassageStore(self.store_path) as store:
            self.assertEqual(store.identity, identity)

    def test_fast_open_rejects_incomplete_wrong_size_and_wrong_store_identity(self):
        self.build_store()
        manifest = self.store_path.with_name(self.store_path.name + ".manifest.json")
        original = json.loads(manifest.read_text())
        for override, message in (
            ({"complete": False}, "incomplete"),
            ({"database": {**original["database"], "size_bytes": 1}}, "size changed"),
            ({"store_id": "another-store"}, "metadata disagrees"),
            ({"rows": 12}, "metadata disagrees"),
        ):
            manifest.write_text(json.dumps({**original, **override}))
            with self.assertRaisesRegex(ValueError, message):
                SQLitePassageStore(self.store_path)
        manifest.write_text(json.dumps(original))


class VectorEncoder:
    dimension = 4
    def __init__(self, fail_after=None, device="cpu"):
        self.fail_after, self.ids, self.queries = fail_after, [], []
        identity = {"dtype": "float32", "device": device, "model_name": "fixture", "dimension": 4}
        self.metadata = {"query_encoder": deepcopy(identity), "doc_encoder": identity}

    def vector(self, identifier):
        return np.random.default_rng(int(identifier)).normal(size=4).astype(np.float32)

    def iter_encode_corpus(self, corpus, batch_size):
        corpus = iter(corpus)
        count = 0
        while batch := list(islice(corpus, batch_size)):
            if count == self.fail_after:
                raise RuntimeError("inference interrupted")
            self.ids.extend(d.id for d in batch)
            yield [d.id for d in batch], np.stack([self.vector(d.id) for d in batch])
            count += 1

    def encode_queries(self, questions, batch_size):
        self.queries.extend(questions)
        return np.stack([self.vector(q) for q in questions])


@unittest.skipUnless(HAS_INDEX, "requires index extra")
class ShardTests(StoreTests):
    def prepare(self):
        self.build_store()
        self.embeddings, self.index_path = self.root / "embeddings", self.root / "index"
        embed_passages(VectorEncoder(), self.store_path, self.embeddings, batch_size=2, passages_per_file=4)

    def build(self, **kwargs):
        return build_index(self.embeddings, self.index_path, layout="sharded", passages=self.store_path, shard_size=3, indexing_batch_size=2, **kwargs)

    def retriever(self):
        store = SQLitePassageStore(self.store_path, cache_mb=1)
        self.addCleanup(store.close)
        index = ShardedIndex(self.index_path, store)
        return DenseRetriever(VectorEncoder(), index, store)

    def questions(self):
        path = self.root / "questions.jsonl"
        path.write_text("".join(json.dumps({"id": str(i), "question": str(i + 20), "answers": ["passage"], "extra": "preserved"}) + "\n" for i in range(5)), encoding="utf-8")
        return path

    def test_embedding_resume_seeks_and_allows_batch_device_but_not_dtype_changes(self):
        self.build_store()
        output = self.root / "embeddings"
        with self.assertRaises(RuntimeError):
            embed_passages(VectorEncoder(fail_after=2), self.store_path, output, batch_size=2, passages_per_file=3)
        encoder = VectorEncoder(device="cuda:0")  # Metadata only; deterministic CPU fixture.
        embed_passages(encoder, self.store_path, output, batch_size=1, passages_per_file=3, resume=True)
        self.assertEqual(encoder.ids, [f"{i:03d}" for i in range(3, 11)])
        metadata = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([s["batch_size"] for s in metadata["sessions"]], [2, 1])
        encoder.metadata["doc_encoder"]["dtype"] = "float16"
        with self.assertRaisesRegex(ValueError, "matching"):
            embed_passages(encoder, self.store_path, output, batch_size=1, passages_per_file=3, resume=True)

    def test_native_shards_exact_global_topk_last_short_shard_and_finite_api(self):
        self.prepare()
        self.build()
        metadata = shards.read_shard_manifest(self.index_path)
        self.assertEqual([s["row_count"] for s in metadata["shards"]], [3, 3, 3, 2])
        self.assertFalse(list(self.index_path.glob("*.pkl")))
        for entry in metadata["shards"]:
            self.assertIsInstance(faiss.read_index(str(self.index_path / entry["filename"])), faiss.IndexFlatIP)
        retriever = self.retriever()
        docs = retriever.retrieve(["20", "21"], top_k=7, batch_size=1)
        vectors = np.stack([retriever.encoder.vector(i) for i in range(11)])
        for question, results in zip(["20", "21"], docs):
            scores = vectors @ retriever.encoder.vector(question)
            order = np.argsort(-scores)[:7]
            self.assertEqual([d.id for d in results], [f"{i:03d}" for i in order])
            np.testing.assert_allclose([d.score for d in results], scores[order], rtol=1e-5)
        self.assertEqual(retriever.index.active_shards, 0)
        with retriever.index.load_shard(0):
            with self.assertRaisesRegex(RuntimeError, "one shard"):
                with retriever.index.load_shard(1):
                    pass

    def test_build_resume_preserves_committed_shards_and_detects_corruption(self):
        self.prepare()
        original = shards._commit_shard
        def commit(directory, manifest, execution, index):
            if len(manifest["shards"]) == 1:
                raise RuntimeError("index interrupted")
            return original(directory, manifest, execution, index)
        with patch.object(shards, "_commit_shard", side_effect=commit), self.assertRaises(RuntimeError):
            self.build()
        first = (self.index_path / "shard_00000.faiss").read_bytes()
        self.build(resume=True)
        self.assertEqual((self.index_path / "shard_00000.faiss").read_bytes(), first)
        with (self.index_path / "shard_00000.faiss").open("ab") as stream:
            stream.write(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.build(resume=True)

    def test_shard_first_workspace_matches_finite_search_and_completed_resume(self):
        self.prepare()
        self.build()
        retriever, source, output = self.retriever(), self.questions(), self.root / "retrieved.jsonl"
        with patch.object(retriever.index, "load_shard", wraps=retriever.index.load_shard) as loader:
            retrieve_to_file(retriever, source, output, top_k=7, batch_size=2)
        self.assertEqual(loader.call_count, 4)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        expected = retriever.retrieve([str(i + 20) for i in range(5)], top_k=7)
        for row, docs in zip(rows, expected):
            self.assertEqual([d["id"] for d in row["ctxs"]], [d.id for d in docs])
            self.assertEqual(row["extra"], "preserved")
        before = output.read_bytes()
        retrieve_to_file(retriever, source, output, top_k=7, batch_size=2, resume=True)
        self.assertEqual(before, output.read_bytes())
        with self.assertRaises(FileExistsError):
            retrieve_to_file(retriever, source, output, top_k=6, batch_size=2, resume=True)

    def test_workspace_rolls_back_whole_interrupted_shard_and_skips_encoded_queries(self):
        self.prepare()
        self.build()
        retriever, source, output = self.retriever(), self.questions(), self.root / "retrieved.jsonl"
        original = retriever.index.load_shard
        @contextmanager
        def load(number):
            with original(number) as handle:
                if number == 1:
                    native = handle.index
                    calls = 0
                    class Failing:
                        def search(self, *args):
                            nonlocal calls
                            calls += 1
                            if calls == 2:
                                raise RuntimeError("search interrupted")
                            return native.search(*args)
                    handle.index = Failing()
                yield handle
        with patch.object(retriever.index, "load_shard", side_effect=load), self.assertRaises(RuntimeError):
            retrieve_to_file(retriever, source, output, top_k=5, batch_size=2)
        self.assertFalse(output.exists())
        with closing(sqlite3.connect(output.with_name(output.name + ".work") / "workspace.sqlite")) as db:
            state = json.loads(db.execute("SELECT value FROM metadata").fetchone()[0])
            self.assertEqual(state["next_shard"], 1)
            self.assertEqual(state["encoded"], 5)
            for blob, in db.execute("SELECT rows FROM candidates"):
                self.assertTrue((np.frombuffer(blob, dtype=np.int64) < 3).all())
        retriever.encoder.queries.clear()
        with patch.object(retriever.index, "load_shard", wraps=original) as loader:
            retrieve_to_file(retriever, source, output, top_k=5, batch_size=2, resume=True)
        self.assertEqual([call.args[0] for call in loader.call_args_list], [1, 2, 3])
        self.assertEqual(retriever.encoder.queries, [])
        self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 5)

    def test_guards_identity_and_float32_only(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "float32"):
            self.build(use_float16=True)
        with self.assertRaisesRegex(ValueError, "memory budget"):
            self.build(memory_budget_mb=.00001)
        from types import SimpleNamespace
        with patch("rag_pipeline._resources.shutil.disk_usage", return_value=SimpleNamespace(free=0)), self.assertRaisesRegex(OSError, "disk space"):
            self.build()
        self.build(resume=True)
        retriever = self.retriever()
        with self.assertRaisesRegex(ValueError, "memory budget"):
            retrieve_to_file(retriever, self.questions(), self.root / "out.jsonl", memory_budget_mb=.00001)
        other = self.root / "other.sqlite"
        build_passage_store(self.source, other)
        with SQLitePassageStore(other) as store, self.assertRaisesRegex(ValueError, "identities differ"):
            ShardedIndex(self.index_path, store)

    def test_query_encoding_and_final_export_interruptions_resume(self):
        self.prepare()
        self.build()
        retriever, source, output = self.retriever(), self.questions(), self.root / "retrieved.jsonl"
        encode = retriever.encoder.encode_queries
        calls = 0
        def fail_encoding(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("query encoding interrupted")
            return encode(*args, **kwargs)
        with patch.object(retriever.encoder, "encode_queries", side_effect=fail_encoding), self.assertRaises(RuntimeError):
            retrieve_to_file(retriever, source, output, top_k=5, batch_size=2)
        self.assertEqual(retriever.encoder.queries, ["20", "21"])
        import rag_pipeline.retrieval.sharded_retrieval as workspace
        def fail_export(path, value):
            raise RuntimeError("export interrupted")
        with patch.object(workspace, "write_json", side_effect=fail_export), self.assertRaises(RuntimeError):
            retrieve_to_file(retriever, source, output, top_k=5, batch_size=2, resume=True)
        self.assertEqual(retriever.encoder.queries, ["20", "21", "22", "23", "24"])
        # Simulate a process death between output and final manifest promotion.
        output.write_text("uncommitted export", encoding="utf-8")
        output.with_name(output.name + ".part").write_bytes(b"incomplete")
        with patch.object(retriever.index, "load_shard", side_effect=AssertionError("search must be skipped")):
            retrieve_to_file(retriever, source, output, top_k=5, batch_size=2, resume=True)
        self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 5)

    def test_gpu_shards_clone_float32_and_reload_cpu_with_mock_backend(self):
        from tests.test_index_gpu import fake_gpu_backend
        self.prepare()
        with fake_gpu_backend() as state:
            self.build(device="cuda:1")
            with SQLitePassageStore(self.store_path) as store:
                index = ShardedIndex(self.index_path, store, device="cuda:1")
                actual = index.search_knn(np.stack([VectorEncoder().vector(20)]), 5)
                self.assertEqual(index.active_shards, 0)
            self.assertTrue(state["clones"])
            self.assertTrue(all(device == 1 and half is False and cuvs is False for device, half, cuvs in state["clones"]))
        expected = self.retriever().index.search_knn(np.stack([VectorEncoder().vector(20)]), 5)
        self.assertEqual(actual[0][0], expected[0][0])
        np.testing.assert_allclose(actual[0][1], expected[0][1])

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "transformers")), "requires model extras")
    def test_real_tiny_models_sharded_cli_pipeline_from_other_directory(self):
        import os
        import subprocess
        import sys
        from tests.test_encoder import EncoderTests
        from tests.test_reader import save_tiny_reader
        from rag_pipeline.retrieval import DenseEncoderModel, load_retriever
        fixture = EncoderTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        encoder_path, reader_path = self.root / "encoder", self.root / "reader"
        fixture.model.save_pretrained(encoder_path)
        fixture.tokenizer.save_pretrained(encoder_path)
        save_tiny_reader(reader_path)
        model, tokenizer, _ = load_retriever(encoder_path, device="cpu")
        model.eval()
        encoder = DenseEncoderModel(model, doc_encoder=model, tokenizer=tokenizer, max_length=16)
        self.build_store()
        self.embeddings, self.index_path = self.root / "embeddings", self.root / "index"
        embed_passages(encoder, self.store_path, self.embeddings, batch_size=2, passages_per_file=4)
        root = Path(__file__).resolve().parents[1]
        environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        def command(script, *args):
            result = subprocess.run([sys.executable, "-B", str(root / script), *map(str, args)], cwd=self.root,
                                    capture_output=True, text=True, timeout=90, env=environment, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stderr)
            return result
        command("build_index.py", "--embeddings_dir", self.embeddings, "--output_dir", self.index_path,
                "--layout", "sharded", "--passages", self.store_path, "--shard_size", 3)
        output = self.root / "retrieved.jsonl"
        args = ["--passages", self.store_path, "--index_dir", self.index_path, "--questions", self.questions(),
                "--output", output, "--top_k", 2, "--resume"]
        command("retrieve.py", *args)
        command("retrieve.py", *args)
        args = ["--input", output, "--output_dir", self.root / "run", "--reader_model", reader_path,
                "--max_new_tokens", 3, "--top_k", 2, "--local_files_only", "--resume"]
        result = command("run_rag.py", *args)
        self.assertEqual(json.loads(result.stdout)["examples"], 5)
        self.assertEqual(json.loads(command("run_rag.py", *args).stdout), json.loads(result.stdout))


if __name__ == "__main__":
    unittest.main()

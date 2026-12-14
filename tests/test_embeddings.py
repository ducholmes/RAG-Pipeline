"""Embedding persistence/resume tests, using NumPy and deterministic encoders."""

from copy import deepcopy
import gzip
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
from unittest.mock import Mock, patch


HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_MODELS = HAS_NUMPY and all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))
if HAS_NUMPY:
    import numpy as np

    from rag_pipeline.retrieval import EmbeddingError, embed_passages, iter_embeddings
    import rag_pipeline.retrieval.embeddings as storage


class FakeEncoder:
    dimension = 4

    def __init__(self, fail_after_batches=None):
        self.metadata = {
            "doc_encoder": {"model_name": "deterministic-test", "dimension": 4, "dtype": "float32"},
            "max_length": 512,
        }
        self.encoded_ids = []
        self.fail_after_batches = fail_after_batches

    def iter_encode_corpus(self, corpus, batch_size):
        iterator = iter(corpus)
        batches = 0
        while batch := list(islice(iterator, batch_size)):
            if batches == self.fail_after_batches:
                raise RuntimeError("simulated inference interruption")
            ids = [document.id for document in batch]
            vectors = np.asarray([
                [len(document.text), sum(map(ord, document.text)) % 97, len(document.title), 1.0]
                for document in batch
            ], dtype=np.float32)
            self.encoded_ids.extend(ids)
            yield ids, vectors
            batches += 1

    def encode_corpus(self, corpus, batch_size):
        batches = [vectors for _, vectors in self.iter_encode_corpus(corpus, batch_size)]
        return np.concatenate(batches) if batches else np.empty((0, self.dimension), dtype=np.float32)


@unittest.skipUnless(HAS_NUMPY, "install the retrieval extra to test embedding storage")
class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.write_corpus(8)
        self.output = self.root / "embeddings"

    def write_corpus(self, count, *, compressed=False):
        data = "".join(json.dumps({"id": f"{i:03d}", "title": "Title", "text": f"passage {i}"}) + "\n" for i in range(count))
        path = self.root / ("corpus.jsonl.gz" if compressed else "corpus.jsonl")
        path.write_bytes(gzip.compress(data.encode("utf-8")) if compressed else data.encode("utf-8"))
        return path

    def manifest(self, output=None):
        return json.loads(((output or self.output) / "manifest.json").read_text(encoding="utf-8"))

    def generate(self, encoder=None, **kwargs):
        return embed_passages(encoder or FakeEncoder(), self.source, self.output, batch_size=3, passages_per_file=2, **kwargs)

    def flatten(self, output=None, **kwargs):
        pairs = list(iter_embeddings(output or self.output, **kwargs))
        return [identifier for ids, _ in pairs for identifier in ids], np.concatenate([vectors for _, vectors in pairs])

    def replace_payload(self, payload):
        manifest = self.manifest()
        entry = manifest["files"][0]
        path = self.output / entry["filename"]
        path.write_bytes(pickle.dumps(payload, protocol=5))
        entry["size_bytes"] = path.stat().st_size
        entry["sha256"] = sha256(path.read_bytes()).hexdigest()
        (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_round_trip_and_manifest(self):
        encoder = FakeEncoder()
        path = self.generate(encoder)
        self.assertEqual(path, self.output / "manifest.json")
        ids, vectors = self.flatten()
        self.assertEqual(ids, [f"{i:03d}" for i in range(8)])
        self.assertEqual(vectors.dtype, np.float32)
        self.assertEqual(vectors.shape, (8, 4))
        manifest = self.manifest()
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["total_passages"], 8)
        self.assertEqual(manifest["encoder"], encoder.metadata)
        self.assertEqual(manifest["source"]["sha256"], sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(manifest["config"]["batch_size"], 3)
        self.assertEqual(manifest["config"]["passages_per_file"], 2)
        self.assertEqual([entry["filename"] for entry in manifest["files"]], [f"passages_{i:05d}.pkl" for i in range(4)])
        self.assertEqual([entry["passages"] for entry in manifest["files"]], [2, 2, 2, 2])
        self.assertTrue(manifest["created_at_utc"].endswith("+00:00"))
        self.assertIn("numpy", manifest["runtime"])
        self.assertEqual(list(self.output.glob("*.part")), [])
        for entry in manifest["files"]:
            payload_path = self.output / entry["filename"]
            self.assertEqual(entry["sha256"], sha256(payload_path.read_bytes()).hexdigest())
            # The payload can also be read by the reference pickle.load flow.
            with payload_path.open("rb") as stream:
                payload_ids, payload_vectors = pickle.load(stream)
            self.assertEqual(payload_ids, ids[:2])
            np.testing.assert_array_equal(payload_vectors, vectors[:2])
            break
        group = Mock()
        group.get_rank.return_value = 0
        group.get_world_size.return_value = 2
        distributed_output = self.root / "distributed"
        with patch.object(storage, "_distributed_context", return_value=group):
            embed_passages(FakeEncoder(), self.source, distributed_output, batch_size=3, passages_per_file=2)
        actual_ids, actual_vectors = self.flatten(distributed_output)
        self.assertEqual(actual_ids, ids)
        np.testing.assert_array_equal(actual_vectors, vectors)
        commands = [call.args[0][0] for call in group.broadcast_object_list.call_args_list]
        self.assertEqual([command for command, _ in commands], ["batch", "batch", "done"])
        self.assertEqual([len(payload) for command, payload in commands if command == "batch"], [6, 2])
        manifest = self.manifest(distributed_output)
        self.assertEqual(manifest["config"]["world_size"], 2)
        self.assertEqual(manifest["sessions"][0]["batch_size"], 3)
        self.assertEqual(manifest["sessions"][0]["world_size"], 2)
        before = (distributed_output / "manifest.json").read_bytes()
        with patch.object(storage, "_distributed_context", return_value=group):
            embed_passages(FakeEncoder(), self.source, distributed_output, batch_size=3, passages_per_file=2, resume=True)
        self.assertEqual((distributed_output / "manifest.json").read_bytes(), before)
        group.get_world_size.return_value = 3
        with patch.object(storage, "_distributed_context", return_value=group), self.assertRaisesRegex(EmbeddingError, "matching"):
            embed_passages(FakeEncoder(), self.source, distributed_output, batch_size=3, passages_per_file=2, resume=True)
        self.assertEqual((distributed_output / "manifest.json").read_bytes(), before)

    def test_boundaries_partial_file_limit_and_short_source(self):
        for file_size, limit, expected in ((5, 7, [5, 2]), (1, None, [1] * 8), (20, 99, [8]), (10, 1, [1])):
            output = self.root / f"boundary-{file_size}"
            with self.subTest(file_size=file_size):
                embed_passages(FakeEncoder(), self.source, output, batch_size=3, passages_per_file=file_size, limit=limit)
                self.assertEqual([entry["passages"] for entry in self.manifest(output)["files"]], expected)
                ids, _ = self.flatten(output)
                self.assertEqual(ids, [f"{i:03d}" for i in range(sum(expected))])

    def test_stream_commits_before_consuming_the_full_corpus(self):
        self.source = self.write_corpus(100)
        encoder = FakeEncoder()
        committed = []
        original = storage._commit_file

        def commit(directory, manifest, ids, vectors):
            committed.append((len(encoder.encoded_ids), vectors.shape))
            return original(directory, manifest, ids, vectors)

        with patch.object(storage, "_commit_file", side_effect=commit):
            embed_passages(encoder, self.source, self.output, batch_size=3, passages_per_file=7)
        self.assertEqual(committed[0], (9, (7, 4)))
        self.assertTrue(all(shape[0] <= 7 for _, shape in committed))
        self.assertEqual(self.manifest()["total_passages"], 100)

    def test_resume_discards_uncommitted_batch_tail_without_duplicates(self):
        interrupted = FakeEncoder(fail_after_batches=1)
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            self.generate(interrupted)
        self.assertEqual(self.manifest()["total_passages"], 2)
        with self.assertRaisesRegex(EmbeddingError, "incomplete"):
            list(iter_embeddings(self.output))
        ids, _ = self.flatten(allow_incomplete=True)
        self.assertEqual(ids, ["000", "001"])
        resumed = FakeEncoder()
        self.generate(resumed, resume=True)
        self.assertEqual(resumed.encoded_ids, [f"{i:03d}" for i in range(2, 8)])
        reference = self.root / "reference"
        embed_passages(FakeEncoder(), self.source, reference, batch_size=3, passages_per_file=2)
        ids, vectors = self.flatten()
        reference_ids, reference_vectors = self.flatten(reference)
        self.assertEqual(ids, reference_ids)
        np.testing.assert_array_equal(vectors, reference_vectors)

    def test_interrupt_during_payload_write_ignores_stale_part(self):
        def broken_dump(payload, stream, **kwargs):
            stream.write(b"incomplete pickle")
            raise KeyboardInterrupt

        with patch.object(storage.pickle, "dump", side_effect=broken_dump):
            with self.assertRaises(KeyboardInterrupt):
                self.generate()
        self.assertEqual(self.manifest()["files"], [])
        (self.output / "passages_00000.pkl.part").write_bytes(b"stale partial from killed notebook")
        self.generate(resume=True)
        self.assertEqual(self.manifest()["total_passages"], 8)
        self.assertFalse((self.output / "passages_00000.pkl.part").exists())
        group = Mock()
        group.get_rank.return_value = 0
        group.get_world_size.return_value = 2
        with patch.object(storage, "_distributed_context", return_value=group), patch.object(storage.pickle, "dump", side_effect=broken_dump), self.assertRaises(KeyboardInterrupt):
            embed_passages(FakeEncoder(), self.source, self.root / "failed-distributed", batch_size=3, passages_per_file=2)
        command, payload = group.broadcast_object_list.call_args.args[0][0]
        self.assertEqual(command, "error")
        self.assertIn("KeyboardInterrupt", payload)
        self.assertFalse(self.manifest(self.root / "failed-distributed")["complete"])

    def test_interrupt_after_payload_rename_before_manifest_commit(self):
        write = storage._write_manifest

        def interrupt(path, manifest):
            if manifest["files"]:
                raise KeyboardInterrupt
            return write(path, manifest)

        with patch.object(storage, "_write_manifest", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.generate()
        self.assertEqual(self.manifest()["files"], [])
        self.assertTrue((self.output / "passages_00000.pkl").exists())
        self.assertEqual(list(iter_embeddings(self.output, allow_incomplete=True)), [])
        self.generate(resume=True)
        self.assertEqual(self.flatten()[0], [f"{i:03d}" for i in range(8)])

    def test_interrupt_after_manifest_commit_skips_saved_passages(self):
        write = storage._write_manifest

        def interrupt(path, manifest):
            write(path, manifest)
            if manifest["files"]:
                raise KeyboardInterrupt

        with patch.object(storage, "_write_manifest", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.generate()
        self.assertEqual(self.manifest()["total_passages"], 2)
        encoder = FakeEncoder()
        self.generate(encoder, resume=True)
        self.assertEqual(encoder.encoded_ids[0], "002")
        self.assertEqual(self.manifest()["total_passages"], 8)

    def test_partial_final_file_can_resume_completion_without_inference(self):
        self.source = self.write_corpus(7)
        write = storage._write_manifest

        def interrupt(path, manifest):
            if manifest["complete"]:
                raise KeyboardInterrupt
            write(path, manifest)

        with patch.object(storage, "_write_manifest", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.generate()
        self.assertEqual(self.manifest()["total_passages"], 7)
        self.assertFalse(self.manifest()["complete"])
        self.assertEqual(self.manifest()["files"][-1]["passages"], 1)
        encoder = FakeEncoder()
        self.generate(encoder, resume=True)
        self.assertEqual(encoder.encoded_ids, [])
        self.assertTrue(self.manifest()["complete"])

    def test_completed_resume_is_a_noop(self):
        self.generate()
        before = (self.output / "manifest.json").read_bytes()
        encoder = FakeEncoder()
        self.generate(encoder, resume=True)
        self.assertEqual(encoder.encoded_ids, [])
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)
        group = Mock()
        group.get_rank.return_value = 1
        group.get_world_size.return_value = 2
        documents = list(storage._source_documents(self.source, 1, 0, False))
        worker_output = self.root / "worker-only"
        messages = iter([("batch", documents), ("done", str(worker_output / "manifest.json"))])
        def receive(message, src):
            self.assertEqual(src, 0)
            message[0] = next(messages)
        group.broadcast_object_list.side_effect = receive
        worker = FakeEncoder()
        with patch.object(storage, "_distributed_context", return_value=group), patch.object(storage, "_write_embeddings", side_effect=AssertionError("worker attempted file I/O")):
            path = embed_passages(worker, self.root / "missing-corpus", worker_output, batch_size=3)
        self.assertEqual(path, worker_output / "manifest.json")
        self.assertEqual(worker.encoded_ids, ["000"])
        self.assertFalse(worker_output.exists())
        messages = iter([("batch", documents), ("error", "writer failed")])
        with patch.object(storage, "_distributed_context", return_value=group), self.assertRaisesRegex(EmbeddingError, "writer failed") as raised:
            embed_passages(FakeEncoder(fail_after_batches=0), self.root / "missing-corpus", worker_output, batch_size=3)
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
        self.assertFalse(worker_output.exists())

    def test_resume_rejects_changed_source_config_and_runtime_before_encoding(self):
        self.generate()
        for override in ({"batch_size": 2}, {"passages_per_file": 3}, {"prefix": "changed"}, {"limit": 7}):
            encoder = FakeEncoder()
            args = {"batch_size": 3, "passages_per_file": 2, "resume": True, **override}
            with self.subTest(override=override), self.assertRaisesRegex(EmbeddingError, "matching"):
                embed_passages(encoder, self.source, self.output, **args)
            self.assertEqual(encoder.encoded_ids, [])
        changed = FakeEncoder()
        changed.metadata["max_length"] = 256
        with self.assertRaisesRegex(EmbeddingError, "matching"):
            self.generate(changed, resume=True)
        with patch.object(storage, "_runtime_versions", return_value={"numpy": "changed"}):
            with self.assertRaisesRegex(EmbeddingError, "matching"):
                self.generate(resume=True)
        self.source.write_bytes(self.source.read_bytes().replace(b"passage 0", b"changed 0"))
        with self.assertRaisesRegex(EmbeddingError, "matching"):
            self.generate(resume=True)

    def test_resume_accepts_identical_corpus_at_a_new_path(self):
        self.generate()
        copied = self.root / "copied.jsonl"
        copied.write_bytes(self.source.read_bytes())
        embed_passages(FakeEncoder(), copied, self.output, batch_size=3, passages_per_file=2, resume=True)
        self.assertTrue(self.manifest()["complete"])

    def test_missing_or_corrupt_committed_file_blocks_read_and_resume(self):
        self.generate()
        entry = self.manifest()["files"][0]
        path = self.output / entry["filename"]
        original = path.read_bytes()
        path.write_bytes(b"x" * len(original))
        with self.assertRaisesRegex(EmbeddingError, "SHA-256"):
            list(iter_embeddings(self.output))
        with self.assertRaisesRegex(EmbeddingError, "SHA-256"):
            self.generate(resume=True)
        path.unlink()
        with self.assertRaises(EmbeddingError):
            self.generate(resume=True)

    def test_loader_validates_payload_shape_ids_dtype_and_values(self):
        self.generate()
        vectors = np.ones((2, 4), dtype=np.float32)
        cases = [
            {"not": "a tuple"},
            (["000"], vectors),
            (["000", "001"], np.ones((2, 5), dtype=np.float32)),
            (["000", "001"], vectors.astype(np.float64)),
            (["000", "001"], np.full((2, 4), np.nan, dtype=np.float32)),
            (["", "001"], vectors),
            ([0, "001"], vectors),
        ]
        for payload in cases:
            with self.subTest(payload_type=type(payload).__name__):
                self.replace_payload(payload)
                with self.assertRaises(EmbeddingError):
                    list(iter_embeddings(self.output))

    def test_manifest_rejects_wrong_totals_order_and_path_escape(self):
        self.generate()
        original = self.manifest()
        cases = []
        for name, value in (("total_passages", 99), ("format_version", 99), ("complete", "yes")):
            manifest = deepcopy(original)
            manifest[name] = value
            cases.append(manifest)
        manifest = deepcopy(original)
        manifest["files"][0]["filename"] = "../outside.pkl"
        cases.append(manifest)
        manifest = deepcopy(original)
        manifest["files"].reverse()
        cases.append(manifest)
        for manifest in cases:
            (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(EmbeddingError):
                list(iter_embeddings(self.output))

    def test_empty_invalid_and_duplicate_id_corpora(self):
        source = self.write_corpus(0)
        with self.assertRaisesRegex(EmbeddingError, "no passages"):
            self.generate()
        self.assertFalse(self.manifest()["complete"])
        self.source = self.write_corpus(3)
        records = [json.loads(line) for line in self.source.read_text(encoding="utf-8").splitlines()]
        for record in records:
            record["id"] = "same-id"
        self.source.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
        duplicate_output = self.root / "duplicates"
        embed_passages(FakeEncoder(), self.source, duplicate_output, batch_size=2, passages_per_file=2)
        self.assertEqual(self.flatten(duplicate_output)[0], ["same-id"] * 3)
        broken = self.root / "broken.jsonl"
        broken.write_text('{"id":"1","text":"valid"}\nNOT JSON\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            embed_passages(FakeEncoder(), broken, self.root / "broken", batch_size=1, passages_per_file=1)
        self.assertFalse(self.manifest(self.root / "broken")["complete"])

    def test_gzip_resume_and_limit(self):
        self.source = self.write_corpus(8, compressed=True)
        with self.assertRaises(RuntimeError):
            self.generate(FakeEncoder(fail_after_batches=1), limit=7)
        resumed = FakeEncoder()
        self.generate(resumed, limit=7, resume=True)
        self.assertEqual(resumed.encoded_ids, [f"{i:03d}" for i in range(2, 7)])
        self.assertEqual(self.flatten()[0], [f"{i:03d}" for i in range(7)])

    def test_invalid_arguments_and_existing_output_are_not_overwritten(self):
        for kwargs in ({"batch_size": 0}, {"batch_size": True}, {"passages_per_file": 0}, {"limit": 0}, {"prefix": "../escape"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(EmbeddingError):
                embed_passages(FakeEncoder(), self.source, self.output, **kwargs)
        self.assertFalse(self.output.exists())
        self.generate()
        before = (self.output / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.generate()
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)
        with self.assertRaisesRegex(EmbeddingError, "manifest"):
            embed_passages(FakeEncoder(), self.source, self.root / "missing", resume=True)

    def test_only_committed_files_are_loaded(self):
        self.generate()
        (self.output / "passages_99999.pkl").write_bytes(b"uncommitted data")
        (self.output / "passages_00004.pkl.part").write_bytes(b"unfinished")
        self.assertEqual(len(self.flatten()[0]), 8)

    def test_numpy_only_reader_imports_from_other_project(self):
        self.generate()
        code = """
import sys
class NoModels:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'transformers'}:
            raise AssertionError('reader imported model dependency: ' + fullname)
sys.meta_path.insert(0, NoModels())
from rag_pipeline.retrieval import iter_embeddings
assert sum(len(ids) for ids, _ in iter_embeddings(sys.argv[1])) == 8
assert not {'torch', 'transformers'} & sys.modules.keys()
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, str(self.output)], cwd=self.root,
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(HAS_MODELS, "requires the model dependencies")
    def test_real_tiny_bert_cli_and_resume_from_external_directory(self):
        from tests.test_encoder import EncoderTests

        fixture = EncoderTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        checkpoint = self.root / "model"
        fixture.model.save_pretrained(checkpoint)
        fixture.tokenizer.save_pretrained(checkpoint)
        script = Path(__file__).resolve().parents[1] / "generate_passage_embeddings.py"
        command = [
            sys.executable, str(script), "--passages", str(self.source),
            "--output_dir", str(self.output), "--model_name_or_path", str(checkpoint),
            "--device", "cpu", "--passage_maxlength", "16",
            "--per_gpu_batch_size", "3", "--passages_per_file", "2", "--limit", "7",
        ]
        result = subprocess.run(command, cwd=self.root, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(result.stdout.strip()).resolve(), (self.output / "manifest.json").resolve())
        ids, vectors = self.flatten()
        self.assertEqual(ids, [f"{i:03d}" for i in range(7)])
        self.assertEqual(vectors.shape, (7, 12))
        self.assertIn("Saved passages_00000.pkl", result.stderr)
        before = (self.output / "manifest.json").read_bytes()
        resumed = subprocess.run(command + ["--resume"], cwd=self.root, capture_output=True, text=True, timeout=60)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn("already complete", resumed.stderr)
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()

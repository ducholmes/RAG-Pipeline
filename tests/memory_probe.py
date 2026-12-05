"""Synthetic disk-to-disk pipeline probe; no model or corpus downloads.

Run: python -m tests.memory_probe --count 200000
Requires the index extra and psutil (only for measuring process RSS).
"""

import argparse
from itertools import islice
import json
from pathlib import Path
import tempfile
import threading
import time

import numpy as np
import psutil

from rag_pipeline.data import SQLitePassageStore, build_passage_store
from rag_pipeline.retrieval import DenseRetriever, ShardedIndex, build_index, embed_passages, retrieve_to_file


class Encoder:
    dimension = 256
    metadata = {"doc_encoder": {"model_name": "memory-probe", "dtype": "float32", "device": "cpu"}}

    def iter_encode_corpus(self, corpus, batch_size):
        corpus = iter(corpus)
        while batch := list(islice(corpus, batch_size)):
            identifiers = [doc.id for doc in batch]
            numbers = np.array([int(i) for i in identifiers], dtype=np.float32)[:, None]
            yield identifiers, np.ascontiguousarray(np.sin(numbers + np.arange(self.dimension, dtype=np.float32)[None, :]))

    def encode_queries(self, questions, batch_size):
        return np.ones((len(questions), self.dimension), dtype=np.float32)


def probe(count):
    process = psutil.Process()
    peak = [process.memory_info().rss]
    stop = threading.Event()
    def sample():
        while not stop.wait(.01):
            peak[0] = max(peak[0], process.memory_info().rss)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="rag-memory-probe-") as temporary:
            root = Path(temporary)
            corpus, store_path = root / "corpus.jsonl", root / "passages.sqlite"
            with corpus.open("w", encoding="utf-8") as stream:
                for i in range(count):
                    stream.write(json.dumps({"id": str(i), "title": "Title", "text": "passage " * 32}) + "\n")
            build_passage_store(corpus, store_path, batch_size=2000)
            embed_passages(Encoder(), store_path, root / "embeddings", batch_size=128, passages_per_file=2000)
            build_index(root / "embeddings", root / "index", layout="sharded", passages=store_path, shard_size=2000)
            queries = root / "queries.jsonl"
            queries.write_text(''.join(json.dumps({"id": str(i), "question": str(i)}) + '\n' for i in range(32)), encoding="utf-8")
            with SQLitePassageStore(store_path) as store:
                index = ShardedIndex(root / "index", store)
                retrieve_to_file(DenseRetriever(Encoder(), index, store), queries, root / "retrieved.jsonl", top_k=5, batch_size=8)
                assert index.active_shards == 0
            return {"count": count, "dimension": Encoder.dimension, "shard_size": 2000,
                    "peak_rss_mib": round(peak[0] / 2**20, 2), "seconds": round(time.perf_counter() - started, 2)}
    finally:
        stop.set()
        thread.join(timeout=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    print(json.dumps(probe(parser.parse_args().count)))

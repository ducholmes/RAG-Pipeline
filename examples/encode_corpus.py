"""Encode a small corpus and query without saving embeddings or building an index.

After installation this script can be called from another project directory.
On Colab, pass --device cuda (and optionally --dtype float16).
"""

import argparse
from contextlib import closing
import json

from rag_pipeline.data import iter_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect corpus/query embedding batches")
    parser.add_argument("corpus")
    parser.add_argument("--model", default="facebook/contriever-msmarco")
    parser.add_argument("--revision")
    parser.add_argument("--cache-dir")
    parser.add_argument("--device", help="cpu, cuda, or cuda:N; default: CUDA if available")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--query", default="How do solid-state drives store data?")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    from rag_pipeline.retrieval import DenseEncoderModel, load_retriever

    model, tokenizer, _ = load_retriever(
        args.model,
        revision=args.revision,
        cache_dir=args.cache_dir,
        device=args.device,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    encoder = DenseEncoderModel(model, tokenizer=tokenizer, max_length=args.max_length)
    print(json.dumps({
        "encoder": encoder.metadata,
        "batch_size": args.batch_size,
        "corpus": args.corpus,
        "limit": args.limit,
    }, ensure_ascii=False, indent=2))
    count = 0
    with closing(iter_corpus(args.corpus, limit=args.limit)) as corpus:
        for ids, embeddings in encoder.iter_encode_corpus(corpus, batch_size=args.batch_size):
            count += len(ids)
            print(f"passages={count} ids={ids[:3]} shape={embeddings.shape} dtype={embeddings.dtype}")
    queries = encoder.encode_queries([args.query], batch_size=args.batch_size)
    repeated = encoder.encode_queries([args.query], batch_size=args.batch_size)
    import numpy as np

    if not np.isfinite(queries).all() or not np.allclose(queries, repeated, rtol=1e-5, atol=1e-6):
        raise RuntimeError("query embedding consistency check failed")
    print(f"query_shape={queries.shape} dtype={queries.dtype} repeat_consistent=True")


if __name__ == "__main__":
    main()

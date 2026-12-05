"""Build a CPU/CUDA Flat index from the existing embedding artifact directory."""

import argparse
import logging
from pathlib import Path
import sys


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a FAISS IndexFlatIP from saved passage embeddings")
    parser.add_argument("--embeddings_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--indexing_batch_size", type=_positive_int, default=100000)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N; requires a FAISS GPU build for CUDA")
    parser.add_argument("--use_float16", action="store_true", help="store vectors in float16 on GPU; independent of encoder dtype")
    parser.add_argument("--layout", choices=("flat", "sharded"), default="flat")
    parser.add_argument("--passages", help="SQLite passage store required for shards")
    parser.add_argument("--shard_size", type=_positive_int, default=100000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--memory_budget_mb", type=float)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        from rag_pipeline.retrieval import build_index

        build_index(
            args.embeddings_dir, args.output_dir, indexing_batch_size=args.indexing_batch_size,
            device=args.device, use_float16=args.use_float16,
            layout=args.layout, passages=args.passages, shard_size=args.shard_size,
            resume=args.resume, memory_budget_mb=args.memory_budget_mb,
        )
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print((Path(args.output_dir) / "manifest.json").resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

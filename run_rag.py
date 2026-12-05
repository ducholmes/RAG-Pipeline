"""Run no-compression RAG experiments; paper methods use the Python API."""

import argparse
import json
import logging
from pathlib import Path
import sys


def _positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run baseline RAG with QA metrics, tokens and latency")
    parser.add_argument("--mode", choices=("cached", "live"), default="cached")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--reader_model", required=True)
    parser.add_argument("--reader_device", default="cpu")
    parser.add_argument("--reader_dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--reader_revision")
    parser.add_argument("--prompt_template_file")
    parser.add_argument("--max_new_tokens", type=_positive_int, default=100)
    parser.add_argument("--top_k", type=_positive_int, default=20)
    parser.add_argument("--warmup_runs", type=_nonnegative_int, default=0)
    parser.add_argument("--latency_repeats", type=_positive_int, default=1)
    parser.add_argument("--limit", type=_positive_int)
    parser.add_argument("--resume", action="store_true", help="Checkpoint after each question and resume compatible runs")
    parser.add_argument("--index_dir")
    parser.add_argument("--passages")
    parser.add_argument("--encoder_device", default="cpu")
    parser.add_argument("--encoder_dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--index_device", default="cpu")
    parser.add_argument("--use_float16", action="store_true", help="FAISS CUDA half storage")
    parser.add_argument("--cache_dir")
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    retriever = None
    try:
        from rag_pipeline._artifacts import new_directory
        from rag_pipeline.pipeline import RAGPipeline, run_experiment
        from rag_pipeline.reader import QA_PROMPT_TEMPLATE, TransformersReader

        if not args.resume:
            new_directory(args.output_dir)
        if not Path(args.input).is_file():
            raise FileNotFoundError(f"{args.input}: input does not exist")
        if args.mode == "live" and (not args.index_dir or not args.passages):
            raise ValueError("live mode requires --index_dir and --passages")
        reader = TransformersReader(
            args.reader_model, device=args.reader_device, dtype=args.reader_dtype,
            revision=args.reader_revision, max_new_tokens=args.max_new_tokens,
            prompt_template=Path(args.prompt_template_file).read_text(encoding="utf-8-sig") if args.prompt_template_file else QA_PROMPT_TEMPLATE,
            cache_dir=args.cache_dir, local_files_only=args.local_files_only,
        )
        retriever = None
        if args.mode == "live":
            from rag_pipeline.retrieval import DenseRetriever
            retriever = DenseRetriever.from_index(
                args.index_dir, args.passages, encoder_device=args.encoder_device, encoder_dtype=args.encoder_dtype,
                index_device=args.index_device, use_float16=args.use_float16,
                cache_dir=args.cache_dir, local_files_only=args.local_files_only,
            )
        result = run_experiment(RAGPipeline(reader, retriever), args.input, args.output_dir,
                                mode=args.mode, top_k=args.top_k, warmup_runs=args.warmup_runs,
                                latency_repeats=args.latency_repeats, limit=args.limit, resume=args.resume)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        if retriever is not None:
            close = getattr(retriever, "close", None)
            if close is not None:
                close()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

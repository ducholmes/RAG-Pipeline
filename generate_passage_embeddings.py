"""Generate resumable Contriever-style passage embedding artifacts."""

import argparse
import logging
import sys


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="Encode a passage corpus into resumable pickle files")
    parser.add_argument("--passages", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name_or_path", default="facebook/contriever-msmarco")
    parser.add_argument("--per_gpu_batch_size", type=_positive_int, default=32, help="inference batch size on CPU or CUDA")
    parser.add_argument("--passage_maxlength", type=_positive_int, default=512)
    parser.add_argument("--passages_per_file", type=_positive_int, default=100000)
    parser.add_argument("--prefix", default="passages")
    parser.add_argument("--limit", type=_positive_int)
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--revision")
    parser.add_argument("--cache_dir")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lowercase", action="store_true")
    parser.add_argument("--normalize_text", action="store_true")
    parser.add_argument("--norm_doc", action="store_true")
    parser.add_argument("--memory_budget_mb", type=float)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        from rag_pipeline.retrieval import DenseEncoderModel, embed_passages, load_retriever

        model, tokenizer, _ = load_retriever(
            args.model_name_or_path, revision=args.revision, cache_dir=args.cache_dir,
            device=args.device, dtype=args.dtype, local_files_only=args.local_files_only,
        )
        encoder = DenseEncoderModel(
            model, tokenizer=tokenizer, max_length=args.passage_maxlength,
            lower_case=args.lowercase, normalize_text=args.normalize_text, norm_doc=args.norm_doc,
        )
        manifest = embed_passages(
            encoder, args.passages, args.output_dir, batch_size=args.per_gpu_batch_size,
            passages_per_file=args.passages_per_file, prefix=args.prefix,
            limit=args.limit, resume=args.resume,
            memory_budget_mb=args.memory_budget_mb,
        )
    except (OSError, ValueError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(manifest.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

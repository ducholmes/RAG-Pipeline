"""Download pinned HF benchmarks or import QA/retrieved artifacts."""

import argparse
import json
import sys


def _positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare QA benchmark JSONL")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download")
    download.add_argument("--dataset", choices=("nq", "triviaqa", "hotpotqa", "2wiki"), required=True)
    download.add_argument("--split", default="dev")
    download.add_argument("--output", required=True)
    download.add_argument("--revision", default="main")
    download.add_argument("--cache_dir")
    download.add_argument("--limit", type=_positive_int)
    imported = commands.add_parser("import")
    imported.add_argument("--dataset", required=True)
    imported.add_argument("--split", default="dev")
    imported.add_argument("--input", required=True)
    imported.add_argument("--output", required=True)
    imported.add_argument("--limit", type=_positive_int)
    validate = commands.add_parser("validate")
    validate.add_argument("--input", required=True)
    validate.add_argument("--require_ctxs", action="store_true")
    validate.add_argument("--top_k", type=_positive_int)
    args = parser.parse_args(argv)
    try:
        from rag_pipeline.data import import_qa, prepare_qa, validate_qa
        if args.command == "download":
            path = prepare_qa(args.dataset, args.output, split=args.split, revision=args.revision, cache_dir=args.cache_dir, limit=args.limit)
            result = {"path": str(path.resolve()), "manifest": str(path.with_name(path.name + ".manifest.json").resolve())}
        elif args.command == "import":
            path = import_qa(args.input, args.output, dataset=args.dataset, split=args.split, limit=args.limit)
            result = {"path": str(path.resolve()), "manifest": str(path.with_name(path.name + ".manifest.json").resolve())}
        else:
            result = validate_qa(args.input, require_ctxs=args.require_ctxs, top_k=args.top_k)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

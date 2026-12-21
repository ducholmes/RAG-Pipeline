"""Small command-line wrapper around the public corpus functions."""

import argparse
import json
import sys

from ..data.download import DEFAULT_CORPUS_URL, DownloadError, download_corpus
from ..data.corpus import sample_corpus, validate_corpus
from ..data.passage_store import build_passage_store, verify_passage_store


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download, validate, and sample passage corpora")
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download a corpus, or verify a cached copy")
    download.add_argument("--output-dir", required=True)
    download.add_argument("--url", default=DEFAULT_CORPUS_URL)
    download.add_argument("--filename", help="override the filename inferred from the URL")
    download.add_argument("--timeout", type=float, default=30.0)
    download.add_argument("--retries", type=int, default=2)
    download.add_argument("--resume", action="store_true")

    store = commands.add_parser("build-store", help="build an immutable SQLite passage store")
    store.add_argument("--input", required=True)
    store.add_argument("--output", required=True)
    store.add_argument("--batch_size", type=_positive_int, default=5000)
    store.add_argument("--resume", action="store_true")
    verify = commands.add_parser("verify-store", help="fully verify a SQLite passage store")
    verify.add_argument("--input", required=True)
    verify.add_argument("--refresh", action="store_true", help="refresh mtime after verifying a byte-identical relocated DB")

    validate = commands.add_parser("validate", help="fully validate records, gzip and unique IDs")
    validate.add_argument("--input", required=True)

    sample = commands.add_parser("sample", help="write the first N passages to a new JSONL file")
    sample.add_argument("--input", required=True)
    sample.add_argument("--output", required=True)
    sample.add_argument("--limit", type=_positive_int, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            path = download_corpus(
                args.output_dir,
                args.url,
                filename=args.filename,
                timeout=args.timeout,
                retries=args.retries,
                resume=args.resume,
            )
            result = {"path": str(path.resolve()), "manifest": str(path.parent.resolve() / "manifest.json")}
        elif args.command == "build-store":
            path = build_passage_store(args.input, args.output, batch_size=args.batch_size, resume=args.resume)
            result = {"path": str(path.resolve())}
        elif args.command == "verify-store":
            result = verify_passage_store(args.input, refresh=args.refresh)
        elif args.command == "validate":
            result = validate_corpus(args.input)
        else:
            path = sample_corpus(args.input, args.output, args.limit)
            result = {"path": str(path.resolve()), "manifest": str(path.with_suffix(".manifest.json").resolve())}
    except (OSError, ValueError, DownloadError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

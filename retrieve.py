"""Retrieve scored passages for JSONL questions using saved index provenance."""

import argparse
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys

logger = logging.getLogger(__name__)


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _question_batches(path, batch_size):
    batch = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path}:line {line_number}"
            try:
                record = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{location}: invalid JSON") from error
            if not isinstance(record, dict) or not isinstance(record.get("question"), str) or not record["question"].strip():
                raise ValueError(f"{location}: expected an object with a non-empty question")
            if "answers" in record and not (
                isinstance(record["answers"], str)
                or (isinstance(record["answers"], list) and all(isinstance(item, str) for item in record["answers"]))
            ):
                raise ValueError(f"{location}: answers must be a string or list of strings")
            batch.append(record)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def main(argv=None):
    parser = argparse.ArgumentParser(description="Retrieve EXIT-style ctxs for JSONL questions")
    parser.add_argument("--passages", required=True)
    parser.add_argument("--index_dir", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top_k", type=_positive_int, default=20)
    parser.add_argument("--batch_size", type=_positive_int, default=32)
    parser.add_argument("--encoder_device", default="cpu")
    parser.add_argument("--encoder_dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--index_device", default="cpu")
    parser.add_argument("--use_float16", action="store_true")
    parser.add_argument("--cache_dir")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--work_dir")
    parser.add_argument("--memory_budget_mb", type=float)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    retriever = None
    try:
        from rag_pipeline._artifacts import file_info, input_metadata, runtime_versions, staged_files, write_json
        from rag_pipeline.retrieval import DenseRetriever

        output = Path(args.output)
        manifest = output.with_name(output.name + ".manifest.json")
        # Check before loading models.
        for path in (output, manifest, output.with_name(output.name + ".part"), manifest.with_name(manifest.name + ".part")):
            if path.exists() and not args.resume:
                raise FileExistsError(f"{path}: output and .part paths must be new")
        questions = Path(args.questions)
        before = questions.stat()
        info, provenance = file_info(questions), input_metadata(questions)
        retriever = DenseRetriever.from_index(
            args.index_dir, args.passages, encoder_device=args.encoder_device,
            encoder_dtype=args.encoder_dtype, index_device=args.index_device,
            use_float16=args.use_float16, cache_dir=args.cache_dir, local_files_only=args.local_files_only,
        )
        if getattr(retriever.index, "is_sharded", False):
            from rag_pipeline.retrieval import retrieve_to_file
            retrieve_to_file(retriever, questions, output, top_k=args.top_k, batch_size=args.batch_size,
                             work_dir=args.work_dir, resume=args.resume, memory_budget_mb=args.memory_budget_mb)
            print(output.resolve())
            return 0
        if args.resume:
            raise ValueError("retrieval resume requires sharded layout")
        total = 0
        with staged_files([output, manifest]) as stages:
            with stages[output].open("w", encoding="utf-8", newline="\n") as stream:
                with closing(_question_batches(questions, args.batch_size)) as batches:
                    for batch in batches:
                        results = retriever.retrieve([record["question"] for record in batch], top_k=args.top_k, batch_size=args.batch_size)
                        for record, documents in zip(batch, results):
                            stream.write(json.dumps({**record, "ctxs": [asdict(document) for document in documents]}, ensure_ascii=False, allow_nan=False) + "\n")
                        total += len(batch)
                        logger.info("Retrieved %d questions", total)
                stream.flush()
                os.fsync(stream.fileno())
            after = questions.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("questions changed during retrieval")
            write_json(stages[manifest], {
                "kind": "retrieved_qa", "format_version": 1, "complete": True,
                "input": {"path": str(questions.resolve()), **info}, "source": provenance,
                "output": {"path": str(output.resolve()), **file_info(stages[output])},
                "examples": total, "retriever": retriever.metadata,
                "config": {"top_k": args.top_k, "batch_size": args.batch_size},
                "runtime": runtime_versions(), "created_at_utc": datetime.now(timezone.utc).isoformat(),
            })
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        if retriever is not None:
            retriever.close()
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

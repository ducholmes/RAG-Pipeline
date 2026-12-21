"""Generate reader answers from retrieved JSONL contexts, without retrieval."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import os
from pathlib import Path
import platform
import sys


logger = logging.getLogger(__name__)


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _examples(stream, path, top_k):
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
            or (isinstance(record["answers"], list) and all(isinstance(answer, str) for answer in record["answers"]))
        ):
            raise ValueError(f"{location}: answers must be a string or list of strings")
        contexts = record.get("ctxs")
        if not isinstance(contexts, list) or len(contexts) < top_k:
            raise ValueError(f"{location}: ctxs must contain at least {top_k} passages")
        yield line_number, record


def _runtime():
    result = {"python": platform.python_version()}
    for name in ("torch", "transformers", "rag-pipeline"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def _write_predictions(source, output_stream, reader, top_k):
    from rag_pipeline.reader import format_context

    total = 0
    with source.open(encoding="utf-8-sig") as examples:
        for line_number, record in _examples(examples, source, top_k):
            try:
                context = format_context(record["ctxs"][:top_k])
                reader_result = reader.generate_answer(record["question"], context)
            except (ValueError, RuntimeError) as error:
                raise ValueError(f"{source}:line {line_number}: {error}") from error
            prediction = {
                **record,
                "context": context,
                "prediction": reader_result["answer"],
                "context_tokens": reader_result["context_tokens"],
                "prompt_tokens": reader_result["prompt_tokens"],
                "output_tokens": reader_result["output_tokens"],
                "reading_time": reader_result["reading_time"],
            }
            output_stream.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
            total += 1
            if total % 100 == 0:
                logger.info("Generated %d answers", total)
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate QA answers from EXIT-style ctxs JSONL")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, help="new JSONL path; also writes <output>.manifest.json")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--top_k", type=_positive_int, default=20)
    parser.add_argument("--device")
    parser.add_argument("--max_new_tokens", type=_positive_int, default=100)
    parser.add_argument("--prompt_template_file", help="UTF-8 template containing {question} and {context}")
    parser.add_argument("--revision")
    parser.add_argument("--cache_dir")
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    owned_stages = []
    promoted_output = False
    committed = False
    try:
        from rag_pipeline._artifacts import file_sha256, input_metadata
        from rag_pipeline.reader import QA_PROMPT_TEMPLATE, TransformersReader

        source = Path(args.input)
        output = Path(args.output)
        manifest_path = output.with_name(output.name + ".manifest.json")
        staged_output = output.with_name(output.name + ".part")
        staged_manifest = manifest_path.with_name(manifest_path.name + ".part")
        for path in (output, manifest_path, staged_output, staged_manifest):
            if path.exists():
                raise FileExistsError(f"{path}: output, manifest and their .part paths must be new")
        stat = source.stat()
        source_hash = file_sha256(source)
        provenance = input_metadata(source)
        template = (
            Path(args.prompt_template_file).read_text(encoding="utf-8-sig")
            if args.prompt_template_file else QA_PROMPT_TEMPLATE
        )
        reader = TransformersReader(
            args.model_name_or_path, device=args.device,
            max_new_tokens=args.max_new_tokens, prompt_template=template,
            revision=args.revision, cache_dir=args.cache_dir, local_files_only=args.local_files_only,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with staged_output.open("x", encoding="utf-8", newline="\n") as stream:
            owned_stages.append(staged_output)
            total = _write_predictions(source, stream, reader, args.top_k)
            stream.flush()
            os.fsync(stream.fileno())
        after = source.stat()
        if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError("input changed while generating answers")
        manifest = {
            "kind": "reader_predictions", "format_version": 1, "complete": True,
            "input": {"path": str(source.resolve()), "sha256": source_hash, "size_bytes": stat.st_size},
            "source": provenance,
            "output": {
                "path": str(output.resolve()), "sha256": file_sha256(staged_output),
                "size_bytes": staged_output.stat().st_size, "examples": total,
            },
            "reader": reader.metadata,
            "config": {
                "top_k": args.top_k,
                "context_format": "title + newline + text when title is nonempty; passages joined with two newlines",
            },
            "measurement": {
                "reading_time": "seconds: QA/chat rendering, tokenize, transfer, generate, decode; CUDA synchronized",
                "excluded": ["model_load", "retrieval", "context_token_counting", "file_io"],
                "context_tokens": "reader tokenizer, add_special_tokens=False",
                "prompt_tokens": "actual model input token count, including chat special tokens",
                "output_tokens": "newly generated token IDs, including generated stop IDs",
                "warmup_runs": 0, "latency_repeats": 1,
            },
            "runtime": _runtime(), "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        with staged_manifest.open("x", encoding="utf-8", newline="\n") as stream:
            owned_stages.append(staged_manifest)
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        staged_output.replace(output)
        promoted_output = True
        staged_manifest.replace(manifest_path)  # Commit marker is written last.
        committed = True
        logger.info("Generated %d answers; manifest: %s", total, manifest_path.resolve())
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        for path in owned_stages:
            path.unlink(missing_ok=True)
        if promoted_output and not committed:
            output.unlink(missing_ok=True)
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

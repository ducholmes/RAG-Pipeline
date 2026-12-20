"""Run EXIT compression and ablation experiments on the shared RAG-Pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from math import isfinite
from pathlib import Path
import sys

from methods.exit.core import VARIANT_PRESETS


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("expected a finite number between 0 and 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run EXIT compression and ablation variants with shared RAG-Pipeline metrics, tokens, and latency"
    )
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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Checkpoint after each question and resume compatible runs",
    )

    # EXIT variant and ablation controls
    parser.add_argument(
        "--variant",
        choices=tuple(VARIANT_PRESETS),
        default="exit",
        help=f"Named EXIT preset ({', '.join(VARIANT_PRESETS)})",
    )
    parser.add_argument(
        "--method_name",
        help="Optional method_name stored in manifest.json and summary.json (defaults to --variant)",
    )
    parser.add_argument("--threshold", type=_probability, help="Override primary relevance threshold tau")
    parser.add_argument(
        "--include_title",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override document title reattachment before selected sentences",
    )
    parser.add_argument(
        "--rerank_by_max_score",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override document reranking by descending max selected sentence score",
    )
    parser.add_argument(
        "--min_docs",
        type=_nonnegative_int,
        help="Override minimum number of distinct selected documents for multi-hop fallback",
    )
    parser.add_argument(
        "--soft_threshold",
        type=_probability,
        help="Override soft relevance threshold used when supplementing under min_docs",
    )
    parser.add_argument(
        "--min_sentences_fallback",
        type=_nonnegative_int,
        help="Override anti-empty fallback sentence count when zero sentences pass thresholding",
    )
    parser.add_argument(
        "--deduplicate_sentences",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override exact same-title cross-chunk sentence deduplication",
    )
    parser.add_argument(
        "--group_by_title",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override grouping selected chunks sharing the same non-empty title into one block",
    )
    parser.add_argument(
        "--bridge_rescore",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override Stage-2 selective bridge-conditioned rescoring for dropped multi-hop docs",
    )
    parser.add_argument(
        "--bridge_prompt_mode",
        choices=("context", "query"),
        default=None,
        help="Override how the Hop-1 bridge anchor sentence is injected into the Stage-2 prompt",
    )
    parser.add_argument(
        "--bridge_max_docs",
        type=_nonnegative_int,
        default=None,
        help="Override maximum number of dropped bridge candidate documents rescored per question",
    )
    parser.add_argument(
        "--bridge_min_anchor_score",
        type=_probability,
        default=None,
        help="Override minimum Stage-1 sentence score eligible as a bridge anchor clue",
    )
    parser.add_argument(
        "--bridge_threshold",
        type=_probability,
        default=None,
        help="Override Stage-2 relevance threshold to rescue sentences from bridge candidate docs",
    )
    parser.add_argument(
        "--bridge_require_novel_entity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override requiring bridge entity not to already appear in the query text",
    )

    # Live EXIT Gemma-2B scorer controls
    parser.add_argument("--compressor_base_model", default="google/gemma-2b-it")
    parser.add_argument("--compressor_adapter", default="doubleyyh/exit-gemma-2b")
    parser.add_argument("--compressor_base_revision")
    parser.add_argument("--compressor_adapter_revision")
    parser.add_argument(
        "--compressor_device",
        help="Device for EXIT Gemma scorer (defaults to --reader_device)",
    )
    parser.add_argument(
        "--no_4bit",
        action="store_true",
        help="Disable 4-bit NF4 quantization for EXIT Gemma scorer (use FP16 on CUDA or FP32 on CPU)",
    )
    parser.add_argument(
        "--splitter",
        choices=("sentencizer", "senter"),
        default="sentencizer",
        help="Sentence splitter: repo rule-based sentencizer or HF en_core_web_sm senter",
    )
    parser.add_argument("--compressor_batch_size", type=_positive_int, default=16)
    parser.add_argument(
        "--prefix_cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reuse document-level Shared-Prefix KV-Cache in EXITGemmaScorer to accelerate compression",
    )
    parser.add_argument("--max_compressor_tokens", type=_positive_int)
    parser.add_argument(
        "--save_scores",
        help="Optional JSONL path to save per-sentence relevance scores for cached-score ablations",
    )

    # Cached-score ablation replay controls (skips loading Gemma-2B)
    parser.add_argument(
        "--scores_cache",
        nargs="+",
        help="One or more score cache JSONL files (--save_scores or Kaggle compressed_*.jsonl)",
    )
    parser.add_argument(
        "--scores_source_label",
        default="cached_scores",
        help="Label recorded in method_config when replaying --scores_cache",
    )

    # Optional live-retrieval flags matching run_rag.py
    parser.add_argument("--index_dir")
    parser.add_argument("--passages")
    parser.add_argument("--encoder_device", default="cpu")
    parser.add_argument("--encoder_dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--index_device", default="cpu")
    parser.add_argument("--use_float16", action="store_true", help="FAISS CUDA half storage")

    parser.add_argument("--cache_dir")
    parser.add_argument("--local_files_only", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    retriever = None
    try:
        from methods.exit import (
            CachedScoreEXITMethod,
            EXITGemmaScorer,
            EXITMethod,
            resolve_variant_config,
        )
        from rag_pipeline._artifacts import new_directory
        from rag_pipeline.pipeline import RAGPipeline, run_experiment
        from rag_pipeline.reader import QA_PROMPT_TEMPLATE, TransformersReader

        variant_config = resolve_variant_config(
            args.variant,
            threshold=args.threshold,
            include_title=args.include_title,
            rerank_by_max_score=args.rerank_by_max_score,
            min_docs=args.min_docs,
            soft_threshold=args.soft_threshold,
            min_sentences_fallback=args.min_sentences_fallback,
            deduplicate_sentences=args.deduplicate_sentences,
            group_by_title=args.group_by_title,
            bridge_rescore=args.bridge_rescore,
            bridge_prompt_mode=args.bridge_prompt_mode,
            bridge_max_docs=args.bridge_max_docs,
            bridge_min_anchor_score=args.bridge_min_anchor_score,
            bridge_threshold=args.bridge_threshold,
            bridge_require_novel_entity=args.bridge_require_novel_entity,
        )
        if not args.resume:
            new_directory(args.output_dir)
        if not Path(args.input).is_file():
            raise FileNotFoundError(f"{args.input}: input does not exist")
        if args.mode == "live" and (not args.index_dir or not args.passages):
            raise ValueError("live mode requires --index_dir and --passages")
        if args.scores_cache and args.mode == "live":
            raise ValueError("--scores_cache is only supported in cached mode")
        if args.scores_cache and args.save_scores and not variant_config.bridge_rescore:
            raise ValueError("--scores_cache cannot be combined with --save_scores unless --bridge_rescore is enabled")
        if args.scores_cache:
            for cache_path in args.scores_cache:
                if not Path(cache_path).is_file():
                    raise FileNotFoundError(f"{cache_path}: score cache does not exist")
        prompt_template = (
            Path(args.prompt_template_file).read_text(encoding="utf-8-sig")
            if args.prompt_template_file
            else QA_PROMPT_TEMPLATE
        )

        if args.scores_cache:
            bridge_scorer = None
            if variant_config.bridge_rescore:
                compressor_device = args.compressor_device or args.reader_device
                bridge_scorer = EXITGemmaScorer(
                    base_model=args.compressor_base_model,
                    adapter=args.compressor_adapter or None,
                    base_revision=args.compressor_base_revision,
                    adapter_revision=args.compressor_adapter_revision,
                    device=compressor_device,
                    load_in_4bit=not args.no_4bit,
                    batch_size=args.compressor_batch_size,
                    cache_dir=args.cache_dir,
                    local_files_only=args.local_files_only,
                    max_input_tokens=args.max_compressor_tokens,
                    use_prefix_cache=args.prefix_cache,
                )
            method = CachedScoreEXITMethod(
                args.scores_cache,
                variant_config,
                source_label=args.scores_source_label,
                bridge_scorer=bridge_scorer,
                save_scores_path=args.save_scores if variant_config.bridge_rescore else None,
            )
        else:
            compressor_device = args.compressor_device or args.reader_device
            scorer = EXITGemmaScorer(
                base_model=args.compressor_base_model,
                adapter=args.compressor_adapter or None,
                base_revision=args.compressor_base_revision,
                adapter_revision=args.compressor_adapter_revision,
                device=compressor_device,
                load_in_4bit=not args.no_4bit,
                batch_size=args.compressor_batch_size,
                cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
                max_input_tokens=args.max_compressor_tokens,
                use_prefix_cache=args.prefix_cache,
            )
            method = EXITMethod(
                scorer,
                variant_config,
                splitter_name=args.splitter,
                save_scores_path=args.save_scores,
            )

        reader = TransformersReader(
            args.reader_model,
            device=args.reader_device,
            dtype=args.reader_dtype,
            revision=args.reader_revision,
            max_new_tokens=args.max_new_tokens,
            prompt_template=prompt_template,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )

        if args.mode == "live":
            from rag_pipeline.retrieval import DenseRetriever

            retriever = DenseRetriever.from_index(
                args.index_dir,
                args.passages,
                encoder_device=args.encoder_device,
                encoder_dtype=args.encoder_dtype,
                index_device=args.index_device,
                use_float16=args.use_float16,
                cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
            )

        method_name = args.method_name or args.variant
        pipeline = RAGPipeline(
            reader,
            retriever=retriever,
            compressor=method,
            method_name=method_name,
            method_config=method.method_config,
        )
        result = run_experiment(
            pipeline,
            args.input,
            args.output_dir,
            mode=args.mode,
            top_k=args.top_k,
            warmup_runs=args.warmup_runs,
            latency_repeats=args.latency_repeats,
            limit=args.limit,
            resume=args.resume,
        )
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

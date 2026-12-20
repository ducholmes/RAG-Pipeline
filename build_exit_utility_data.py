"""Build distractor-aware (A1) and Reader-utility (A2) EXIT alignment data from HotpotQA train."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("expected a value between 0 and 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build HotpotQA train reference scores, Reader counterfactual utilities, and A1/A2 EXIT training groups"
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--input_json", help="Optional local HotpotQA JSON/JSONL file instead of Hugging Face datasets")
    parser.add_argument("--hf_dataset", default="hotpotqa/hotpot_qa")
    parser.add_argument("--hf_config", default="distractor")
    parser.add_argument("--hf_split", default="train")
    parser.add_argument("--allow_non_train_split", action="store_true")
    parser.add_argument("--num_queries", type=_positive_int, default=1000)
    parser.add_argument("--val_ratio", type=_probability, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--compressor_base_model", default="google/gemma-2b-it")
    parser.add_argument("--compressor_adapter", default="doubleyyh/exit-gemma-2b")
    parser.add_argument("--compressor_base_revision")
    parser.add_argument("--compressor_adapter_revision")
    parser.add_argument("--compressor_batch_size", type=_positive_int, default=64)
    parser.add_argument(
        "--compressor_4bit",
        action="store_true",
        help="Use 4-bit NF4 for reference EXIT scoring (default: FP16 on CUDA for faster A100 throughput)",
    )
    parser.add_argument("--max_compressor_tokens", type=_positive_int)

    parser.add_argument("--reader_model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--reader_revision")
    parser.add_argument("--reader_dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--reader_batch_size", type=_positive_int, default=8)
    parser.add_argument("--skip_reader_utility", action="store_true", help="Build A1 SFT groups only (skip Stage 2 Reader)")

    parser.add_argument("--threshold", type=_probability, default=0.5)
    parser.add_argument("--gold_hneg_ratio", type=float, default=0.35)
    parser.add_argument("--dneg_ratio", type=float, default=0.65)
    parser.add_argument("--max_sents_per_query", type=_positive_int, default=12)
    parser.add_argument("--max_pairs_per_query", type=_positive_int, default=6)
    parser.add_argument("--pos_base_weight", type=float, default=1.25)
    parser.add_argument("--alpha_pos", type=float, default=2.0)
    parser.add_argument("--alpha_neg", type=float, default=1.5)
    parser.add_argument("--alpha_pair", type=float, default=1.5)
    parser.add_argument("--u_max", type=float, default=2.0)
    parser.add_argument("--toxic_eps", type=float, default=0.02)

    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache_dir")
    parser.add_argument("--local_files_only", action="store_true")
    return parser


def _cleanup_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        from methods.exit.compressor import EXITGemmaScorer
        from methods.exit.utility_data import (
            ReaderAnswerLogProbScorer,
            build_training_groups,
            compute_counterfactual_utilities,
            load_and_sample_hotpot_train_examples,
            score_examples_with_reference_exit,
            write_jsonl,
        )

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Loading & sampling HotpotQA examples (split={args.hf_split})...", flush=True)
        train_ex, val_ex = load_and_sample_hotpot_train_examples(
            input_path=args.input_json,
            hf_dataset=args.hf_dataset,
            hf_config=args.hf_config,
            hf_split=args.hf_split,
            num_queries=args.num_queries,
            val_ratio=args.val_ratio,
            seed=args.seed,
            cache_dir=args.cache_dir,
            allow_non_train_split=args.allow_non_train_split,
        )
        print(
            f"Sampled {len(train_ex)} train + {len(val_ex)} val queries (total={len(train_ex) + len(val_ex)})",
            flush=True,
        )

        # Stage 1: Reference EXIT scoring (probabilities + exact Yes-No logit margins).
        ref_scores_path = out_dir / "ref_scores.jsonl"
        print("Stage 1: Scoring queries with frozen reference EXIT...", flush=True)
        scorer = EXITGemmaScorer(
            base_model=args.compressor_base_model,
            adapter=args.compressor_adapter or None,
            base_revision=args.compressor_base_revision,
            adapter_revision=args.compressor_adapter_revision,
            device=args.device,
            load_in_4bit=args.compressor_4bit,
            batch_size=args.compressor_batch_size,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            max_input_tokens=args.max_compressor_tokens,
        )
        ref_records = score_examples_with_reference_exit(
            train_ex,
            val_ex,
            scorer,
            output_path=ref_scores_path,
            resume=args.resume,
        )
        del scorer, train_ex, val_ex
        _cleanup_cuda()
        print(f"Stage 1 complete: wrote {len(ref_records)} records to {ref_scores_path}", flush=True)

        # Stage 2: Counterfactual Reader-Utility scoring via single forward pass log-prob.
        source_records = ref_records
        if not args.skip_reader_utility:
            utility_path = out_dir / "utility_records.jsonl"
            print(
                f"Stage 2: Computing counterfactual Reader utility with {args.reader_model}...",
                flush=True,
            )
            reader = ReaderAnswerLogProbScorer(
                args.reader_model,
                device=args.device,
                dtype=args.reader_dtype,
                batch_size=args.reader_batch_size,
                revision=args.reader_revision,
                cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
            )
            source_records = compute_counterfactual_utilities(
                ref_records,
                reader,
                output_path=utility_path,
                resume=args.resume,
                threshold=args.threshold,
            )
            del reader
            _cleanup_cuda()
            print(f"Stage 2 complete: wrote {len(source_records)} records to {utility_path}", flush=True)

        # Stage 3: Build query-grouped JSONLs for A1 (sft) and optionally A2 (utility_dpo).
        a1_train, a1_val, a1_stats = build_training_groups(
            source_records,
            mode="sft",
            threshold=args.threshold,
            gold_hneg_ratio=args.gold_hneg_ratio,
            dneg_ratio=args.dneg_ratio,
            max_sents_per_query=args.max_sents_per_query,
            max_pairs_per_query=args.max_pairs_per_query,
            pos_base_weight=args.pos_base_weight,
            alpha_pos=args.alpha_pos,
            alpha_neg=args.alpha_neg,
            alpha_pair=args.alpha_pair,
            u_max=args.u_max,
            toxic_eps=args.toxic_eps,
        )
        write_jsonl(out_dir / "a1_sft_train.jsonl", a1_train)
        write_jsonl(out_dir / "a1_sft_val.jsonl", a1_val)

        all_stats = {"a1_sft": a1_stats}
        if not args.skip_reader_utility:
            a2_train, a2_val, a2_stats = build_training_groups(
                source_records,
                mode="utility_dpo",
                threshold=args.threshold,
                gold_hneg_ratio=args.gold_hneg_ratio,
                dneg_ratio=args.dneg_ratio,
                max_sents_per_query=args.max_sents_per_query,
                max_pairs_per_query=args.max_pairs_per_query,
                alpha_pos=args.alpha_pos,
                alpha_neg=args.alpha_neg,
                alpha_pair=args.alpha_pair,
                u_max=args.u_max,
                toxic_eps=args.toxic_eps,
            )
            write_jsonl(out_dir / "a2_utility_dpo_train.jsonl", a2_train)
            write_jsonl(out_dir / "a2_utility_dpo_val.jsonl", a2_val)
            all_stats["a2_utility_dpo"] = a2_stats

        stats_path = out_dir / "dataset_stats.json"
        stats_path.write_text(
            json.dumps(all_stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(all_stats, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

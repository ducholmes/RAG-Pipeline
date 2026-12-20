"""Warm-start LoRA fine-tuning CLI for EXIT (A1: Distractor SFT, A2: Reader-Utility DPO)."""

from __future__ import annotations

import argparse
import json
import sys


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Warm-start fine-tune exit-gemma-2b LoRA with distractor-aware SFT (A1) or Reader-utility DPO (A2)"
    )
    parser.add_argument("--train_data", required=True)
    parser.add_argument("--val_data")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--mode", choices=("sft", "utility_dpo"), default="utility_dpo")

    parser.add_argument("--base_model", default="google/gemma-2b-it")
    parser.add_argument("--init_adapter", default="doubleyyh/exit-gemma-2b")
    parser.add_argument("--base_revision")
    parser.add_argument("--adapter_revision")
    parser.add_argument("--cache_dir")
    parser.add_argument("--local_files_only", action="store_true")

    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")

    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--num_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--grad_accum_queries", type=_positive_int, default=8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_seq_length", type=_positive_int, default=2048)

    parser.add_argument("--kl_weight", type=float, default=0.1)
    parser.add_argument("--dpo_weight", type=float, default=0.5)
    parser.add_argument("--dpo_beta", type=float, default=0.5)
    parser.add_argument("--ref_margin_clip", type=float, default=10.0)

    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--eval_every_steps", type=_positive_int, default=50)
    parser.add_argument("--log_every_steps", type=_positive_int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        from methods.exit.utility_train import UtilityTrainConfig, train_utility_adapter

        config = UtilityTrainConfig(
            train_data=args.train_data,
            val_data=args.val_data,
            output_dir=args.output_dir,
            mode=args.mode,
            base_model=args.base_model,
            init_adapter=args.init_adapter,
            base_revision=args.base_revision,
            adapter_revision=args.adapter_revision,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            device=args.device,
            load_in_4bit=args.load_in_4bit,
            dtype=args.dtype,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            num_epochs=args.num_epochs,
            max_steps=args.max_steps,
            grad_accum_queries=args.grad_accum_queries,
            max_grad_norm=args.max_grad_norm,
            max_seq_length=args.max_seq_length,
            kl_weight=args.kl_weight,
            dpo_weight=args.dpo_weight,
            dpo_beta=args.dpo_beta,
            ref_margin_clip=args.ref_margin_clip,
            gradient_checkpointing=args.gradient_checkpointing,
            eval_every_steps=args.eval_every_steps,
            log_every_steps=args.log_every_steps,
            seed=args.seed,
        )
        summary = train_utility_adapter(config)
        compact = {
            "mode": summary["mode"],
            "dtype": summary["dtype"],
            "trainable_params": summary["trainable_params"],
            "total_steps": summary["total_steps"],
            "step0_val": summary["step0_val"],
            "best_val": summary["best_val"],
            "final_val": summary["final_val"],
            "best_adapter_dir": summary["best_adapter_dir"],
            "final_adapter_dir": summary["final_adapter_dir"],
        }
        print(json.dumps(compact, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

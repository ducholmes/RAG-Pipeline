"""Warm-start LoRA alignment trainer for EXIT (A1: Distractor SFT, A2: Reader-Utility DPO).

Pure-Python module at import time: ``torch``, ``transformers``, and ``peft``
are imported lazily inside training/loading functions.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence
import warnings

from .compressor import (
    _left_pad_position_ids,
    _supports_forward_arg,
    _supports_logits_to_keep,
)
from .core import build_compression_prompt
from .utility_data import load_jsonl_records


@dataclass
class UtilityTrainConfig:
    """Configuration for warm-start LoRA fine-tuning on query-grouped EXIT data."""

    train_data: str
    output_dir: str
    val_data: str | None = None
    mode: str = "utility_dpo"
    base_model: str = "google/gemma-2b-it"
    init_adapter: str = "doubleyyh/exit-gemma-2b"
    base_revision: str | None = None
    adapter_revision: str | None = None
    cache_dir: str | None = None
    local_files_only: bool = False
    device: str = "cuda:0"
    load_in_4bit: bool = False
    dtype: str = "auto"
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    num_epochs: float = 1.0
    max_steps: int = -1
    grad_accum_queries: int = 8
    max_grad_norm: float = 1.0
    max_seq_length: int = 2048
    kl_weight: float = 0.2
    dpo_weight: float = 0.5
    dpo_beta: float = 0.5
    ref_margin_clip: float = 10.0
    gradient_checkpointing: bool = True
    eval_every_steps: int = 50
    log_every_steps: int = 10
    seed: int = 42

    def __post_init__(self) -> None:
        if self.mode not in {"sft", "utility_dpo"}:
            raise ValueError(f"mode must be 'sft' or 'utility_dpo', got {self.mode!r}")
        if self.dtype not in {"auto", "float32", "float16", "bfloat16"}:
            raise ValueError(f"unsupported dtype: {self.dtype!r}")
        if self.grad_accum_queries < 1:
            raise ValueError("grad_accum_queries must be >= 1")
        if self.max_seq_length < 16:
            raise ValueError("max_seq_length must be >= 16")
        if self.mode == "sft":
            self.dpo_weight = 0.0


def compute_group_loss(
    last_logits,
    labels,
    ref_margins,
    sample_weights,
    pairs: Sequence[Sequence[int]],
    pair_weights: Sequence[float],
    *,
    yes_token_id: int,
    no_token_id: int,
    kl_weight: float = 0.1,
    dpo_weight: float = 0.5,
    dpo_beta: float = 0.5,
    ref_margin_clip: float = 10.0,
):
    """Compute Utility-Weighted Full-Vocab CE + Binary KL Anchor + Within-Query Binary DPO."""
    import torch
    import torch.nn.functional as F

    logits_f32 = last_logits.float()
    labels_t = labels.to(device=logits_f32.device, dtype=torch.long)
    weights_t = sample_weights.to(device=logits_f32.device, dtype=torch.float32)

    target_tokens = torch.where(
        labels_t == 1,
        torch.full_like(labels_t, yes_token_id),
        torch.full_like(labels_t, no_token_id),
    )
    ce_per_item = F.cross_entropy(logits_f32, target_tokens, reduction="none")
    ce_loss = (ce_per_item * weights_t).sum() / weights_t.sum().clamp_min(1e-8)

    delta_z = logits_f32[:, yes_token_id] - logits_f32[:, no_token_id]
    clamped_ref = ref_margins.to(device=logits_f32.device, dtype=torch.float32).clamp(
        -ref_margin_clip, ref_margin_clip
    )
    p_ref = torch.sigmoid(clamped_ref)
    kl_per_item = (
        F.binary_cross_entropy_with_logits(delta_z, p_ref, reduction="none")
        - F.binary_cross_entropy_with_logits(clamped_ref, p_ref, reduction="none")
    )
    kl_loss = kl_per_item.clamp_min(0.0).mean()

    if dpo_weight > 0.0 and len(pairs) > 0:
        pos_idx = torch.tensor([int(p[0]) for p in pairs], dtype=torch.long, device=logits_f32.device)
        neg_idx = torch.tensor([int(p[1]) for p in pairs], dtype=torch.long, device=logits_f32.device)
        pw = torch.tensor([float(w) for w in pair_weights], dtype=torch.float32, device=logits_f32.device)
        margin_diff = (delta_z[pos_idx] - clamped_ref[pos_idx]) - (
            delta_z[neg_idx] - clamped_ref[neg_idx]
        )
        pair_losses = -F.logsigmoid(dpo_beta * margin_diff)
        dpo_loss = (pair_losses * pw).sum() / pw.sum().clamp_min(1e-8)
    else:
        dpo_loss = logits_f32.new_tensor(0.0)

    total_loss = ce_loss + kl_weight * kl_loss + dpo_weight * dpo_loss
    metrics = {
        "total": float(total_loss.detach().item()),
        "ce": float(ce_loss.detach().item()),
        "kl": float(kl_loss.detach().item()),
        "dpo": float(dpo_loss.detach().item()),
    }
    return total_loss, metrics


def _resolve_runtime_dtype(config: UtilityTrainConfig):
    import torch

    dev = torch.device(config.device)
    if dev.type == "cpu":
        return torch.float32, "float32"
    if config.dtype == "auto":
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return torch.bfloat16, "bfloat16"
        return torch.float16, "float16"
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return mapping[config.dtype], config.dtype


def _single_token_id(tokenizer, label: str) -> int:
    ids = tokenizer.encode(label, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"EXIT expects {label!r} to be a single token, got {ids}")
    return int(ids[0])


def load_warmstart_exit_lora(config: UtilityTrainConfig):
    """Load base Gemma model + warm-started trainable EXIT LoRA adapter."""
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch_dtype, dtype_name = _resolve_runtime_dtype(config)
    dev = torch.device(config.device)
    if config.load_in_4bit and dev.type != "cuda":
        raise RuntimeError("4-bit LoRA training requires CUDA; pass load_in_4bit=False for CPU")

    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model,
        use_fast=True,
        revision=config.base_revision,
        cache_dir=config.cache_dir,
        local_files_only=config.local_files_only,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: dict[str, Any] = {
        "revision": config.base_revision,
        "cache_dir": config.cache_dir,
        "local_files_only": config.local_files_only,
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": True,
        # Avoid SDPA 4D padded attention_mask corruption observed on transformers 5.20.2.
        "attn_implementation": "eager",
    }
    if dev.type == "cuda":
        model_kwargs["device_map"] = {"": config.device}
    if config.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16 if dtype_name == "float32" else torch_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    base_model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)
    base_model.config.use_cache = False

    if config.load_in_4bit:
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=config.gradient_checkpointing,
        )
    else:
        for param in base_model.parameters():
            param.requires_grad = False
        if config.gradient_checkpointing:
            base_model.gradient_checkpointing_enable()
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()

    model = PeftModel.from_pretrained(
        base_model,
        config.init_adapter,
        is_trainable=True,
        revision=config.adapter_revision,
        cache_dir=config.cache_dir,
        local_files_only=config.local_files_only,
    )
    if dev.type == "cpu":
        model.to(dev)

    # Keep trainable LoRA weights in FP32 for numerically exact AdamW updates.
    trainable_params = []
    for param in model.parameters():
        if param.requires_grad:
            if param.dtype != torch.float32:
                param.data = param.data.float()
            trainable_params.append(param)

    trainable_count = sum(p.numel() for p in trainable_params)
    if trainable_count == 0:
        raise RuntimeError(f"No trainable parameters found after loading adapter {config.init_adapter!r}")

    yes_id = _single_token_id(tokenizer, "Yes")
    no_id = _single_token_id(tokenizer, "No")
    return model, tokenizer, yes_id, no_id, torch_dtype, dtype_name, trainable_count


def _tokenize_group(
    group: Mapping[str, Any],
    tokenizer,
    max_seq_length: int,
) -> dict[str, Any] | None:
    question = str(group["question"])
    raw_items = group.get("items") or []
    kept_prompts: list[list[int]] = []
    kept_labels: list[int] = []
    kept_kinds: list[str] = []
    kept_ref_margins: list[float] = []
    kept_weights: list[float] = []
    old_to_new: dict[int, int] = {}

    for old_idx, item in enumerate(raw_items):
        prompt_text = build_compression_prompt(question, str(item["context"]), str(item["sentence"]))
        ids = list(tokenizer(prompt_text, add_special_tokens=True, truncation=False)["input_ids"])
        if not ids or len(ids) > max_seq_length:
            continue
        old_to_new[old_idx] = len(kept_prompts)
        kept_prompts.append(ids)
        kept_labels.append(int(item["label"]))
        kept_kinds.append(str(item.get("kind", "")))
        kept_ref_margins.append(float(item["ref_margin"]))
        kept_weights.append(float(item.get("weight", 1.0)))

    if not kept_prompts:
        return None

    new_pairs: list[list[int]] = []
    new_pair_weights: list[float] = []
    for pair, pw in zip(group.get("pairs") or [], group.get("pair_weights") or []):
        if len(pair) < 2:
            continue
        p_old, n_old = int(pair[0]), int(pair[1])
        if p_old in old_to_new and n_old in old_to_new:
            new_pairs.append([old_to_new[p_old], old_to_new[n_old]])
            new_pair_weights.append(float(pw))

    return {
        "query_id": str(group.get("query_id", "")),
        "input_id_lists": kept_prompts,
        "labels": kept_labels,
        "kinds": kept_kinds,
        "ref_margins": kept_ref_margins,
        "weights": kept_weights,
        "pairs": new_pairs,
        "pair_weights": new_pair_weights,
    }


def _collate_left_padded(id_lists: Sequence[Sequence[int]], pad_token_id: int, device):
    import torch

    bsz = len(id_lists)
    max_len = max(len(ids) for ids in id_lists)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for row, ids in enumerate(id_lists):
        row_len = len(ids)
        pad_len = max_len - row_len
        input_ids[row, pad_len:] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row, pad_len:] = 1
    return input_ids.to(device, non_blocking=True), attention_mask.to(device, non_blocking=True)


def evaluate_groups(
    model,
    tokenized_groups: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int,
    yes_token_id: int,
    no_token_id: int,
    device,
    torch_dtype,
    config: UtilityTrainConfig,
) -> dict[str, float]:
    """Compute validation loss plus recall / FP rates / pairwise accuracy / Yes+No mass."""
    import torch

    if not tokenized_groups:
        return {}

    was_training = model.training
    model.eval()
    dev = torch.device(device)
    autocast = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch_dtype))
        if dev.type == "cuda" and torch_dtype in {torch.float16, torch.bfloat16}
        else nullcontext
    )

    totals = {"total": 0.0, "ce": 0.0, "kl": 0.0, "dpo": 0.0}
    pos_total = pos_correct = 0
    dneg_total = dneg_fp = 0
    gold_hneg_total = gold_hneg_fp = 0
    pair_total = pair_correct = 0
    mass_sum = 0.0
    sent_count = 0

    use_ltk = _supports_logits_to_keep(model)
    use_pos = _supports_forward_arg(model, "position_ids")
    with torch.inference_mode():
        for group in tokenized_groups:
            input_ids, attention_mask = _collate_left_padded(group["input_id_lists"], pad_token_id, dev)
            labels = torch.tensor(group["labels"], dtype=torch.long, device=dev)
            ref_margins = torch.tensor(group["ref_margins"], dtype=torch.float32, device=dev)
            weights = torch.tensor(group["weights"], dtype=torch.float32, device=dev)
            fwd_kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
            if use_pos:
                fwd_kwargs["position_ids"] = _left_pad_position_ids(attention_mask)
            if use_ltk:
                fwd_kwargs["logits_to_keep"] = 1
            with autocast():
                last_logits = model(**fwd_kwargs).logits[:, -1, :]

            _, m = compute_group_loss(
                last_logits,
                labels,
                ref_margins,
                weights,
                group["pairs"],
                group["pair_weights"],
                yes_token_id=yes_token_id,
                no_token_id=no_token_id,
                kl_weight=config.kl_weight,
                dpo_weight=config.dpo_weight,
                dpo_beta=config.dpo_beta,
                ref_margin_clip=config.ref_margin_clip,
            )
            for k in totals:
                totals[k] += m[k]

            logits_f32 = last_logits.float()
            label_logits = logits_f32[:, [yes_token_id, no_token_id]]
            delta_z = (label_logits[:, 0] - label_logits[:, 1]).cpu().tolist()
            mass = torch.exp(
                torch.logsumexp(label_logits, dim=1) - torch.logsumexp(logits_f32, dim=1)
            )
            mass_sum += float(mass.sum().item())
            sent_count += len(delta_z)

            for dz, kind in zip(delta_z, group["kinds"]):
                pred_pos = dz >= 0.0
                if kind == "pos":
                    pos_total += 1
                    pos_correct += int(pred_pos)
                elif kind == "distractor_neg":
                    dneg_total += 1
                    dneg_fp += int(pred_pos)
                elif kind == "gold_hneg":
                    gold_hneg_total += 1
                    gold_hneg_fp += int(pred_pos)

            for p_idx, n_idx in group["pairs"]:
                pair_total += 1
                pair_correct += int(delta_z[p_idx] > delta_z[n_idx])

    if was_training:
        model.train()

    n_groups = float(len(tokenized_groups))
    return {
        "loss": totals["total"] / n_groups,
        "ce": totals["ce"] / n_groups,
        "kl": totals["kl"] / n_groups,
        "dpo": totals["dpo"] / n_groups,
        "pos_recall": pos_correct / pos_total if pos_total else 0.0,
        "dneg_fp_rate": dneg_fp / dneg_total if dneg_total else 0.0,
        "gold_hneg_fp_rate": gold_hneg_fp / gold_hneg_total if gold_hneg_total else 0.0,
        "pair_acc": pair_correct / pair_total if pair_total else 0.0,
        "mean_label_mass": mass_sum / sent_count if sent_count else 0.0,
        "num_groups": int(len(tokenized_groups)),
    }


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def train_utility_adapter(config: UtilityTrainConfig) -> dict[str, Any]:
    """Run warm-start LoRA training (A1 or A2) and save best/final adapter + metrics."""
    import torch

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_raw = load_jsonl_records(config.train_data)
    if not train_raw:
        raise ValueError(f"{config.train_data}: training dataset is empty")
    val_raw = load_jsonl_records(config.val_data) if config.val_data else []

    model, tokenizer, yes_id, no_id, torch_dtype, dtype_name, trainable_count = load_warmstart_exit_lora(
        config
    )
    dev = torch.device(config.device)

    train_groups = []
    skipped_train = 0
    for g in train_raw:
        tok = _tokenize_group(g, tokenizer, config.max_seq_length)
        if tok is not None:
            train_groups.append(tok)
        else:
            skipped_train += 1
    if not train_groups:
        raise ValueError("all training groups were filtered out by max_seq_length")

    val_groups = []
    skipped_val = 0
    for g in val_raw:
        tok = _tokenize_group(g, tokenizer, config.max_seq_length)
        if tok is not None:
            val_groups.append(tok)
        else:
            skipped_val += 1
    if skipped_train or skipped_val:
        warnings.warn(
            f"Filtered {skipped_train} train and {skipped_val} val groups exceeding max_seq_length={config.max_seq_length}",
            RuntimeWarning,
            stacklevel=2,
        )

    pad_token_id = int(tokenizer.pad_token_id)

    # Step-0 baseline evaluation before any gradient update.
    step0_val = (
        evaluate_groups(
            model,
            val_groups,
            pad_token_id=pad_token_id,
            yes_token_id=yes_id,
            no_token_id=no_id,
            device=dev,
            torch_dtype=torch_dtype,
            config=config,
        )
        if val_groups
        else {}
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # Use GradScaler ONLY for CUDA FP16; never for BF16 or CPU.
    use_scaler = dev.type == "cuda" and torch_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    autocast = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch_dtype))
        if dev.type == "cuda" and torch_dtype in {torch.float16, torch.bfloat16}
        else nullcontext
    )

    steps_per_epoch = max(1, math.ceil(len(train_groups) / config.grad_accum_queries))
    total_steps = (
        config.max_steps
        if config.max_steps > 0
        else max(1, int(math.ceil(steps_per_epoch * config.num_epochs)))
    )
    warmup_steps = int(round(total_steps * config.warmup_ratio))

    rng = random.Random(config.seed)
    order: list[int] = []
    epoch_cursor = 0
    best_val: dict[str, float] = dict(step0_val) if step0_val else {}
    best_val_loss = float(step0_val["loss"]) if step0_val else float("inf")
    best_adapter_dir = output_dir / "best_adapter"
    final_adapter_dir = output_dir / "final_adapter"
    history: list[dict[str, Any]] = []

    if step0_val:
        model.save_pretrained(str(best_adapter_dir))
        tokenizer.save_pretrained(str(best_adapter_dir))

    use_ltk = _supports_logits_to_keep(model)
    use_pos = _supports_forward_arg(model, "position_ids")
    model.train()
    for step in range(total_steps):
        lr_scale = _lr_multiplier(step, total_steps, warmup_steps)
        current_lr = config.learning_rate * lr_scale
        for pg in optimizer.param_groups:
            pg["lr"] = current_lr

        optimizer.zero_grad(set_to_none=True)
        batch_indices: list[int] = []
        while len(batch_indices) < config.grad_accum_queries:
            if not order:
                order = list(range(len(train_groups)))
                rng.shuffle(order)
                epoch_cursor += 1
            batch_indices.append(order.pop())

        step_metrics = {"total": 0.0, "ce": 0.0, "kl": 0.0, "dpo": 0.0}
        denom = float(len(batch_indices))
        for g_idx in batch_indices:
            group = train_groups[g_idx]
            input_ids, attention_mask = _collate_left_padded(group["input_id_lists"], pad_token_id, dev)
            labels = torch.tensor(group["labels"], dtype=torch.long, device=dev)
            ref_margins = torch.tensor(group["ref_margins"], dtype=torch.float32, device=dev)
            weights = torch.tensor(group["weights"], dtype=torch.float32, device=dev)
            fwd_kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
            if use_pos:
                fwd_kwargs["position_ids"] = _left_pad_position_ids(attention_mask)
            if use_ltk:
                fwd_kwargs["logits_to_keep"] = 1

            with autocast():
                last_logits = model(**fwd_kwargs).logits[:, -1, :]
                loss, m = compute_group_loss(
                    last_logits,
                    labels,
                    ref_margins,
                    weights,
                    group["pairs"],
                    group["pair_weights"],
                    yes_token_id=yes_id,
                    no_token_id=no_id,
                    kl_weight=config.kl_weight,
                    dpo_weight=config.dpo_weight,
                    dpo_beta=config.dpo_beta,
                    ref_margin_clip=config.ref_margin_clip,
                )
                scaled_loss = loss / denom

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            for k in step_metrics:
                step_metrics[k] += m[k] / denom

        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm).item())
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        step_num = step + 1
        record: dict[str, Any] = {
            "step": step_num,
            "lr": current_lr,
            "grad_norm": grad_norm,
            "train_loss": step_metrics["total"],
            "train_ce": step_metrics["ce"],
            "train_kl": step_metrics["kl"],
            "train_dpo": step_metrics["dpo"],
        }

        should_eval = bool(val_groups) and (
            step_num % config.eval_every_steps == 0 or step_num == total_steps
        )
        if should_eval:
            val_metrics = evaluate_groups(
                model,
                val_groups,
                pad_token_id=pad_token_id,
                yes_token_id=yes_id,
                no_token_id=no_id,
                device=dev,
                torch_dtype=torch_dtype,
                config=config,
            )
            record["val"] = val_metrics
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = float(val_metrics["loss"])
                best_val = dict(val_metrics)
                model.save_pretrained(str(best_adapter_dir))
                tokenizer.save_pretrained(str(best_adapter_dir))

        if step_num == 1 or step_num % config.log_every_steps == 0 or should_eval or step_num == total_steps:
            history.append(record)
            val_str = f" | val_loss={record['val']['loss']:.4f} dneg_fp={record['val']['dneg_fp_rate']:.3f} recall={record['val']['pos_recall']:.3f}" if "val" in record else ""
            print(
                f"[{config.mode}] step {step_num}/{total_steps} | lr={current_lr:.2e} "
                f"| loss={step_metrics['total']:.4f} (ce={step_metrics['ce']:.4f}, "
                f"kl={step_metrics['kl']:.4f}, dpo={step_metrics['dpo']:.4f}){val_str}",
                flush=True,
            )

    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    final_val = history[-1].get("val", {}) if history else {}
    summary = {
        "mode": config.mode,
        "dtype": dtype_name,
        "trainable_params": trainable_count,
        "total_steps": total_steps,
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "step0_val": step0_val,
        "best_val": best_val,
        "final_val": final_val,
        "best_adapter_dir": str(best_adapter_dir) if val_groups else str(final_adapter_dir),
        "final_adapter_dir": str(final_adapter_dir),
        "config": asdict(config),
        "history": history,
    }
    (output_dir / "train_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary

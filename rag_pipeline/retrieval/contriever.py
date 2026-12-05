# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Adapted from facebookresearch/contriever/src/contriever.py and the version
# included in EXIT-RAG/compressors/baselines/recomp_extr/contriever.py.
# Licensed under CC BY-NC 4.0; see LICENSE-contriever.txt and NOTICE.md.
# Changes: standalone HF loader, device/dtype selection, FP32 pooling, validation.

"""Contriever inference, retaining the reference class and loader names."""

from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, BertModel


DEFAULT_MODEL = "facebook/contriever-msmarco"


class Contriever(BertModel):
    """BERT token encoder with the reference masked mean/CLS pooling interface."""

    def __init__(self, config, pooling="average", **kwargs):
        super().__init__(config, add_pooling_layer=False, **kwargs)
        if not hasattr(config, "pooling"):
            config.pooling = pooling
        if config.pooling not in {"average", "cls"}:
            raise ValueError("pooling must be 'average' or 'cls'")

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        normalize=False,
    ):
        if attention_mask is None:
            if input_ids is not None:
                attention_mask = torch.ones_like(input_ids)
            elif inputs_embeds is not None:
                attention_mask = torch.ones(
                    inputs_embeds.shape[:2], device=inputs_embeds.device, dtype=torch.long
                )
            else:
                raise ValueError("input_ids or inputs_embeds is required")
        if not torch.all(attention_mask.sum(dim=1) > 0):
            raise ValueError("each input must contain at least one unmasked token")
        model_output = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        last_hidden = model_output.last_hidden_state.float()
        last_hidden = last_hidden.masked_fill(~attention_mask[..., None].bool(), 0.0)
        if self.config.pooling == "average":
            embeddings = last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
        else:
            embeddings = last_hidden[:, 0]
        if normalize:
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        return embeddings


def load_retriever(
    model_path=DEFAULT_MODEL,
    pooling="average",
    random_init=False,
    *,
    revision=None,
    cache_dir=None,
    device=None,
    dtype="float32",
    local_files_only=False,
):
    """Return (model, tokenizer, model_name), as in the EXIT reference helper.

    Supports BERT checkpoints on Hugging Face or local save_pretrained folders.
    Training checkpoint.pth, random initialization and XLM models are not supported.
    Float32 works on CPU/CUDA; float16 is an explicit CUDA-only choice.
    """

    if random_init:
        raise ValueError("random initialization is not supported; supply an HF checkpoint")
    if pooling not in {"average", "cls"}:
        raise ValueError("pooling must be 'average' or 'cls'")
    if dtype not in {"float32", "float16"}:
        raise ValueError("dtype must be 'float32' or 'float16'")
    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if resolved_device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be CPU or CUDA")
    if resolved_device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        if resolved_device.index is not None and resolved_device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {resolved_device.index} is not available")
    if dtype == "float16" and resolved_device.type != "cuda":
        raise ValueError("float16 requires a CUDA device; use float32 on CPU")
    model_name = str(model_path)
    if Path(model_name).is_dir() and not (Path(model_name) / "config.json").is_file():
        raise ValueError("local model must be a Hugging Face save_pretrained folder with config.json")
    source_kwargs = {
        "revision": revision,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "local_files_only": local_files_only,
    }
    config = AutoConfig.from_pretrained(model_name, **source_kwargs)
    if config.model_type != "bert":
        raise ValueError("this Contriever loader supports BERT checkpoints only")
    # Pin subsequent Hub reads to the config's resolved commit when available.
    resolved_revision = getattr(config, "_commit_hash", None)
    if resolved_revision is not None and not Path(model_name).is_dir():
        source_kwargs["revision"] = resolved_revision
    tokenizer = AutoTokenizer.from_pretrained(model_name, **source_kwargs)
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    torch_dtype = {"float32": torch.float32, "float16": torch.float16}[dtype]
    model = Contriever.from_pretrained(
        model_name, config=config, pooling=pooling, **source_kwargs
    )
    model.to(device=resolved_device, dtype=torch_dtype)
    model.eval()
    identity = {
        "model_name": model_name,
        "requested_revision": revision,
        "resolved_revision": resolved_revision,
    }
    model._rag_pipeline_metadata = identity
    tokenizer._rag_pipeline_metadata = {
        "tokenizer_name": getattr(tokenizer, "name_or_path", model_name),
        "requested_revision": revision,
        "resolved_revision": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash") or resolved_revision,
    }
    return model, tokenizer, model_name

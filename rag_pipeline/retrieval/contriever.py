# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Adapted from facebookresearch/contriever/src/contriever.py and the version
# included in EXIT-RAG/compressors/baselines/recomp_extr/contriever.py.
# Licensed under CC BY-NC 4.0: https://creativecommons.org/licenses/by-nc/4.0/
# Changes: CPU/CUDA placement and checkpoint metadata.

"""Contriever inference, retaining the reference class and loader names."""

from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, BertModel, XLMRobertaModel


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
        last_hidden = model_output.last_hidden_state
        last_hidden = last_hidden.masked_fill(~attention_mask[..., None].bool(), 0.0)
        if self.config.pooling == "average":
            embeddings = last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
        else:
            embeddings = last_hidden[:, 0]
        if normalize:
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        return embeddings


class XLMRetriever(XLMRobertaModel):
    """XLM-R token encoder with the EXIT pooling interface."""

    def __init__(self, config, pooling="average", **kwargs):
        super().__init__(config, add_pooling_layer=False, **kwargs)
        if not hasattr(config, "pooling"):
            config.pooling = pooling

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
        )
        last_hidden = model_output["last_hidden_state"]
        last_hidden = last_hidden.masked_fill(~attention_mask[..., None].bool(), 0.0)
        if self.config.pooling == "average":
            embeddings = last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
        elif self.config.pooling == "cls":
            embeddings = last_hidden[:, 0]
        if normalize:
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        return embeddings


def _load_hf(object_class, model_name):
    try:
        return object_class.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return object_class.from_pretrained(model_name, local_files_only=False)


def load_retriever(model_path=DEFAULT_MODEL, pooling="average", random_init=False, *, device=None):
    """Load an EXIT-style HF or checkpoint.pth retriever without dtype/revision overrides.

    As in EXIT, pooling and random_init are accepted by the loader but not used.
    Callers set eval mode before encoding.
    """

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
    model_name = str(model_path)
    checkpoint_path = Path(model_name) / "checkpoint.pth"
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model_id = getattr(checkpoint["opt"], "retriever_model_id", "bert-base-multilingual-cased")
        tokenizer = _load_hf(AutoTokenizer, model_id)
        config = _load_hf(AutoConfig, model_id)
        model_class = XLMRetriever if "xlm" in model_id else Contriever
        model = model_class(config)
        state = checkpoint["model"]
        if any("encoder_q." in key for key in state):
            state = {key.replace("encoder_q.", ""): value for key, value in state.items() if "encoder_q." in key}
        elif any("encoder." in key for key in state):
            state = {key.replace("encoder.", ""): value for key, value in state.items() if "encoder." in key}
        model.load_state_dict(state, strict=False)
    else:
        model_id = model_name
        model_class = XLMRetriever if "xlm" in model_id else Contriever
        tokenizer = _load_hf(AutoTokenizer, model_id)
        model = _load_hf(model_class, model_id)
    model.to(device=resolved_device)
    identity = {
        "model_name": model_name,
        "requested_revision": None,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
    }
    model._rag_pipeline_metadata = identity
    tokenizer._rag_pipeline_metadata = {
        "tokenizer_name": getattr(tokenizer, "name_or_path", model_name),
        "requested_revision": None,
        "resolved_revision": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
    }
    return model, tokenizer, model_id

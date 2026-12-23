"""Causal LM reader with EXIT-compatible loading, generation and timing.

Generation and timing follow EXIT-RAG/exit_rag.py::generate_answer. Added:
configurable QA templates, single special-token insertion, token counts,
and revision metadata.
"""

import logging
from numbers import Integral
from pathlib import Path
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .prompts import QA_PROMPT_TEMPLATE, _validate_template, build_qa_prompt

logger = logging.getLogger(__name__)


class TransformersReader:
    """Generate one answer at a time from an already assembled context string."""

    def __init__(
        self, model_name_or_path, *, device=None, max_new_tokens=100,
        prompt_template=QA_PROMPT_TEMPLATE, revision=None, cache_dir=None, local_files_only=False,
    ):
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, Integral) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        _validate_template(prompt_template)
        self.max_new_tokens = int(max_new_tokens)
        self.prompt_template = prompt_template
        self.model_name = str(model_name_or_path)
        if not self.model_name.strip():
            raise ValueError("model_name_or_path must not be empty")
        self.requested_revision = revision
        source = {
            "revision": revision, "cache_dir": str(cache_dir) if cache_dir is not None else None,
            "local_files_only": local_files_only,
        }
        config = AutoConfig.from_pretrained(self.model_name, **source)
        if config.is_encoder_decoder:
            raise ValueError("reader supports decoder-only causal language models")
        self.resolved_revision = getattr(config, "_commit_hash", None)
        if self.resolved_revision is not None and not Path(self.model_name).is_dir():
            source["revision"] = self.resolved_revision
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, **source)
        try:
            self.chat_template = self.tokenizer.get_chat_template()
        except ValueError as error:
            raise ValueError("reader tokenizer must provide a chat template") from error
        if not isinstance(self.chat_template, str) or not self.chat_template.strip():
            raise ValueError("reader tokenizer must provide a chat template")
        reader_kwargs = {"device_map": "auto" if device is None else {"": device}}
        if device is None or not str(device).startswith("cpu"):
            reader_kwargs["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, config=config, **source, **reader_kwargs,
        )
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = next(self.model.parameters()).device

    @property
    def max_context_length(self):
        limits = []
        model_limit = getattr(self.model.config, "max_position_embeddings", None)
        if isinstance(model_limit, int) and model_limit > 0:
            limits.append(model_limit)
        tokenizer_limit = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(tokenizer_limit, int) and 0 < tokenizer_limit < 10**9:
            limits.append(tokenizer_limit)
        return min(limits) if limits else None

    @property
    def metadata(self) -> dict:
        """Effective reader configuration for an experiment manifest."""
        parameter = next(self.model.parameters())
        return {
            "model_name": self.model_name,
            "requested_revision": self.requested_revision,
            "resolved_revision": self.resolved_revision,
            "tokenizer": {
                "name": self.tokenizer.name_or_path,
                "resolved_revision": self.tokenizer.init_kwargs.get("_commit_hash") or self.resolved_revision,
                "chat_template": self.chat_template,
            },
            "device": str(parameter.device), "dtype": str(parameter.dtype).removeprefix("torch."),
            "max_context_length": self.max_context_length, "max_new_tokens": self.max_new_tokens,
            "prompt_template": self.prompt_template,
            "generation": {
                **self.model.generation_config.to_dict(),
                "max_new_tokens": self.max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "do_sample": False,
            },
        }

    @staticmethod
    def _synchronize_cuda():
        if torch.cuda.is_available():
            for device_index in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device_index)

    def generate_answer(self, question: str, context: str) -> dict:
        """Return answer, three token counts, and reading_time in seconds.

        reading_time includes QA/chat rendering, tokenization, input transfer,
        generation and answer decoding. Context-only token counting, model load
        and retrieval are excluded. Output tokens include generated stop IDs.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(context, str):
            raise ValueError("context must be a string (an empty context is allowed)")
        self._synchronize_cuda()
        started_at = time.perf_counter()
        content = build_qa_prompt(question, context, self.prompt_template)
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], chat_template=self.chat_template,
            tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            prompt, add_special_tokens=False, truncation=False,
            return_tensors="pt", return_attention_mask=True,
        )
        prompt_tokens = inputs.input_ids.shape[1]
        required = prompt_tokens + self.max_new_tokens
        reader_limit = self.max_context_length
        if reader_limit is not None and required > reader_limit:
            raise ValueError(
                f"reader prompt plus max_new_tokens requires {required} tokens, "
                f"exceeding the reader limit of {reader_limit}; context was not truncated"
            )
        inputs = inputs.to(self.device)
        self.model.eval()
        log_started_at = time.perf_counter()
        logger.info(
            "Reader generation starting: prompt_tokens=%d, device=%s, max_new_tokens=%d",
            prompt_tokens, inputs.input_ids.device, self.max_new_tokens,
        )
        generation_started_at = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                do_sample=False,
            )
        self._synchronize_cuda()
        generation_finished_at = time.perf_counter()
        generated = outputs[0, prompt_tokens:]
        answer = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        reading_time = (log_started_at - started_at) + (time.perf_counter() - generation_started_at)
        logger.info(
            "Reader generation finished: output_tokens=%d, generation_seconds=%.2f",
            generated.numel(), generation_finished_at - generation_started_at,
        )
        return {
            "answer": answer,
            "context_tokens": len(self.tokenizer.encode(context, add_special_tokens=False)),
            "prompt_tokens": int(prompt_tokens), "output_tokens": int(generated.numel()),
            "reading_time": reading_time,
        }

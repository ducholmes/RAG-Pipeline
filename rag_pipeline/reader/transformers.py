"""Single-device causal LM reader with explicit precision and wall-clock timing.

Generation and timing follow EXIT-RAG/exit_rag.py::generate_answer. Added:
configurable QA templates, single special-token insertion, EOS/EOT preservation,
token counts, revision metadata, and CPU/CUDA precision selection.
"""

from numbers import Integral
from pathlib import Path
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .prompts import QA_PROMPT_TEMPLATE, _validate_template, build_qa_prompt


class TransformersReader:
    """Generate one answer at a time from an already assembled context string."""

    def __init__(
        self, model_name_or_path, *, device="cpu", dtype="float32", max_new_tokens=100,
        prompt_template=QA_PROMPT_TEMPLATE, revision=None, cache_dir=None, local_files_only=False,
    ):
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, Integral) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        _validate_template(prompt_template)
        if dtype not in {"float32", "float16"}:
            raise ValueError("dtype must be 'float32' or 'float16'")
        try:
            selected = torch.device(device)
        except (TypeError, RuntimeError) as error:
            raise ValueError("device must be CPU or CUDA") from error
        if selected.type not in {"cpu", "cuda"}:
            raise ValueError("device must be CPU or CUDA")
        if dtype == "float16" and selected.type != "cuda":
            raise ValueError("float16 requires a CUDA device; use float32 on CPU")
        if selected.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA was requested but is not available")
            number = torch.cuda.current_device() if selected.index is None else selected.index
            if number >= torch.cuda.device_count():
                raise ValueError(f"CUDA device {number} is not available")
            selected = torch.device("cuda", number)
        else:
            selected = torch.device("cpu")
        self.device = selected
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
        limits = [getattr(config, "max_position_embeddings", None), self.tokenizer.model_max_length]
        limits = [int(value) for value in limits if isinstance(value, Integral) and not isinstance(value, bool) and 0 < value < 10**9]
        if not limits:
            raise ValueError("reader model/tokenizer must specify a finite context length")
        self.max_context_length = min(limits)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, config=config, torch_dtype={"float32": torch.float32, "float16": torch.float16}[dtype],
            **source,
        )
        self.model.to(self.device)
        self.model.eval()
        # Use a fresh greedy config, retaining the model's EOS/EOT list rather
        # than replacing it with the tokenizer's single EOS ID.
        saved = self.model.generation_config
        eos = saved.eos_token_id if saved.eos_token_id is not None else self.tokenizer.eos_token_id
        pad = saved.pad_token_id if saved.pad_token_id is not None else self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, (list, tuple)) and eos else eos
        if pad is None:
            raise ValueError("reader needs a pad or EOS token ID")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = pad
        self.generation_config = GenerationConfig(
            do_sample=False, num_beams=1, num_return_sequences=1,
            max_new_tokens=self.max_new_tokens, use_cache=True,
            bos_token_id=saved.bos_token_id, eos_token_id=eos, pad_token_id=pad,
        )
        # Recent Transformers fills default-valued fields from the model's
        # checkpoint config, even with an explicit GenerationConfig. Make our
        # owned model's defaults agree, so sampling cannot be re-enabled.
        self.model.generation_config = self.generation_config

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
            "generation": self.generation_config.to_dict(),
        }

    def _synchronize_cuda(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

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
        if required > self.max_context_length:
            raise ValueError(
                f"reader prompt plus max_new_tokens requires {required} tokens, "
                f"exceeding the reader limit of {self.max_context_length}; context was not truncated"
            )
        inputs = inputs.to(self.device)
        self.model.eval()
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                generation_config=self.generation_config,
            )
        self._synchronize_cuda()
        generated = outputs[0, prompt_tokens:]
        answer = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        reading_time = time.perf_counter() - started_at
        return {
            "answer": answer,
            "context_tokens": len(self.tokenizer.encode(context, add_special_tokens=False)),
            "prompt_tokens": int(prompt_tokens), "output_tokens": int(generated.numel()),
            "reading_time": reading_time,
        }

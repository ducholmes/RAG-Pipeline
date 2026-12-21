"""Live Gemma-2B EXIT scorer and cached-score ablation adapter for RAGPipeline."""

from __future__ import annotations

from contextlib import nullcontext
import copy
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Callable, Iterable, Sequence
import warnings

from rag_pipeline.types import Document

from .bridge import apply_bridge_rescoring
from .core import (
    EXITVariantConfig,
    SentenceCandidate,
    assemble_context,
    build_compression_prefix,
    build_compression_prompt,
    build_compression_suffix,
    prepare_candidates,
)


def _supports_forward_arg(model, arg_name: str) -> bool:
    """Return True when the underlying causal LM forward accepts ``arg_name``."""
    get_base = getattr(model, "get_base_model", None)
    target = get_base() if callable(get_base) else model
    try:
        params = inspect.signature(target.forward).parameters
    except (TypeError, ValueError):
        return False
    return arg_name in params


def _supports_logits_to_keep(model) -> bool:
    """Return True when the underlying causal LM forward accepts ``logits_to_keep``."""
    return _supports_forward_arg(model, "logits_to_keep")


def _left_pad_position_ids(attention_mask):
    """Build explicit causal position IDs matching left-padded ``attention_mask``."""
    pos = attention_mask.long().cumsum(-1) - 1
    return pos.masked_fill(attention_mask == 0, 1)


def make_spacy_splitter(mode: str = "sentencizer") -> Callable[[str], Iterable[str]]:
    """Create either the repo's rule-based sentencizer or HF's en_core_web_sm senter."""
    if mode not in {"sentencizer", "senter"}:
        raise ValueError("splitter mode must be 'sentencizer' or 'senter'")
    if mode == "sentencizer":
        from spacy.lang.en import English

        nlp = English()
        nlp.add_pipe("sentencizer")
    else:
        import spacy

        nlp = spacy.load(
            "en_core_web_sm",
            disable=["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer", "ner"],
        )
        nlp.enable_pipe("senter")

    def split(text: str) -> Iterable[str]:
        return [sent.text for sent in nlp(text).sents]

    return split


def _repeat_past_key_values(past_key_values, batch_size: int):
    """Clone and expand a batch-1 KV cache to batch_size without mutating the source."""
    if isinstance(past_key_values, tuple):
        return tuple(
            tuple(t.expand(batch_size, *t.shape[1:]).contiguous() for t in layer)
            for layer in past_key_values
        )
    cloned = copy.deepcopy(past_key_values)
    if hasattr(cloned, "batch_repeat_interleave"):
        cloned.batch_repeat_interleave(batch_size)
        return cloned
    if hasattr(cloned, "key_cache") and hasattr(cloned, "value_cache"):
        cloned.key_cache = [t.expand(batch_size, *t.shape[1:]).contiguous() for t in cloned.key_cache]
        cloned.value_cache = [t.expand(batch_size, *t.shape[1:]).contiguous() for t in cloned.value_cache]
        return cloned
    raise TypeError(f"unsupported past_key_values type: {type(past_key_values).__name__}")


class EXITGemmaScorer:
    """Batch Yes/No relevance scorer using Gemma-2B-it + EXIT LoRA adapter."""

    def __init__(
        self,
        base_model: str = "google/gemma-2b-it",
        adapter: str | None = "doubleyyh/exit-gemma-2b",
        *,
        base_revision: str | None = None,
        adapter_revision: str | None = None,
        device: str = "cuda:0",
        load_in_4bit: bool = True,
        batch_size: int = 16,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        max_input_tokens: int | None = None,
        label_mass_warning_threshold: float = 0.5,
        use_prefix_cache: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._torch = torch
        self.base_model_name = base_model
        self.adapter_name = adapter
        self.requested_base_revision = base_revision
        self.requested_adapter_revision = adapter_revision
        self.load_in_4bit = bool(load_in_4bit)
        self.batch_size = int(batch_size)
        self.label_mass_warning_threshold = float(label_mass_warning_threshold)
        self.use_prefix_cache = bool(use_prefix_cache)
        self._warned_label_mass = False

        cpu_runtime = str(device).startswith("cpu") or not torch.cuda.is_available()
        if self.load_in_4bit and cpu_runtime:
            raise RuntimeError("4-bit EXIT scoring requires CUDA; pass load_in_4bit=False for CPU")

        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model,
            use_fast=True,
            revision=base_revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        dtype = torch.float32 if cpu_runtime else torch.float16
        model_kwargs = {
            "revision": base_revision,
            "cache_dir": cache_dir,
            "local_files_only": local_files_only,
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
            # Avoid SDPA 4D padded attention_mask corruption observed on transformers 5.20.2.
            "attn_implementation": "eager",
        }
        if not cpu_runtime:
            model_kwargs["device_map"] = {"": device}
        if self.load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        self.base_model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
        if adapter:
            self.model = PeftModel.from_pretrained(
                self.base_model,
                adapter,
                revision=adapter_revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        else:
            self.model = self.base_model
        if cpu_runtime:
            self.model.to(device)
        self.model.eval()

        self.device = next(self.model.parameters()).device
        self._use_logits_to_keep = _supports_logits_to_keep(self.model)
        self._use_position_ids = _supports_forward_arg(self.model, "position_ids")
        self.yes_token_id = self._single_token_id("Yes")
        self.no_token_id = self._single_token_id("No")
        model_limit = self._resolve_model_limit()
        if max_input_tokens is not None and model_limit is not None:
            self.max_input_tokens = min(max_input_tokens, model_limit)
        else:
            self.max_input_tokens = max_input_tokens or model_limit

    def _single_token_id(self, label: str) -> int:
        ids = self.tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"EXIT expects {label!r} to be a single token, got {ids}")
        return ids[0]

    def _resolve_model_limit(self) -> int | None:
        limits = []
        model_limit = getattr(self.model.config, "max_position_embeddings", None)
        if isinstance(model_limit, int) and model_limit > 0:
            limits.append(model_limit)
        tok_limit = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(tok_limit, int) and 0 < tok_limit < 10**9:
            limits.append(tok_limit)
        return min(limits) if limits else None

    @property
    def metadata(self) -> dict:
        adapter_rev = None
        for cfg in getattr(self.model, "peft_config", {}).values():
            commit = getattr(cfg, "_commit_hash", None)
            if commit:
                adapter_rev = str(commit)
                break
        return {
            "base_model": self.base_model_name,
            "base_revision": getattr(getattr(self.base_model, "config", None), "_commit_hash", None)
            or self.requested_base_revision,
            "adapter": self.adapter_name,
            "adapter_revision": adapter_rev or self.requested_adapter_revision,
            "load_in_4bit": self.load_in_4bit,
            "compute_dtype": "float16" if self.device.type == "cuda" else "float32",
            "batch_size": self.batch_size,
            "device": str(self.device),
            "use_prefix_cache": self.use_prefix_cache,
            "attn_implementation": "eager",
        }

    def _logits_to_probs_and_margins(self, last_logits) -> list[tuple[float, float]]:
        torch = self._torch
        label_logits = last_logits[:, [self.yes_token_id, self.no_token_id]].float()
        probs = torch.softmax(label_logits, dim=1)[:, 0]
        margins = label_logits[:, 0] - label_logits[:, 1]
        if not self._warned_label_mass:
            mass = torch.exp(
                torch.logsumexp(label_logits, dim=1) - torch.logsumexp(last_logits.float(), dim=1)
            )
            if torch.any(mass < self.label_mass_warning_threshold):
                warnings.warn(
                    f"Low Yes/No probability mass ({mass.min().item():.4f})",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_label_mass = True
        return list(zip(probs.detach().cpu().tolist(), margins.detach().cpu().tolist()))

    def _logits_to_yes_probs(self, last_logits) -> list[float]:
        return [prob for prob, _margin in self._logits_to_probs_and_margins(last_logits)]

    def _score_full_triples_with_margins(
        self, triples: Sequence[tuple[str, str, str]]
    ) -> list[tuple[float, float]]:
        if not triples:
            return []
        torch = self._torch
        results: list[tuple[float, float]] = []
        autocast = (
            (lambda: torch.autocast(device_type="cuda", dtype=torch.float16))
            if self.device.type == "cuda"
            else nullcontext
        )
        for start in range(0, len(triples), self.batch_size):
            batch = triples[start : start + self.batch_size]
            prompts = [
                build_compression_prompt(q, ctx, sent)
                for q, ctx, sent in batch
            ]
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=False,
                return_attention_mask=True,
            )
            lengths = inputs["attention_mask"].sum(dim=1)
            if self.max_input_tokens is not None and torch.any(lengths > self.max_input_tokens):
                raise ValueError(
                    f"EXIT prompt length {int(lengths.max().item())} exceeds model limit {self.max_input_tokens}"
                )
            inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}
            with torch.inference_mode(), autocast():
                fwd_kwargs = dict(inputs)
                if getattr(self, "_use_position_ids", False) and "attention_mask" in inputs:
                    fwd_kwargs["position_ids"] = _left_pad_position_ids(inputs["attention_mask"])
                if getattr(self, "_use_logits_to_keep", False):
                    fwd_kwargs["logits_to_keep"] = 1
                logits = self.model(**fwd_kwargs).logits[:, -1, :]
                results.extend(self._logits_to_probs_and_margins(logits))
        return results

    def _score_full_triples(self, triples: Sequence[tuple[str, str, str]]) -> list[float]:
        return [prob for prob, _margin in self._score_full_triples_with_margins(triples)]

    def _score_prefix_group_with_margins(
        self,
        query: str,
        context: str,
        sentences: Sequence[str],
    ) -> list[tuple[float, float]]:
        torch = self._torch
        prefix_text = build_compression_prefix(query, context)
        suffix_texts = [build_compression_suffix(sent) for sent in sentences]

        prefix_enc = self.tokenizer(prefix_text, add_special_tokens=True, return_attention_mask=True)
        prefix_ids_list = list(prefix_enc["input_ids"])
        suffix_id_lists = [
            list(self.tokenizer(s, add_special_tokens=False)["input_ids"])
            for s in suffix_texts
        ]

        # Guarantee exact token-boundary equivalence with full-prompt tokenization.
        if not prefix_ids_list or any(not ids for ids in suffix_id_lists):
            return self._score_full_triples_with_margins([(query, context, sent) for sent in sentences])
        for s_text, s_ids in zip(suffix_texts, suffix_id_lists):
            full_ids = self.tokenizer(prefix_text + s_text, add_special_tokens=True)["input_ids"]
            if full_ids != prefix_ids_list + s_ids:
                return self._score_full_triples_with_margins([(query, context, sent) for sent in sentences])

        prefix_len = len(prefix_ids_list)
        max_total = prefix_len + max(len(ids) for ids in suffix_id_lists)
        if self.max_input_tokens is not None and max_total > self.max_input_tokens:
            raise ValueError(
                f"EXIT prompt length {max_total} exceeds model limit {self.max_input_tokens}"
            )

        autocast = (
            (lambda: torch.autocast(device_type="cuda", dtype=torch.float16))
            if self.device.type == "cuda"
            else nullcontext
        )
        prefix_ids = torch.tensor([prefix_ids_list], dtype=torch.long, device=self.device)
        prefix_mask = torch.ones((1, prefix_len), dtype=torch.long, device=self.device)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        with torch.inference_mode(), autocast():
            prefix_out = self.model(input_ids=prefix_ids, attention_mask=prefix_mask, use_cache=True)
            prefix_kv = prefix_out.past_key_values

        results: list[tuple[float, float]] = []
        for start in range(0, len(suffix_id_lists), self.batch_size):
            chunk = suffix_id_lists[start : start + self.batch_size]
            bsz = len(chunk)
            max_suffix_len = max(len(ids) for ids in chunk)
            suffix_ids = torch.full((bsz, max_suffix_len), pad_id, dtype=torch.long, device=self.device)
            suffix_mask = torch.zeros((bsz, max_suffix_len), dtype=torch.long, device=self.device)
            suffix_lengths = torch.empty((bsz,), dtype=torch.long, device=self.device)
            for row, ids in enumerate(chunk):
                row_len = len(ids)
                suffix_ids[row, :row_len] = torch.tensor(ids, dtype=torch.long, device=self.device)
                suffix_mask[row, :row_len] = 1
                suffix_lengths[row] = row_len

            full_mask = torch.cat(
                [torch.ones((bsz, prefix_len), dtype=torch.long, device=self.device), suffix_mask],
                dim=1,
            )
            cache_position = torch.arange(
                prefix_len, prefix_len + max_suffix_len, dtype=torch.long, device=self.device
            )
            position_ids = cache_position.unsqueeze(0).expand(bsz, max_suffix_len)
            chunk_kv = _repeat_past_key_values(prefix_kv, bsz)

            with torch.inference_mode(), autocast():
                out = self.model(
                    input_ids=suffix_ids,
                    attention_mask=full_mask,
                    position_ids=position_ids,
                    cache_position=cache_position,
                    past_key_values=chunk_kv,
                    use_cache=True,
                )
                row_idx = torch.arange(bsz, device=self.device)
                last_logits = out.logits[row_idx, suffix_lengths - 1, :]
                results.extend(self._logits_to_probs_and_margins(last_logits))
        return results

    def _score_prefix_group(
        self,
        query: str,
        context: str,
        sentences: Sequence[str],
    ) -> list[float]:
        return [prob for prob, _margin in self._score_prefix_group_with_margins(query, context, sentences)]

    def score_prompt_triples_with_margins(
        self, triples: Sequence[tuple[str, str, str]]
    ) -> list[tuple[float, float]]:
        if not triples:
            return []
        if not self.use_prefix_cache:
            return self._score_full_triples_with_margins(triples)

        groups: dict[tuple[str, str], list[int]] = {}
        for idx, (q, ctx, _sent) in enumerate(triples):
            groups.setdefault((q, ctx), []).append(idx)

        results: list[tuple[float, float]] = [(0.0, 0.0)] * len(triples)
        singleton_indices: list[int] = []
        for (q, ctx), indices in groups.items():
            if len(indices) >= 2:
                group_pairs = self._score_prefix_group_with_margins(
                    q, ctx, [triples[i][2] for i in indices]
                )
                for i, pair in zip(indices, group_pairs):
                    results[i] = pair
            else:
                singleton_indices.extend(indices)

        if singleton_indices:
            singleton_pairs = self._score_full_triples_with_margins(
                [triples[i] for i in singleton_indices]
            )
            for i, pair in zip(singleton_indices, singleton_pairs):
                results[i] = pair
        return results

    def score_prompt_triples(self, triples: Sequence[tuple[str, str, str]]) -> list[float]:
        return [prob for prob, _margin in self.score_prompt_triples_with_margins(triples)]

    def score_candidates(self, question: str, candidates: Sequence[SentenceCandidate]) -> list[float]:
        if not candidates:
            return []
        return self.score_prompt_triples(
            [(question, candidate.context, candidate.sentence) for candidate in candidates]
        )


def _load_saved_keys(save_scores_path: Path | None) -> set[tuple[str, tuple[str, ...]]]:
    saved_keys: set[tuple[str, tuple[str, ...]]] = set()
    if save_scores_path is not None:
        save_scores_path.parent.mkdir(parents=True, exist_ok=True)
        if save_scores_path.exists():
            with save_scores_path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        saved_keys.add(_cache_key(row["query"], row.get("doc_ids")))
    return saved_keys


def _append_score_row(
    save_scores_path: Path | None,
    saved_keys: set[tuple[str, tuple[str, ...]]],
    query: str,
    documents: Sequence[Document],
    candidates: Sequence[SentenceCandidate],
    scores: Sequence[float],
) -> None:
    if save_scores_path is None:
        return
    doc_ids = tuple(doc.id for doc in documents)
    key = _cache_key(query, doc_ids)
    if key in saved_keys:
        return
    saved_keys.add(key)
    payload = {
        "query": query,
        "doc_ids": list(doc_ids),
        "sentences": [c.sentence for c in candidates],
        "relevance_scores": [float(s) for s in scores],
        "document_indices": [c.document_index for c in candidates],
        "sentence_indices": [c.sentence_index for c in candidates],
    }
    with save_scores_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


class EXITMethod:
    """RAGPipeline-compatible callable: (question, list[Document]) -> str."""

    def __init__(
        self,
        scorer,
        config: EXITVariantConfig,
        *,
        sentence_splitter: Callable[[str], Iterable[str]] | None = None,
        splitter_name: str = "sentencizer",
        save_scores_path: str | Path | None = None,
        progress_every: int = 250,
    ) -> None:
        self.scorer = scorer
        self.config = config
        self.splitter_name = splitter_name
        self.sentence_splitter = sentence_splitter or make_spacy_splitter(splitter_name)
        self.save_scores_path = Path(save_scores_path) if save_scores_path is not None else None
        self._saved_keys = _load_saved_keys(self.save_scores_path)
        self._progress_every = int(progress_every)
        self._processed_count = 0
        self._started_at: float | None = None

    @property
    def method_config(self) -> dict:
        return {
            "mode": "live_scorer",
            "splitter": self.splitter_name,
            "variant": self.config.to_dict(),
            "scorer": getattr(self.scorer, "metadata", None),
        }

    def __call__(self, question: str, documents: list[Document]) -> str:
        if self._started_at is None:
            self._started_at = time.perf_counter()
        query = question.strip()
        candidates = prepare_candidates(documents, self.sentence_splitter)
        stage1_scores = self.scorer.score_candidates(query, candidates)
        scores, _ = apply_bridge_rescoring(query, candidates, stage1_scores, self.scorer, self.config)
        _append_score_row(self.save_scores_path, self._saved_keys, query, documents, candidates, scores)
        context, _, _ = assemble_context(candidates, scores, self.config)
        self._processed_count += 1
        if self._progress_every > 0 and self._processed_count % self._progress_every == 0:
            elapsed_m = (time.perf_counter() - self._started_at) / 60.0
            print(
                f"[EXIT] processed {self._processed_count} questions | elapsed {elapsed_m:.1f}m",
                file=sys.stderr,
                flush=True,
            )
        return context


def _cache_key(query: str, doc_ids: Sequence[str] | None) -> tuple[str, tuple[str, ...]]:
    return (query.strip(), tuple(str(d) for d in (doc_ids or ())))


class CachedScoreEXITMethod:
    """Replay pre-computed EXIT sentence scores inside RAGPipeline for fast ablations.

    Accepts JSONL written either by ``EXITMethod(save_scores_path=...)`` or by the
    earlier Kaggle ``compressed_repo.jsonl`` / ``compressed_hf.jsonl`` format
    (``query``, ``sentences``, ``relevance_scores``, ``sentence_keys``).
    """

    def __init__(
        self,
        cache_paths: str | Path | Sequence[str | Path],
        config: EXITVariantConfig,
        *,
        source_label: str = "cached_scores",
        bridge_scorer=None,
        save_scores_path: str | Path | None = None,
    ) -> None:
        if isinstance(cache_paths, (str, Path)):
            paths = [Path(cache_paths)]
        else:
            paths = [Path(p) for p in cache_paths]
        if not paths:
            raise ValueError("at least one score cache file is required")
        if config.bridge_rescore and bridge_scorer is None:
            raise ValueError("bridge_rescore requires a live bridge_scorer")
        self.cache_paths = paths
        self.config = config
        self.source_label = source_label
        self.bridge_scorer = bridge_scorer
        self.save_scores_path = Path(save_scores_path) if save_scores_path is not None else None
        self._saved_keys = _load_saved_keys(self.save_scores_path)
        self._by_exact: dict[tuple[str, tuple[str, ...]], tuple[list[str], list[float], list[int]]] = {}
        self._by_query: dict[str, tuple[list[str], list[float], list[int]]] = {}
        self._ambiguous_queries: set[str] = set()
        self._load()

    def _load(self) -> None:
        for path in self.cache_paths:
            with path.open(encoding="utf-8-sig") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    query = str(row.get("query", row.get("question", ""))).strip()
                    sentences = [str(s) for s in row["sentences"]]
                    scores = [float(s) for s in row["relevance_scores"]]
                    if "document_indices" in row:
                        doc_indices = [int(i) for i in row["document_indices"]]
                    elif "sentence_keys" in row:
                        doc_indices = [int(k[0]) for k in row["sentence_keys"]]
                    else:
                        raise ValueError(
                            f"{path}:line {line_number}: expected 'document_indices' or 'sentence_keys'"
                        )
                    if not (len(sentences) == len(scores) == len(doc_indices)):
                        raise ValueError(f"{path}:line {line_number}: misaligned sentences/scores/document_indices")
                    if any(doc_idx < 0 for doc_idx in doc_indices):
                        raise ValueError(f"{path}:line {line_number}: document_indices must be nonnegative")
                    entry = (sentences, scores, doc_indices)
                    if "doc_ids" in row and row["doc_ids"]:
                        self._by_exact[_cache_key(query, row["doc_ids"])] = entry
                    if query in self._by_query and self._by_query[query] != entry:
                        self._ambiguous_queries.add(query)
                    else:
                        self._by_query[query] = entry

    @property
    def method_config(self) -> dict:
        cfg = {
            "mode": "cached_scores",
            "source_label": self.source_label,
            "cache_files": [path.name for path in self.cache_paths],
            "variant": self.config.to_dict(),
        }
        if self.bridge_scorer is not None:
            cfg["bridge_scorer"] = getattr(self.bridge_scorer, "metadata", None)
        return cfg

    def __call__(self, question: str, documents: list[Document]) -> str:
        query = question.strip()
        exact = self._by_exact.get(_cache_key(query, [doc.id for doc in documents]))
        if exact is not None:
            sentences, scores, doc_indices = exact
        else:
            if query in self._ambiguous_queries or query not in self._by_query:
                raise ValueError(f"no unique cached EXIT scores found for question {query!r}")
            sentences, scores, doc_indices = self._by_query[query]

        sent_counter: dict[int, int] = {}
        candidates: list[SentenceCandidate] = []
        filtered_scores: list[float] = []
        for sentence, score, doc_idx in zip(sentences, scores, doc_indices):
            if doc_idx >= len(documents):
                continue
            sent_idx = sent_counter.get(doc_idx, 0)
            sent_counter[doc_idx] = sent_idx + 1
            title = (documents[doc_idx].title or "").strip()
            doc_text = documents[doc_idx].text.strip()
            context = f"{title}\n{doc_text}" if title else doc_text
            candidates.append(
                SentenceCandidate(
                    document_index=doc_idx,
                    sentence_index=sent_idx,
                    title=title,
                    context=context,
                    sentence=sentence,
                )
            )
            filtered_scores.append(score)

        if self.config.bridge_rescore:
            final_scores, _ = apply_bridge_rescoring(
                query, candidates, filtered_scores, self.bridge_scorer, self.config
            )
        else:
            final_scores = filtered_scores

        _append_score_row(self.save_scores_path, self._saved_keys, query, documents, candidates, final_scores)
        context, _, _ = assemble_context(candidates, final_scores, self.config)
        return context

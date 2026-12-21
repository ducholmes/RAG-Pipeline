"""Distractor-aware and counterfactual Reader-utility data pipeline for EXIT.

Pure-Python module at import time: ``torch``, ``transformers``, and ``datasets``
are imported lazily only when GPU scoring or Hugging Face dataset loading runs.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import warnings

from .core import (
    VARIANT_PRESETS,
    SentenceCandidate,
    assemble_context,
)


@dataclass(frozen=True)
class HotpotParagraph:
    """One HotpotQA paragraph with original sentence indices preserved."""

    doc_index: int
    title: str
    sentences: tuple[tuple[int, str], ...]
    text: str
    context: str
    is_gold: bool


@dataclass(frozen=True)
class HotpotTrainExample:
    """Normalized HotpotQA example independent of HF or raw JSON schema."""

    query_id: str
    question: str
    answer: str
    paragraphs: tuple[HotpotParagraph, ...]
    supporting_facts: tuple[tuple[str, int], ...]


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _extract_query_id(raw: Mapping[str, Any]) -> str:
    raw_id = raw.get("_id", raw.get("id"))
    if raw_id is not None and str(raw_id).strip():
        return str(raw_id).strip()
    digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "question": raw.get("question"),
                "answer": raw.get("answer"),
                "context": raw.get("context"),
            }
        )
    ).hexdigest()
    return f"sha256:{digest[:24]}"


def _parse_supporting_facts(raw_sf: Any) -> list[tuple[str, int]]:
    if not raw_sf:
        return []
    if isinstance(raw_sf, Mapping):
        titles = raw_sf.get("title") or []
        sent_ids = raw_sf.get("sent_id") or []
        return [(str(t), int(i)) for t, i in zip(titles, sent_ids)]
    if isinstance(raw_sf, Sequence) and not isinstance(raw_sf, (str, bytes)):
        out: list[tuple[str, int]] = []
        for item in raw_sf:
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
                out.append((str(item[0]), int(item[1])))
        return out
    raise ValueError(f"unsupported supporting_facts format: {type(raw_sf).__name__}")


def _parse_context(raw_ctx: Any) -> list[tuple[str, list[str]]]:
    if not raw_ctx:
        return []
    if isinstance(raw_ctx, Mapping):
        titles = raw_ctx.get("title") or []
        sent_lists = raw_ctx.get("sentences") or []
        return [(str(t), [str(s) for s in sents]) for t, sents in zip(titles, sent_lists)]
    if isinstance(raw_ctx, Sequence) and not isinstance(raw_ctx, (str, bytes)):
        out: list[tuple[str, list[str]]] = []
        for item in raw_ctx:
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
                out.append((str(item[0]), [str(s) for s in item[1]]))
        return out
    raise ValueError(f"unsupported context format: {type(raw_ctx).__name__}")


def normalize_hotpot_example(raw: Mapping[str, Any]) -> HotpotTrainExample | None:
    """Normalize either HF ``hotpotqa/hotpot_qa`` or raw HotpotQA JSON rows."""
    question = str(raw.get("question", "")).strip()
    answer = str(raw.get("answer", "")).strip()
    if not question or not answer:
        return None

    sf_list = _parse_supporting_facts(raw.get("supporting_facts"))
    sf_titles = {title for title, _ in sf_list}
    raw_paragraphs = _parse_context(raw.get("context"))
    if not raw_paragraphs:
        return None

    paragraphs: list[HotpotParagraph] = []
    for raw_title, raw_sentences in raw_paragraphs:
        title = raw_title.strip()
        indexed_sents: list[tuple[int, str]] = []
        for orig_idx, raw_sent in enumerate(raw_sentences):
            sent = raw_sent.strip()
            if sent:
                indexed_sents.append((orig_idx, sent))
        if not indexed_sents:
            continue
        text = " ".join(sent for _, sent in indexed_sents)
        context = f"{title}\n{text}" if title else text
        is_gold = (raw_title in sf_titles) or (title in sf_titles)
        paragraphs.append(
            HotpotParagraph(
                doc_index=len(paragraphs),
                title=title,
                sentences=tuple(indexed_sents),
                text=text,
                context=context,
                is_gold=is_gold,
            )
        )

    if not paragraphs:
        return None

    # Canonicalize supporting fact titles to stripped form matching paragraphs.
    sf_canon = tuple((title.strip(), sent_id) for title, sent_id in sf_list)
    return HotpotTrainExample(
        query_id=_extract_query_id(raw),
        question=question,
        answer=answer,
        paragraphs=tuple(paragraphs),
        supporting_facts=sf_canon,
    )


def load_hotpot_train_examples(
    *,
    input_path: str | Path | None = None,
    hf_dataset: str = "hotpotqa/hotpot_qa",
    hf_config: str = "distractor",
    hf_split: str = "train",
    cache_dir: str | None = None,
    allow_non_train_split: bool = False,
) -> list[HotpotTrainExample]:
    """Load HotpotQA training examples with an anti-leakage guard on HF splits."""
    if input_path is not None:
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f"{path}: input file does not exist")
        raw_text = path.read_text(encoding="utf-8-sig").strip()
        if not raw_text:
            return []
        if raw_text.startswith("["):
            rows = json.loads(raw_text)
        else:
            rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        if hf_split != "train" and not allow_non_train_split:
            raise ValueError(
                f"Refusing to load non-train split {hf_split!r} for utility training to prevent dev leakage. "
                "Pass allow_non_train_split=True only for controlled debugging."
            )
        from datasets import load_dataset

        rows = load_dataset(hf_dataset, hf_config, split=hf_split, cache_dir=cache_dir)

    examples: list[HotpotTrainExample] = []
    for row in rows:
        normalized = normalize_hotpot_example(row)
        if normalized is not None:
            examples.append(normalized)
    return examples


def _split_selected_examples(
    selected: list[HotpotTrainExample],
    val_ratio: float,
) -> tuple[list[HotpotTrainExample], list[HotpotTrainExample]]:
    if val_ratio == 0.0 or len(selected) < 2:
        return selected, []
    val_count = max(1, int(round(len(selected) * val_ratio)))
    val_count = min(val_count, len(selected) - 1)
    val_examples = selected[:val_count]
    train_examples = selected[val_count:]
    return train_examples, val_examples


def _query_rank_key(query_id: str, seed: int) -> tuple[str, str]:
    return (hashlib.sha256(f"{seed}\0{query_id}".encode("utf-8")).hexdigest(), query_id)


def sample_and_split_queries(
    examples: Sequence[HotpotTrainExample],
    *,
    num_queries: int,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[HotpotTrainExample], list[HotpotTrainExample]]:
    """Deterministically deduplicate, subsample, and split at query level."""
    if num_queries < 1:
        raise ValueError("num_queries must be >= 1")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")

    by_id: dict[str, HotpotTrainExample] = {}
    for ex in examples:
        if ex.query_id not in by_id:
            by_id[ex.query_id] = ex

    ranked = sorted(by_id.values(), key=lambda ex: _query_rank_key(ex.query_id, seed))
    selected = ranked[: min(num_queries, len(ranked))]
    return _split_selected_examples(selected, val_ratio)


def load_and_sample_hotpot_train_examples(
    *,
    input_path: str | Path | None = None,
    hf_dataset: str = "hotpotqa/hotpot_qa",
    hf_config: str = "distractor",
    hf_split: str = "train",
    num_queries: int = 1000,
    val_ratio: float = 0.1,
    seed: int = 42,
    cache_dir: str | None = None,
    allow_non_train_split: bool = False,
) -> tuple[list[HotpotTrainExample], list[HotpotTrainExample]]:
    """Load and deterministically sample HotpotQA without materializing all 90K rows in RAM."""
    if num_queries < 1:
        raise ValueError("num_queries must be >= 1")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")

    if input_path is not None:
        examples = load_hotpot_train_examples(input_path=input_path)
        return sample_and_split_queries(
            examples,
            num_queries=num_queries,
            val_ratio=val_ratio,
            seed=seed,
        )

    if hf_split != "train" and not allow_non_train_split:
        raise ValueError(
            f"Refusing to load non-train split {hf_split!r} for utility training to prevent dev leakage. "
            "Pass allow_non_train_split=True only for controlled debugging."
        )
    from datasets import load_dataset

    ds = load_dataset(hf_dataset, hf_config, split=hf_split, cache_dir=cache_dir)
    col_names = set(getattr(ds, "column_names", None) or ())
    id_col = "id" if "id" in col_names else ("_id" if "_id" in col_names else None)

    if id_col is None:
        examples = []
        for row in ds:
            normalized = normalize_hotpot_example(row)
            if normalized is not None:
                examples.append(normalized)
        del ds
        gc.collect()
        return sample_and_split_queries(
            examples,
            num_queries=num_queries,
            val_ratio=val_ratio,
            seed=seed,
        )

    # Read only the lightweight ID column so we normalize strictly the sampled rows.
    raw_ids = ds[id_col]
    ranked: list[tuple[str, str, int]] = []
    seen_ids: set[str] = set()
    for idx, raw_id in enumerate(raw_ids):
        if raw_id is None:
            continue
        qid = str(raw_id).strip()
        if not qid or qid in seen_ids:
            continue
        seen_ids.add(qid)
        digest, _ = _query_rank_key(qid, seed)
        ranked.append((digest, qid, idx))
    ranked.sort()

    selected: list[HotpotTrainExample] = []
    for _digest, _qid, idx in ranked:
        normalized = normalize_hotpot_example(ds[idx])
        if normalized is not None:
            selected.append(normalized)
            if len(selected) >= num_queries:
                break

    del ds, raw_ids, ranked, seen_ids
    gc.collect()
    return _split_selected_examples(selected, val_ratio)


def load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with p.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def _log_stage_progress(
    stage_label: str,
    done: int,
    total: int,
    processed_new: int,
    started_at: float,
    progress_every: int,
) -> None:
    if progress_every <= 0 or total < progress_every:
        return
    if done % progress_every != 0 and done != total:
        return
    elapsed_s = time.perf_counter() - started_at
    elapsed_m = elapsed_s / 60.0
    if processed_new > 0:
        eta_m = ((elapsed_s / processed_new) * (total - done)) / 60.0
    else:
        eta_m = 0.0
    pct = 100.0 * done / total if total else 100.0
    print(
        f"[{stage_label}] {done}/{total} ({pct:.1f}%) | elapsed {elapsed_m:.1f}m | ETA {eta_m:.1f}m",
        flush=True,
    )


def score_examples_with_reference_exit(
    train_examples: Sequence[HotpotTrainExample],
    val_examples: Sequence[HotpotTrainExample],
    scorer,
    *,
    output_path: str | Path | None = None,
    resume: bool = False,
    progress_every: int = 200,
) -> list[dict[str, Any]]:
    """Run frozen EXIT scorer over every sentence of train/val HotpotQA queries."""
    out_path = Path(output_path) if output_path is not None else None
    existing_by_id: dict[str, dict[str, Any]] = {}
    if out_path is not None and resume and out_path.exists():
        for row in load_jsonl_records(out_path):
            existing_by_id[str(row["query_id"])] = row
    elif out_path is not None and not resume and out_path.exists():
        out_path.unlink()

    all_tagged: list[tuple[str, HotpotTrainExample]] = [
        ("train", ex) for ex in train_examples
    ] + [("val", ex) for ex in val_examples]

    total = len(all_tagged)
    started_at = time.perf_counter()
    done = 0
    processed_new = 0
    records: list[dict[str, Any]] = []
    for split_name, ex in all_tagged:
        if ex.query_id in existing_by_id:
            records.append(existing_by_id[ex.query_id])
            done += 1
            _log_stage_progress("Stage 1", done, total, processed_new, started_at, progress_every)
            continue

        sf_set = set(ex.supporting_facts)
        triples: list[tuple[str, str, str]] = []
        triple_meta: list[tuple[int, int, str, bool]] = []
        for para in ex.paragraphs:
            for sent_idx, sent_text in para.sentences:
                is_supp = (para.title, sent_idx) in sf_set
                triples.append((ex.question, para.context, sent_text))
                triple_meta.append((para.doc_index, sent_idx, sent_text, is_supp))

        pairs = scorer.score_prompt_triples_with_margins(triples)
        if len(pairs) != len(triples):
            raise RuntimeError("scorer returned mismatched number of probability/margin pairs")

        para_sentences: dict[int, list[dict[str, Any]]] = {p.doc_index: [] for p in ex.paragraphs}
        for (doc_idx, sent_idx, sent_text, is_supp), (prob, margin) in zip(triple_meta, pairs):
            para_sentences[doc_idx].append(
                {
                    "sent_index": sent_idx,
                    "text": sent_text,
                    "is_supporting": is_supp,
                    "ref_prob": float(prob),
                    "ref_margin": float(margin),
                }
            )

        record = {
            "query_id": ex.query_id,
            "split": split_name,
            "question": ex.question,
            "answer": ex.answer,
            "paragraphs": [
                {
                    "doc_index": para.doc_index,
                    "title": para.title,
                    "is_gold": para.is_gold,
                    "sentences": para_sentences[para.doc_index],
                }
                for para in ex.paragraphs
            ],
        }
        if out_path is not None:
            _append_jsonl(out_path, record)
        records.append(record)
        done += 1
        processed_new += 1
        _log_stage_progress("Stage 1", done, total, processed_new, started_at, progress_every)
    return records


def _resolve_pad_token_id(model, tokenizer) -> int:
    saved = getattr(model, "generation_config", None)
    eos = getattr(saved, "eos_token_id", None) if saved is not None else None
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    pad = getattr(saved, "pad_token_id", None) if saved is not None else None
    if pad is None:
        pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        if isinstance(eos, (list, tuple)):
            pad = eos[0] if eos else None
        else:
            pad = eos
    if pad is None:
        raise ValueError("tokenizer/model must define a pad or EOS token ID")
    return int(pad)


class ReaderAnswerLogProbScorer:
    """Fast single-forward-pass mean log P_reader(answer | query, context) scorer."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        device: str = "cuda:0",
        dtype: str = "float16",
        batch_size: int = 8,
        prompt_template: str | None = None,
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("dtype must be 'float32', 'float16', or 'bfloat16'")

        import torch
        import torch.nn.functional as F
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        from rag_pipeline.reader.prompts import QA_PROMPT_TEMPLATE

        self._torch = torch
        self._F = F
        self.batch_size = int(batch_size)
        self.prompt_template = prompt_template or QA_PROMPT_TEMPLATE

        selected = torch.device(device)
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested for ReaderAnswerLogProbScorer but is not available")
        if dtype in {"float16", "bfloat16"} and selected.type != "cuda":
            raise ValueError(f"{dtype} requires a CUDA device; use float32 on CPU")

        torch_dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype]
        self.device = selected
        self.dtype = dtype
        self.torch_dtype = torch_dtype

        source = {
            "revision": revision,
            "cache_dir": str(cache_dir) if cache_dir is not None else None,
            "local_files_only": local_files_only,
        }
        config = AutoConfig.from_pretrained(model_name_or_path, **source)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **source)
        self.chat_template = self.tokenizer.get_chat_template()
        limits = [getattr(config, "max_position_embeddings", None), self.tokenizer.model_max_length]
        limits = [
            int(v) for v in limits if isinstance(v, Integral) and not isinstance(v, bool) and 0 < v < 10**9
        ]
        self.max_context_length = min(limits) if limits else 8192

        model_kwargs: dict[str, Any] = {
            "config": config,
            "torch_dtype": torch_dtype,
            "low_cpu_mem_usage": True,
            **source,
        }
        if self.device.type == "cuda":
            model_kwargs["device_map"] = {"": str(self.device)}
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
        if self.device.type == "cpu":
            self.model.to(self.device)
        self.model.eval()
        self.pad_token_id = _resolve_pad_token_id(self.model, self.tokenizer)
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            self.tokenizer.pad_token_id = self.pad_token_id

    def format_prompt(self, question: str, context: str) -> str:
        from rag_pipeline.reader.prompts import build_qa_prompt

        content = build_qa_prompt(question, context, self.prompt_template)
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            chat_template=self.chat_template,
            tokenize=False,
            add_generation_prompt=True,
        )

    def _encode_pair(self, question: str, context: str, gold_answer: str) -> tuple[list[int], list[int]]:
        prompt_text = self.format_prompt(question, context)
        prompt_ids = list(self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        answer_ids = list(self.tokenizer(gold_answer.strip(), add_special_tokens=False)["input_ids"])
        if not prompt_ids:
            raise ValueError("tokenized reader prompt is empty")
        if not answer_ids:
            raise ValueError(f"tokenized gold answer is empty: {gold_answer!r}")
        total = len(prompt_ids) + len(answer_ids)
        if total > self.max_context_length:
            overflow = total - self.max_context_length
            if overflow >= len(prompt_ids):
                raise ValueError(
                    f"gold answer alone ({len(answer_ids)} tokens) exceeds max_context_length={self.max_context_length}"
                )
            warnings.warn(
                f"Reader prompt+answer ({total}) exceeds max_context_length ({self.max_context_length}); "
                f"left-truncating {overflow} prompt tokens",
                RuntimeWarning,
                stacklevel=2,
            )
            prompt_ids = prompt_ids[overflow:]
        return prompt_ids, answer_ids

    def score_batch(self, items: Sequence[tuple[str, str, str]]) -> list[float]:
        """Return mean log-prob per answer token for each (question, context, gold_answer)."""
        if not items:
            return []
        torch = self._torch
        F = self._F
        encoded = [self._encode_pair(q, ctx, ans) for q, ctx, ans in items]
        scores = [0.0] * len(encoded)

        # Sort by sequence length to minimize right-padding waste inside each mini-batch.
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]) + len(encoded[i][1]))
        autocast = (
            (lambda: torch.autocast(device_type="cuda", dtype=self.torch_dtype))
            if self.device.type == "cuda"
            else nullcontext
        )

        for start in range(0, len(order), self.batch_size):
            batch_indices = order[start : start + self.batch_size]
            seqs = [encoded[i][0] + encoded[i][1] for i in batch_indices]
            prompt_lens = [len(encoded[i][0]) for i in batch_indices]
            answer_lens = [len(encoded[i][1]) for i in batch_indices]
            max_len = max(len(s) for s in seqs)

            input_ids = torch.full((len(seqs), max_len), self.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
            for row, seq in enumerate(seqs):
                seq_len = len(seq)
                input_ids[row, :seq_len] = torch.tensor(seq, dtype=torch.long)
                attention_mask[row, :seq_len] = 1

            input_ids = input_ids.to(self.device, non_blocking=True)
            attention_mask = attention_mask.to(self.device, non_blocking=True)

            with torch.inference_mode(), autocast():
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits

            for row, (orig_idx, p_len, a_len) in enumerate(zip(batch_indices, prompt_lens, answer_lens)):
                pred_logits = logits[row, p_len - 1 : p_len + a_len - 1, :].float()
                target_ids = input_ids[row, p_len : p_len + a_len]
                log_probs = F.log_softmax(pred_logits, dim=-1)
                tok_lp = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
                scores[orig_idx] = float(tok_lp.mean().item())
        return scores


def _record_to_candidates_and_probs(
    record: Mapping[str, Any],
) -> tuple[list[SentenceCandidate], list[float], dict[int, bool]]:
    candidates: list[SentenceCandidate] = []
    probs: list[float] = []
    doc_is_gold: dict[int, bool] = {}
    for para in record["paragraphs"]:
        doc_idx = int(para["doc_index"])
        title = str(para.get("title", "")).strip()
        is_gold = bool(para["is_gold"])
        doc_is_gold[doc_idx] = is_gold
        sents = para["sentences"]
        body = " ".join(str(s["text"]).strip() for s in sents if str(s["text"]).strip())
        context = f"{title}\n{body}" if title else body
        for s in sents:
            candidates.append(
                SentenceCandidate(
                    document_index=doc_idx,
                    sentence_index=int(s["sent_index"]),
                    title=title,
                    context=context,
                    sentence=str(s["text"]).strip(),
                )
            )
            probs.append(float(s["ref_prob"]))
    return candidates, probs, doc_is_gold


def compute_counterfactual_utilities(
    ref_records: Sequence[Mapping[str, Any]],
    reader_scorer,
    *,
    output_path: str | Path | None = None,
    resume: bool = False,
    threshold: float = 0.5,
    progress_every: int = 200,
) -> list[dict[str, Any]]:
    """Compute Leave-One-Doc-Out toxicity/essentiality and Add-Gold gain via Reader log-prob."""
    out_path = Path(output_path) if output_path is not None else None
    existing_by_id: dict[str, dict[str, Any]] = {}
    if out_path is not None and resume and out_path.exists():
        for row in load_jsonl_records(out_path):
            existing_by_id[str(row["query_id"])] = row
    elif out_path is not None and not resume and out_path.exists():
        out_path.unlink()

    base_cfg = VARIANT_PRESETS["exit_title_dedup"]
    if threshold != base_cfg.threshold:
        from dataclasses import replace

        cfg = replace(base_cfg, threshold=threshold)
    else:
        cfg = base_cfg

    total = len(ref_records)
    started_at = time.perf_counter()
    done = 0
    processed_new = 0
    annotated: list[dict[str, Any]] = []
    for record in ref_records:
        qid = str(record["query_id"])
        if qid in existing_by_id:
            annotated.append(existing_by_id[qid])
            done += 1
            _log_stage_progress("Stage 2", done, total, processed_new, started_at, progress_every)
            continue

        question = str(record["question"])
        answer = str(record["answer"])
        candidates, probs, doc_is_gold = _record_to_candidates_and_probs(record)

        base_context, selections, _ = assemble_context(candidates, probs, cfg)
        selected_docs = sorted({c.document_index for c, kept in zip(candidates, selections) if kept})

        # Map supporting sentences per gold paragraph for missed-gold add tests.
        supp_lookup: dict[tuple[int, int], bool] = {}
        for para in record["paragraphs"]:
            d_idx = int(para["doc_index"])
            for s in para["sentences"]:
                supp_lookup[(d_idx, int(s["sent_index"]))] = bool(s["is_supporting"])

        missed_gold_docs = sorted(
            {
                c.document_index
                for c, prob in zip(candidates, probs)
                if doc_is_gold.get(c.document_index, False)
                and supp_lookup.get((c.document_index, c.sentence_index), False)
                and prob < threshold
            }
        )

        tags: list[tuple[str, int | None]] = [("base", None)]
        batch_items: list[tuple[str, str, str]] = [(question, base_context, answer)]

        for doc_idx in selected_docs:
            mod_probs = [
                0.0 if c.document_index == doc_idx else p
                for c, p in zip(candidates, probs)
            ]
            ctx_drop, _, _ = assemble_context(candidates, mod_probs, cfg)
            tags.append(("drop", doc_idx))
            batch_items.append((question, ctx_drop, answer))

        for g_idx in missed_gold_docs:
            mod_probs = [
                1.0
                if (c.document_index == g_idx and supp_lookup.get((c.document_index, c.sentence_index), False))
                else p
                for c, p in zip(candidates, probs)
            ]
            ctx_add, _, _ = assemble_context(candidates, mod_probs, cfg)
            tags.append(("add_gold", g_idx))
            batch_items.append((question, ctx_add, answer))

        logprobs = reader_scorer.score_batch(batch_items)
        base_lp = float(logprobs[0])

        selected_set = set(selected_docs)
        doc_utilities: dict[str, dict[str, Any]] = {
            str(d_idx): {
                "is_gold": bool(doc_is_gold[d_idx]),
                "was_selected": d_idx in selected_set,
                "delta_u": 0.0,
                "toxicity": 0.0,
                "essentiality": 0.0,
                "add_gain": 0.0,
            }
            for d_idx in sorted(doc_is_gold)
        }
        for (kind, doc_idx), lp in zip(tags[1:], logprobs[1:]):
            entry = doc_utilities[str(doc_idx)]
            if kind == "drop":
                delta_u = base_lp - float(lp)
                entry["delta_u"] = delta_u
                if entry["is_gold"]:
                    entry["essentiality"] = max(0.0, delta_u)
                else:
                    entry["toxicity"] = max(0.0, -delta_u)
            elif kind == "add_gold":
                entry["add_gain"] = max(0.0, float(lp) - base_lp)

        new_row = dict(record)
        new_row["base_logprob"] = base_lp
        new_row["doc_utilities"] = doc_utilities
        if out_path is not None:
            _append_jsonl(out_path, new_row)
        annotated.append(new_row)
        done += 1
        processed_new += 1
        _log_stage_progress("Stage 2", done, total, processed_new, started_at, progress_every)
    return annotated


def build_training_groups(
    records: Sequence[Mapping[str, Any]],
    *,
    mode: str = "utility_dpo",
    threshold: float = 0.5,
    gold_hneg_ratio: float = 0.35,
    dneg_ratio: float = 0.65,
    max_sents_per_query: int = 12,
    max_pairs_per_query: int = 6,
    pos_base_weight: float = 1.25,
    alpha_pos: float = 2.0,
    alpha_neg: float = 1.5,
    alpha_pair: float = 1.5,
    u_max: float = 2.0,
    toxic_eps: float = 0.02,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build balanced query-grouped training/validation rows for A1 (sft) or A2 (utility_dpo)."""
    if mode not in {"sft", "utility_dpo"}:
        raise ValueError(f"mode must be 'sft' or 'utility_dpo', got {mode!r}")

    train_groups: list[dict[str, Any]] = []
    val_groups: list[dict[str, Any]] = []

    stats = {
        "mode": mode,
        "train_queries": 0,
        "val_queries": 0,
        "total_sents": 0,
        "pos_sents": 0,
        "gold_hneg_sents": 0,
        "distractor_neg_sents": 0,
        "toxic_distractor_sents": 0,
        "total_pairs": 0,
        "ref_prob_sums": {"pos": 0.0, "gold_hneg": 0.0, "distractor_neg": 0.0},
    }

    for record in records:
        doc_utils = record.get("doc_utilities") or {}
        question = str(record["question"]).strip()
        pos_pool: list[dict[str, Any]] = []
        gold_hneg_pool: list[dict[str, Any]] = []
        dneg_pool: list[dict[str, Any]] = []

        for para in record["paragraphs"]:
            d_idx = int(para["doc_index"])
            title = str(para.get("title", "")).strip()
            is_gold = bool(para["is_gold"])
            sents = para["sentences"]
            body = " ".join(str(s["text"]).strip() for s in sents if str(s["text"]).strip())
            context = f"{title}\n{body}" if title else body
            util = doc_utils.get(str(d_idx)) or {}
            toxicity = float(util.get("toxicity", 0.0))
            essentiality = float(util.get("essentiality", 0.0))
            add_gain = float(util.get("add_gain", 0.0))

            for s in sents:
                ref_prob = float(s["ref_prob"])
                ref_margin = float(s["ref_margin"])
                is_supp = bool(s["is_supporting"])
                item = {
                    "doc_index": d_idx,
                    "sent_index": int(s["sent_index"]),
                    "context": context,
                    "sentence": str(s["text"]).strip(),
                    "ref_prob": ref_prob,
                    "ref_margin": ref_margin,
                    "toxicity": toxicity,
                    "essentiality": essentiality,
                    "add_gain": add_gain,
                }
                if is_supp:
                    item["kind"] = "pos"
                    item["label"] = 1
                    pos_pool.append(item)
                elif is_gold:
                    item["kind"] = "gold_hneg"
                    item["label"] = 0
                    gold_hneg_pool.append(item)
                else:
                    # Attribute doc-level toxicity only to sentences EXIT actually selected.
                    item["toxicity"] = toxicity if ref_prob >= threshold else 0.0
                    item["kind"] = "distractor_neg"
                    item["label"] = 0
                    dneg_pool.append(item)

        if not pos_pool:
            continue

        # Sort hard candidates first.
        pos_pool.sort(key=lambda x: (x["ref_prob"] < threshold, x["add_gain"], -x["ref_prob"]), reverse=True)
        gold_hneg_pool.sort(key=lambda x: x["ref_prob"], reverse=True)
        if mode == "utility_dpo":
            dneg_pool.sort(
                key=lambda x: (x["toxicity"] > toxic_eps, x["toxicity"], x["ref_prob"]),
                reverse=True,
            )
        else:
            dneg_pool.sort(key=lambda x: x["ref_prob"], reverse=True)

        selected_pos = pos_pool[:max_sents_per_query]
        remaining = max_sents_per_query - len(selected_pos)
        n_pos = len(selected_pos)

        total_neg_ratio = max(0.0, gold_hneg_ratio + dneg_ratio)
        neg_budget = (
            min(remaining, max(1, int(round(total_neg_ratio * n_pos))))
            if total_neg_ratio > 0 and remaining > 0
            else 0
        )
        dneg_share = (dneg_ratio / total_neg_ratio) if total_neg_ratio > 0 else 0.0
        base_dneg = (
            max(1, int(round(neg_budget * dneg_share)))
            if (dneg_ratio > 0 and neg_budget > 0)
            else 0
        )
        if mode == "utility_dpo":
            n_toxic = sum(1 for x in dneg_pool if x["toxicity"] > toxic_eps)
            want_dneg = min(len(dneg_pool), neg_budget, max(base_dneg, n_toxic))
        else:
            want_dneg = min(len(dneg_pool), neg_budget, base_dneg)

        take_dneg = want_dneg
        take_gold_hneg = min(len(gold_hneg_pool), neg_budget - take_dneg)
        if take_dneg + take_gold_hneg < neg_budget:
            take_dneg = min(len(dneg_pool), neg_budget - take_gold_hneg)
        selected_gold_hneg = gold_hneg_pool[:take_gold_hneg]
        selected_dneg = dneg_pool[:take_dneg]

        items: list[dict[str, Any]] = []
        pos_indices: list[int] = []
        dneg_indices: list[int] = []

        for raw_item in selected_pos + selected_gold_hneg + selected_dneg:
            kind = raw_item["kind"]
            sent_toxicity = raw_item["toxicity"] if kind == "distractor_neg" else 0.0
            if mode == "utility_dpo":
                if kind == "pos":
                    bonus = (
                        raw_item["add_gain"]
                        if raw_item["ref_prob"] < threshold
                        else 0.5 * raw_item["essentiality"]
                    )
                    weight = pos_base_weight + alpha_pos * min(u_max, max(0.0, bonus))
                elif kind == "distractor_neg":
                    weight = 1.0 + alpha_neg * min(u_max, max(0.0, sent_toxicity))
                else:
                    weight = 1.0
            else:
                weight = 1.0

            idx = len(items)
            if kind == "pos":
                pos_indices.append(idx)
            elif kind == "distractor_neg":
                dneg_indices.append(idx)

            items.append(
                {
                    "context": raw_item["context"],
                    "sentence": raw_item["sentence"],
                    "label": raw_item["label"],
                    "kind": kind,
                    "ref_prob": raw_item["ref_prob"],
                    "ref_margin": raw_item["ref_margin"],
                    "weight": float(weight),
                    "toxicity": sent_toxicity,
                }
            )
            stats["total_sents"] += 1
            stats[f"{kind}_sents"] += 1
            stats["ref_prob_sums"][kind] += raw_item["ref_prob"]
            if kind == "distractor_neg" and sent_toxicity > toxic_eps:
                stats["toxic_distractor_sents"] += 1

        pairs: list[list[int]] = []
        pair_weights: list[float] = []
        if mode == "utility_dpo" and pos_indices and dneg_indices:
            # Pair positives with the highest-toxicity / highest-ref-prob distractor negatives.
            candidate_pairs: list[tuple[float, float, int, int]] = []
            for p_idx in pos_indices:
                for n_idx in dneg_indices:
                    tox = items[n_idx]["toxicity"]
                    hard = items[n_idx]["ref_prob"]
                    candidate_pairs.append((tox, hard, p_idx, n_idx))
            candidate_pairs.sort(key=lambda t: (t[0] > toxic_eps, t[0], t[1]), reverse=True)
            for tox, _hard, p_idx, n_idx in candidate_pairs[:max_pairs_per_query]:
                pairs.append([p_idx, n_idx])
                pair_weights.append(float(1.0 + alpha_pair * min(u_max, max(0.0, tox))))

        group = {
            "query_id": str(record["query_id"]),
            "split": str(record.get("split", "train")),
            "question": question,
            "items": items,
            "pairs": pairs,
            "pair_weights": pair_weights,
        }
        stats["total_pairs"] += len(pairs)
        if group["split"] == "val":
            val_groups.append(group)
            stats["val_queries"] += 1
        else:
            train_groups.append(group)
            stats["train_queries"] += 1

    mean_ref_probs = {
        k: (stats["ref_prob_sums"][k] / stats[f"{k}_sents"] if stats[f"{k}_sents"] else 0.0)
        for k in ("pos", "gold_hneg", "distractor_neg")
    }
    dneg_total = stats["distractor_neg_sents"]
    summary = {
        "mode": mode,
        "train_queries": stats["train_queries"],
        "val_queries": stats["val_queries"],
        "total_sents": stats["total_sents"],
        "pos_sents": stats["pos_sents"],
        "gold_hneg_sents": stats["gold_hneg_sents"],
        "distractor_neg_sents": stats["distractor_neg_sents"],
        "toxic_distractor_sents": stats["toxic_distractor_sents"],
        "toxic_distractor_frac": (stats["toxic_distractor_sents"] / dneg_total if dneg_total else 0.0),
        "total_pairs": stats["total_pairs"],
        "mean_ref_prob": mean_ref_probs,
    }
    return train_groups, val_groups, summary


def write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

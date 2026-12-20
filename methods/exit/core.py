"""Pure EXIT sentence preparation, thresholding, and ablation reassembly logic."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Callable, Iterable, Sequence

from rag_pipeline.types import Document


COMPRESSION_PREFIX_TEMPLATE = """<start_of_turn>user
Query:
{query}
Full context:
{context}
Sentence:
"""

COMPRESSION_SUFFIX_TEMPLATE = """{sentence}
Is this sentence useful in answering the query? Answer only "Yes" or "No".<end_of_turn>
<start_of_turn>model
"""

COMPRESSION_PROMPT_TEMPLATE = COMPRESSION_PREFIX_TEMPLATE + COMPRESSION_SUFFIX_TEMPLATE


@dataclass(frozen=True)
class SentenceCandidate:
    """One candidate sentence paired with its containing document context."""

    document_index: int
    sentence_index: int
    title: str
    context: str
    sentence: str


def _validate_probability(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite number between 0 and 1")


@dataclass(frozen=True)
class EXITVariantConfig:
    """Configuration for EXIT selection and context reassembly ablations."""

    threshold: float = 0.5
    include_title: bool = False
    rerank_by_max_score: bool = False
    min_docs: int = 0
    soft_threshold: float = 0.25
    min_sentences_fallback: int = 0
    deduplicate_sentences: bool = False
    group_by_title: bool = False
    bridge_rescore: bool = False
    bridge_prompt_mode: str = "context"
    bridge_max_docs: int = 3
    bridge_min_anchor_score: float = 0.5
    bridge_threshold: float = 0.5
    bridge_require_novel_entity: bool = True

    def __post_init__(self) -> None:
        _validate_probability(self.threshold, "threshold")
        _validate_probability(self.soft_threshold, "soft_threshold")
        _validate_probability(self.bridge_min_anchor_score, "bridge_min_anchor_score")
        _validate_probability(self.bridge_threshold, "bridge_threshold")
        if type(self.min_docs) is not int or self.min_docs < 0:
            raise ValueError("min_docs must be a nonnegative integer")
        if type(self.min_sentences_fallback) is not int or self.min_sentences_fallback < 0:
            raise ValueError("min_sentences_fallback must be a nonnegative integer")
        if self.bridge_prompt_mode not in {"context", "query"}:
            raise ValueError("bridge_prompt_mode must be 'context' or 'query'")
        if type(self.bridge_max_docs) is not int or self.bridge_max_docs < 0:
            raise ValueError("bridge_max_docs must be a nonnegative integer")

    def to_dict(self) -> dict:
        return asdict(self)


VARIANT_PRESETS: dict[str, EXITVariantConfig] = {
    "exit": EXITVariantConfig(
        threshold=0.5,
        include_title=False,
        rerank_by_max_score=False,
        min_docs=0,
    ),
    "exit_title": EXITVariantConfig(
        threshold=0.5,
        include_title=True,
        rerank_by_max_score=False,
        min_docs=0,
    ),
    "exit_rerank": EXITVariantConfig(
        threshold=0.5,
        include_title=False,
        rerank_by_max_score=True,
        min_docs=0,
    ),
    "exit_title_rerank": EXITVariantConfig(
        threshold=0.5,
        include_title=True,
        rerank_by_max_score=True,
        min_docs=0,
    ),
    "exit_adaptive": EXITVariantConfig(
        threshold=0.5,
        include_title=False,
        rerank_by_max_score=False,
        min_docs=2,
        soft_threshold=0.25,
    ),
    "exit_full": EXITVariantConfig(
        threshold=0.5,
        include_title=True,
        rerank_by_max_score=True,
        min_docs=2,
        soft_threshold=0.25,
    ),
    "exit_dedup": EXITVariantConfig(
        threshold=0.5,
        deduplicate_sentences=True,
    ),
    "exit_title_dedup": EXITVariantConfig(
        threshold=0.5,
        include_title=True,
        deduplicate_sentences=True,
        group_by_title=True,
    ),
    "exit_stage1": EXITVariantConfig(
        threshold=0.5,
        include_title=True,
        deduplicate_sentences=True,
        group_by_title=True,
        rerank_by_max_score=True,
    ),
    "exit_bridge_ctx": EXITVariantConfig(
        threshold=0.5,
        include_title=True,
        deduplicate_sentences=True,
        group_by_title=True,
        bridge_rescore=True,
        bridge_prompt_mode="context",
        bridge_max_docs=3,
        bridge_min_anchor_score=0.5,
        bridge_threshold=0.5,
        bridge_require_novel_entity=True,
    ),
    "exit_bridge_query": EXITVariantConfig(
        threshold=0.5,
        include_title=True,
        deduplicate_sentences=True,
        group_by_title=True,
        bridge_rescore=True,
        bridge_prompt_mode="query",
        bridge_max_docs=3,
        bridge_min_anchor_score=0.5,
        bridge_threshold=0.5,
        bridge_require_novel_entity=True,
    ),
}


def resolve_variant_config(
    variant: str = "exit",
    *,
    threshold: float | None = None,
    include_title: bool | None = None,
    rerank_by_max_score: bool | None = None,
    min_docs: int | None = None,
    soft_threshold: float | None = None,
    min_sentences_fallback: int | None = None,
    deduplicate_sentences: bool | None = None,
    group_by_title: bool | None = None,
    bridge_rescore: bool | None = None,
    bridge_prompt_mode: str | None = None,
    bridge_max_docs: int | None = None,
    bridge_min_anchor_score: float | None = None,
    bridge_threshold: float | None = None,
    bridge_require_novel_entity: bool | None = None,
) -> EXITVariantConfig:
    """Start from a named preset and apply any explicit CLI overrides."""
    if variant not in VARIANT_PRESETS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {', '.join(VARIANT_PRESETS)}")
    base = VARIANT_PRESETS[variant]
    return EXITVariantConfig(
        threshold=base.threshold if threshold is None else float(threshold),
        include_title=base.include_title if include_title is None else bool(include_title),
        rerank_by_max_score=base.rerank_by_max_score if rerank_by_max_score is None else bool(rerank_by_max_score),
        min_docs=base.min_docs if min_docs is None else int(min_docs),
        soft_threshold=base.soft_threshold if soft_threshold is None else float(soft_threshold),
        min_sentences_fallback=(
            base.min_sentences_fallback if min_sentences_fallback is None else int(min_sentences_fallback)
        ),
        deduplicate_sentences=(
            base.deduplicate_sentences if deduplicate_sentences is None else bool(deduplicate_sentences)
        ),
        group_by_title=base.group_by_title if group_by_title is None else bool(group_by_title),
        bridge_rescore=base.bridge_rescore if bridge_rescore is None else bool(bridge_rescore),
        bridge_prompt_mode=base.bridge_prompt_mode if bridge_prompt_mode is None else str(bridge_prompt_mode),
        bridge_max_docs=base.bridge_max_docs if bridge_max_docs is None else int(bridge_max_docs),
        bridge_min_anchor_score=(
            base.bridge_min_anchor_score if bridge_min_anchor_score is None else float(bridge_min_anchor_score)
        ),
        bridge_threshold=base.bridge_threshold if bridge_threshold is None else float(bridge_threshold),
        bridge_require_novel_entity=(
            base.bridge_require_novel_entity
            if bridge_require_novel_entity is None
            else bool(bridge_require_novel_entity)
        ),
    )


def build_compression_prefix(query: str, context: str) -> str:
    """Render the shared prefix of EXIT's Table 6 prompt for one document."""
    return COMPRESSION_PREFIX_TEMPLATE.format(query=query, context=context)


def build_compression_suffix(sentence: str) -> str:
    """Render the sentence-specific suffix of EXIT's Table 6 prompt."""
    return COMPRESSION_SUFFIX_TEMPLATE.format(sentence=sentence)


def build_compression_prompt(query: str, context: str, sentence: str) -> str:
    """Render EXIT's Table 6 sentence-relevance prompt."""
    return build_compression_prefix(query, context) + build_compression_suffix(sentence)


def prepare_candidates(
    documents: Sequence[Document],
    sentence_splitter: Callable[[str], Iterable[str]],
) -> tuple[SentenceCandidate, ...]:
    """Split each document independently with document-local Full context."""
    candidates: list[SentenceCandidate] = []
    for document_index, document in enumerate(documents):
        document_text = document.text.strip()
        if not document_text:
            continue
        title = (document.title or "").strip()
        context = f"{title}\n{document_text}" if title else document_text
        sentences = [
            sentence.strip()
            for sentence in sentence_splitter(document_text)
            if sentence and sentence.strip()
        ]
        for sentence_index, sentence in enumerate(sentences):
            candidates.append(
                SentenceCandidate(
                    document_index=document_index,
                    sentence_index=sentence_index,
                    title=title,
                    context=context,
                    sentence=sentence,
                )
            )
    return tuple(candidates)


def select_sentences(
    candidates: Sequence[SentenceCandidate],
    scores: Sequence[float],
    config: EXITVariantConfig,
) -> tuple[bool, ...]:
    """Apply primary thresholding plus optional multi-hop/anti-empty fallback."""
    if len(candidates) != len(scores):
        raise ValueError("candidates and scores must have equal length")
    normalized = [float(score) for score in scores]
    for score in normalized:
        _validate_probability(score, "relevance score")
    if not candidates:
        return ()

    selected = [score >= config.threshold for score in normalized]

    if config.min_docs > 0:
        doc_positions: dict[int, list[int]] = {}
        selected_docs: set[int] = set()
        for pos, (candidate, is_selected) in enumerate(zip(candidates, selected)):
            doc_positions.setdefault(candidate.document_index, []).append(pos)
            if is_selected:
                selected_docs.add(candidate.document_index)

        if len(selected_docs) < config.min_docs:
            remaining = [
                doc_idx for doc_idx in doc_positions if doc_idx not in selected_docs
            ]
            remaining.sort(
                key=lambda doc_idx: (-max(normalized[p] for p in doc_positions[doc_idx]), doc_idx)
            )
            needed = config.min_docs - len(selected_docs)
            for doc_idx in remaining[:needed]:
                positions = doc_positions[doc_idx]
                soft_hits = [p for p in positions if normalized[p] >= config.soft_threshold]
                if soft_hits:
                    for p in soft_hits:
                        selected[p] = True
                else:
                    best = max(positions, key=lambda p: (normalized[p], -p))
                    selected[best] = True

    if config.min_sentences_fallback > 0 and not any(selected):
        ranked_positions = sorted(
            range(len(candidates)),
            key=lambda p: (-normalized[p], p),
        )
        for pos in ranked_positions[: config.min_sentences_fallback]:
            selected[pos] = True

    return tuple(selected)


def _normalize_sentence_key(sentence: str) -> str:
    return " ".join(sentence.split())


def assemble_context(
    candidates: Sequence[SentenceCandidate],
    scores: Sequence[float],
    config: EXITVariantConfig,
) -> tuple[str, tuple[bool, ...], list[int]]:
    """Select sentences and reassemble the reader context per ablation config."""
    selections = select_sentences(candidates, scores, config)
    selected_items = [
        (
            candidate.document_index,
            candidate.sentence_index,
            candidate.sentence,
            float(score),
            (candidate.title or "").strip(),
        )
        for candidate, score, is_selected in zip(candidates, scores, selections)
        if is_selected
    ]
    selected_items.sort(key=lambda item: (item[0], item[1]))

    groups: dict[tuple[str, str | int], dict] = {}
    for doc_idx, _sent_idx, sentence, score, title in selected_items:
        if config.group_by_title:
            if title:
                group_key: tuple[str, str | int] = ("title", title.casefold())
            else:
                group_key = ("untitled", doc_idx)
        else:
            group_key = ("doc", doc_idx)

        group = groups.get(group_key)
        if group is None:
            groups[group_key] = {
                "rep_doc_idx": doc_idx,
                "title": title,
                "max_score": score,
                "sentences": [sentence],
            }
        else:
            if doc_idx < group["rep_doc_idx"]:
                group["rep_doc_idx"] = doc_idx
            if score > group["max_score"]:
                group["max_score"] = score
            group["sentences"].append(sentence)

    ordered_groups = list(groups.values())
    if config.rerank_by_max_score:
        ordered_groups.sort(key=lambda g: (-g["max_score"], g["rep_doc_idx"]))
    else:
        ordered_groups.sort(key=lambda g: g["rep_doc_idx"])

    seen_sentences: set[tuple[str | None, str]] = set()
    blocks: list[str] = []
    doc_order: list[int] = []
    for group in ordered_groups:
        group_title = group["title"]
        title_scope = group_title.casefold() if group_title else None
        kept_sentences: list[str] = []
        for sentence in group["sentences"]:
            if config.deduplicate_sentences:
                dedup_key = (title_scope, _normalize_sentence_key(sentence))
                if dedup_key in seen_sentences:
                    continue
                seen_sentences.add(dedup_key)
            kept_sentences.append(sentence)
        if not kept_sentences:
            continue
        body = " ".join(kept_sentences)
        blocks.append(f"{group_title}\n{body}" if config.include_title and group_title else body)
        doc_order.append(group["rep_doc_idx"])

    return "\n\n".join(blocks), selections, doc_order

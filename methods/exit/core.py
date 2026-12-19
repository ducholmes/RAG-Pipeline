"""Pure EXIT sentence preparation, thresholding, and ablation reassembly logic."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Callable, Iterable, Sequence

from rag_pipeline.types import Document


COMPRESSION_PROMPT_TEMPLATE = """<start_of_turn>user
Query:
{query}
Full context:
{context}
Sentence:
{sentence}
Is this sentence useful in answering the query? Answer only "Yes" or "No".<end_of_turn>
<start_of_turn>model
"""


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

    def __post_init__(self) -> None:
        _validate_probability(self.threshold, "threshold")
        _validate_probability(self.soft_threshold, "soft_threshold")
        if type(self.min_docs) is not int or self.min_docs < 0:
            raise ValueError("min_docs must be a nonnegative integer")
        if type(self.min_sentences_fallback) is not int or self.min_sentences_fallback < 0:
            raise ValueError("min_sentences_fallback must be a nonnegative integer")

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
    )


def build_compression_prompt(query: str, context: str, sentence: str) -> str:
    """Render EXIT's Table 6 sentence-relevance prompt."""
    return COMPRESSION_PROMPT_TEMPLATE.format(
        query=query,
        context=context,
        sentence=sentence,
    )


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


def assemble_context(
    candidates: Sequence[SentenceCandidate],
    scores: Sequence[float],
    config: EXITVariantConfig,
) -> tuple[str, tuple[bool, ...], list[int]]:
    """Select sentences and reassemble the reader context per ablation config."""
    selections = select_sentences(candidates, scores, config)
    by_doc: dict[int, list[tuple[str, float]]] = {}
    doc_titles: dict[int, str] = {}

    for candidate, score, is_selected in zip(candidates, scores, selections):
        if is_selected:
            by_doc.setdefault(candidate.document_index, []).append(
                (candidate.sentence, float(score))
            )
            doc_titles.setdefault(candidate.document_index, candidate.title)

    if config.rerank_by_max_score:
        doc_order = sorted(
            by_doc,
            key=lambda doc_idx: (-max(score for _, score in by_doc[doc_idx]), doc_idx),
        )
    else:
        doc_order = sorted(by_doc)

    blocks: list[str] = []
    for doc_idx in doc_order:
        body = " ".join(sentence for sentence, _ in by_doc[doc_idx])
        title = doc_titles.get(doc_idx, "")
        blocks.append(f"{title}\n{body}" if config.include_title and title else body)

    return "\n\n".join(blocks), selections, doc_order

"""Pure Python selective bridge-conditioned rescoring for multi-hop EXIT."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from .core import EXITVariantConfig, SentenceCandidate


_TRAILING_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")
_HAS_ALNUM_RE = re.compile(r"[^\W_]", re.UNICODE)

_FUNCTION_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "was", "were",
        "are", "not", "but", "his", "her", "its", "their", "they", "who",
        "what", "when", "where", "which", "one", "two", "new", "all", "has",
        "have", "had", "can", "will", "out", "into", "about", "more", "also",
        "after", "first", "other", "many", "some", "only",
    }
)


@dataclass(frozen=True)
class BridgeCandidate:
    """One dropped document linked to a high-scoring Stage-1 anchor sentence."""

    document_index: int
    title: str
    entity: str
    anchor_sentence: str
    anchor_score: float
    stage1_max_score: float


def extract_bridge_entity(title: str) -> str:
    """Strip trailing Wikipedia disambiguation parentheses and filter trivial titles."""
    cleaned = _TRAILING_PAREN_RE.sub("", (title or "").strip()).strip()
    if len(cleaned) < 3 or not _HAS_ALNUM_RE.search(cleaned):
        return ""
    if cleaned.casefold() in _FUNCTION_STOPWORDS:
        return ""
    return cleaned


def entity_mentioned_in_text(entity: str, text: str) -> bool:
    """Case-insensitive word-boundary match for a bridge entity inside text."""
    if not entity or not text:
        return False
    pattern = r"(?<!\w)" + re.escape(entity) + r"(?!\w)"
    return bool(re.search(pattern, text, re.IGNORECASE))


def select_bridge_candidates(
    query: str,
    candidates: Sequence[SentenceCandidate],
    stage1_scores: Sequence[float],
    *,
    threshold: float = 0.5,
    max_bridge_docs: int = 3,
    min_anchor_score: float = 0.5,
    require_novel_entity: bool = True,
    skip_selected_titles: bool = True,
) -> list[BridgeCandidate]:
    """Identify dropped docs whose normalized title appears as a bridge entity in Stage-1 evidence."""
    if max_bridge_docs <= 0 or not candidates:
        return []
    if len(candidates) != len(stage1_scores):
        raise ValueError("candidates and stage1_scores must have equal length")

    selected_doc_indices: set[int] = set()
    selected_title_keys: set[str] = set()
    doc_titles: dict[int, str] = {}
    doc_max_scores: dict[int, float] = {}
    anchor_cutoff = max(float(threshold), float(min_anchor_score))
    anchors: list[tuple[float, int, int, str]] = []

    for candidate, raw_score in zip(candidates, stage1_scores):
        score = float(raw_score)
        doc_idx = candidate.document_index
        title = (candidate.title or "").strip()
        if doc_idx not in doc_titles:
            doc_titles[doc_idx] = title
        prev_max = doc_max_scores.get(doc_idx)
        if prev_max is None or score > prev_max:
            doc_max_scores[doc_idx] = score

        if score >= float(threshold):
            selected_doc_indices.add(doc_idx)
            if title:
                selected_title_keys.add(title.casefold())
        if score >= anchor_cutoff:
            anchors.append((score, doc_idx, candidate.sentence_index, candidate.sentence))

    if not anchors:
        return []
    anchors.sort(key=lambda item: (-item[0], item[1], item[2]))

    matched: list[BridgeCandidate] = []
    for doc_idx, title in doc_titles.items():
        if doc_idx in selected_doc_indices:
            continue
        if not title:
            continue
        if skip_selected_titles and title.casefold() in selected_title_keys:
            continue
        entity = extract_bridge_entity(title)
        if not entity:
            continue
        if require_novel_entity and entity_mentioned_in_text(entity, query):
            continue

        for anchor_score, _anchor_doc_idx, _anchor_sent_idx, anchor_sentence in anchors:
            if entity_mentioned_in_text(entity, anchor_sentence):
                matched.append(
                    BridgeCandidate(
                        document_index=doc_idx,
                        title=title,
                        entity=entity,
                        anchor_sentence=anchor_sentence,
                        anchor_score=anchor_score,
                        stage1_max_score=doc_max_scores[doc_idx],
                    )
                )
                break

    matched.sort(key=lambda item: (-item.anchor_score, -item.stage1_max_score, item.document_index))
    return matched[:max_bridge_docs]


def build_bridge_prompt_inputs(
    query: str,
    candidate: SentenceCandidate,
    bridge: BridgeCandidate,
    prompt_mode: str = "context",
) -> tuple[str, str, str]:
    """Construct (query, context, sentence) inputs for Stage-2 bridge-conditioned scoring."""
    if prompt_mode == "context":
        augmented_context = (
            f"Related fact: {bridge.anchor_sentence}\n\n{candidate.context}"
            if candidate.context
            else f"Related fact: {bridge.anchor_sentence}"
        )
        return (query, augmented_context, candidate.sentence)
    if prompt_mode == "query":
        return (f"{query}\nContext clue: {bridge.anchor_sentence}", candidate.context, candidate.sentence)
    raise ValueError(f"unknown bridge_prompt_mode {prompt_mode!r}; expected 'context' or 'query'")


def apply_bridge_rescoring(
    query: str,
    candidates: Sequence[SentenceCandidate],
    stage1_scores: Sequence[float],
    scorer,
    config: EXITVariantConfig,
) -> tuple[list[float], list[BridgeCandidate]]:
    """Rescore selective bridge-linked dropped documents and merge rescued scores."""
    merged = [float(score) for score in stage1_scores]
    if not config.bridge_rescore or config.bridge_max_docs <= 0 or not candidates:
        return merged, []

    bridges = select_bridge_candidates(
        query,
        candidates,
        merged,
        threshold=config.threshold,
        max_bridge_docs=config.bridge_max_docs,
        min_anchor_score=config.bridge_min_anchor_score,
        require_novel_entity=config.bridge_require_novel_entity,
    )
    if not bridges:
        return merged, []

    bridge_by_doc = {b.document_index: b for b in bridges}
    target_positions: list[int] = []
    triples: list[tuple[str, str, str]] = []
    target_candidates: list[SentenceCandidate] = []
    for pos, candidate in enumerate(candidates):
        bridge = bridge_by_doc.get(candidate.document_index)
        if bridge is None:
            continue
        s2_query, s2_context, s2_sentence = build_bridge_prompt_inputs(
            query, candidate, bridge, prompt_mode=config.bridge_prompt_mode
        )
        target_positions.append(pos)
        triples.append((s2_query, s2_context, s2_sentence))
        target_candidates.append(
            SentenceCandidate(
                document_index=candidate.document_index,
                sentence_index=candidate.sentence_index,
                title=candidate.title,
                context=s2_context,
                sentence=s2_sentence,
            )
        )

    if not triples:
        return merged, bridges

    score_triples = getattr(scorer, "score_prompt_triples", None)
    if callable(score_triples):
        rescored_values = [float(s) for s in score_triples(triples)]
    else:
        rescored_values = [0.0] * len(triples)
        grouped: dict[str, list[tuple[int, SentenceCandidate]]] = {}
        for idx, (triple, aug_cand) in enumerate(zip(triples, target_candidates)):
            grouped.setdefault(triple[0], []).append((idx, aug_cand))
        for s2_query, items in grouped.items():
            group_scores = scorer.score_candidates(s2_query, [item[1] for item in items])
            for (idx, _), val in zip(items, group_scores):
                rescored_values[idx] = float(val)

    for pos, s2_score in zip(target_positions, rescored_values):
        if s2_score >= config.bridge_threshold:
            merged[pos] = max(merged[pos], s2_score, config.threshold)

    return merged, bridges

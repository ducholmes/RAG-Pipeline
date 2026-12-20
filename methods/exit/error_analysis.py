"""Offline root-cause error analysis for EXIT vs. uncompressed RAG baselines."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import gzip
import json
from math import isfinite
from pathlib import Path
import re
from statistics import fmean
from typing import Any

from rag_pipeline.evaluation.metrics import normalize_answer, score_answer


_ANAPHORA_PATTERN = re.compile(
    r"^(?:"
    r"he|she|it|they|his|her|its|their|this|these|that|those|"
    r"the\s+(?:film|movie|band|song|album|book|novel|company|city|town|"
    r"village|river|school|university|team|club|show|series|game|building|character)"
    r")\b",
    re.IGNORECASE,
)

_SCORE_BUCKET_NAMES = (
    "near_miss_0.30_0.50",
    "soft_miss_0.15_0.30",
    "hard_miss_lt_0.15",
)


def load_records(paths: str | Path | Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load one or more JSONL/JSON files (optionally .gz) into a list of dicts."""
    if isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]
    if not path_list:
        raise ValueError("at least one input file path is required")

    records: list[dict[str, Any]] = []
    for path in path_list:
        name = path.name.lower()
        opener = gzip.open if name.endswith(".gz") else open
        if name.endswith(".gz"):
            name = name[:-3]
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            if name.endswith(".jsonl"):
                for line_number, line in enumerate(stream, 1):
                    if line.strip():
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            raise ValueError(f"{path}:line {line_number}: expected JSON object")
                        records.append(row)
            elif name.endswith(".json"):
                payload = json.load(stream)
                if isinstance(payload, dict):
                    payload = payload.get("data")
                if not isinstance(payload, list):
                    raise ValueError(f"{path}: expected JSON list or object with 'data' list")
                for idx, row in enumerate(payload, 1):
                    if not isinstance(row, dict):
                        raise ValueError(f"{path}:item {idx}: expected JSON object")
                    records.append(row)
            else:
                raise ValueError(f"{path}: expected .jsonl or .json (optionally .gz)")
    return records


def _record_id(record: Mapping[str, Any]) -> str | None:
    for key in ("id", "_id", "question_id"):
        val = record.get(key)
        if val is not None and not isinstance(val, bool) and str(val).strip():
            return str(val).strip()
    return None


def _record_query(record: Mapping[str, Any]) -> str:
    val = record.get("question", record.get("query", ""))
    return val.strip() if isinstance(val, str) else ""


def _record_answers(record: Mapping[str, Any]) -> list[str]:
    answers = record.get("answers", record.get("answer"))
    if answers is None:
        return []
    if isinstance(answers, str):
        return [answers]
    if isinstance(answers, list):
        return [a for a in answers if isinstance(a, str)]
    return []


def _record_metrics(record: Mapping[str, Any], answers: Sequence[str]) -> tuple[float, float]:
    em = record.get("exact_match", record.get("em"))
    f1 = record.get("f1")
    if em is not None and f1 is not None:
        return float(em), float(f1)
    pred = record.get("prediction", "")
    if not isinstance(pred, str):
        pred = ""
    if answers:
        scored_em, scored_f1 = score_answer(pred, list(answers))
        return float(scored_em or 0.0), float(scored_f1 or 0.0)
    return 0.0, 0.0


def _record_tokens(record: Mapping[str, Any], field_names: Sequence[str]) -> int | None:
    for name in field_names:
        val = record.get(name)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and isfinite(val):
            return int(val)
    return None


def _doc_ids(ctxs: Sequence[Mapping[str, Any]] | None) -> tuple[str, ...]:
    if not ctxs:
        return ()
    return tuple(str(doc.get("id", f"ctx:{idx + 1}")) for idx, doc in enumerate(ctxs))


def _contains_answer(text: str, answers: Sequence[str]) -> bool:
    if not text or not answers:
        return False
    norm_text = normalize_answer(text)
    if not norm_text:
        return False
    padded_text = f" {norm_text} "
    for ans in answers:
        norm_ans = normalize_answer(ans)
        if norm_ans and f" {norm_ans} " in padded_text:
            return True
    return False


def _starts_with_anaphora(sentence: str) -> bool:
    stripped = (sentence or "").strip()
    return bool(stripped and _ANAPHORA_PATTERN.match(stripped))


def _title_mentioned_in_text(title: str, text: str) -> bool:
    clean_title = (title or "").strip()
    if len(clean_title) < 2 or not text:
        return False
    pattern = r"(?<!\w)" + re.escape(clean_title) + r"(?!\w)"
    return bool(re.search(pattern, text, re.IGNORECASE))


def _normalize_title_key(title: str) -> str:
    return normalize_answer(title)


def _extract_supporting_fact_titles(record: Mapping[str, Any]) -> list[str]:
    sf = record.get("supporting_facts")
    if not sf:
        return []
    raw_titles: list[str] = []
    if isinstance(sf, Mapping):
        titles = sf.get("title")
        if isinstance(titles, list):
            raw_titles = [t for t in titles if isinstance(t, str) and t.strip()]
    elif isinstance(sf, list):
        for item in sf:
            if isinstance(item, (list, tuple)) and item and isinstance(item[0], str) and item[0].strip():
                raw_titles.append(item[0])
            elif isinstance(item, str) and item.strip():
                raw_titles.append(item)
    deduped: list[str] = []
    seen: set[str] = set()
    for title in raw_titles:
        norm = _normalize_title_key(title)
        if norm and norm not in seen:
            seen.add(norm)
            deduped.append(title.strip())
    return deduped


def _score_bucket(score: float | None, threshold: float = 0.5) -> str | None:
    if score is None or score >= threshold:
        return None
    if score >= 0.30:
        return "near_miss_0.30_0.50"
    if score >= 0.15:
        return "soft_miss_0.15_0.30"
    return "hard_miss_lt_0.15"


def _doc_count_bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if count == 2:
        return "2"
    return "3+"


def _merge_records(existing: Mapping[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    """Merge two metadata records, preserving non-empty values from both."""
    merged = dict(existing)
    for key, value in incoming.items():
        if key not in merged or (value is not None and value != "" and value != []):
            merged[key] = value
    return merged


def _build_lookup(
    records: Sequence[Mapping[str, Any]] | None,
    *,
    merge_by_key: bool = False,
) -> tuple[dict[str, Mapping[str, Any]], dict[tuple[str, tuple[str, ...]], Mapping[str, Any]], dict[str, Mapping[str, Any]], set[str]]:
    by_id: dict[str, Mapping[str, Any]] = {}
    by_exact: dict[tuple[str, tuple[str, ...]], Mapping[str, Any]] = {}
    by_query: dict[str, Mapping[str, Any]] = {}
    ambiguous_queries: set[str] = set()

    for record in records or ():
        rec_id = _record_id(record)
        if rec_id is not None:
            if merge_by_key and rec_id in by_id:
                by_id[rec_id] = _merge_records(by_id[rec_id], record)
            else:
                by_id[rec_id] = record
        query = _record_query(record)
        if query:
            doc_ids = record.get("doc_ids")
            if isinstance(doc_ids, list) and doc_ids:
                exact_key = (query, tuple(str(d) for d in doc_ids))
                if merge_by_key and exact_key in by_exact:
                    by_exact[exact_key] = _merge_records(by_exact[exact_key], record)
                else:
                    by_exact[exact_key] = record
            if query in by_query and by_query[query] is not record:
                existing = by_query[query]
                existing_id = _record_id(existing)
                if merge_by_key and (
                    existing_id == rec_id
                    or existing_id is None
                    or rec_id is None
                    or bool(existing.get("ctxs")) != bool(record.get("ctxs"))
                    or bool(existing.get("supporting_facts")) != bool(record.get("supporting_facts"))
                ):
                    by_query[query] = _merge_records(existing, record)
                elif existing_id is None or rec_id is None or existing_id != rec_id:
                    ambiguous_queries.add(query)
            else:
                by_query[query] = record
    return by_id, by_exact, by_query, ambiguous_queries


def _lookup_match(
    rec_id: str | None,
    query: str,
    doc_ids: tuple[str, ...],
    lookup: tuple[dict[str, Mapping[str, Any]], dict[tuple[str, tuple[str, ...]], Mapping[str, Any]], dict[str, Mapping[str, Any]], set[str]],
    *,
    merge_by_key: bool = False,
) -> Mapping[str, Any] | None:
    by_id, by_exact, by_query, ambiguous = lookup
    if rec_id is not None and rec_id in by_id:
        matched = by_id[rec_id]
        if merge_by_key and query and query not in ambiguous and query in by_query:
            return _merge_records(by_query[query], matched)
        return matched
    if query and doc_ids and (query, doc_ids) in by_exact:
        return by_exact[(query, doc_ids)]
    if query and query not in ambiguous and query in by_query:
        return by_query[query]
    return None


def _pair_records(
    baseline_records: Sequence[Mapping[str, Any]],
    exit_records: Sequence[Mapping[str, Any]],
) -> list[tuple[str, Mapping[str, Any], Mapping[str, Any]]]:
    base_by_id: dict[str, Mapping[str, Any]] = {}
    base_by_query: dict[str, Mapping[str, Any]] = {}
    base_ambig_q: set[str] = set()
    for row in baseline_records:
        rid = _record_id(row)
        if rid is not None:
            base_by_id[rid] = row
        q = _record_query(row)
        if q:
            if q in base_by_query and _record_id(base_by_query[q]) != rid:
                base_ambig_q.add(q)
            else:
                base_by_query[q] = row

    paired: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    seen_keys: set[str] = set()
    for exit_row in exit_records:
        rid = _record_id(exit_row)
        q = _record_query(exit_row)
        matched_base: Mapping[str, Any] | None = None
        pair_key: str | None = None
        if rid is not None and rid in base_by_id:
            matched_base = base_by_id[rid]
            pair_key = rid
        elif q and q not in base_ambig_q and q in base_by_query:
            matched_base = base_by_query[q]
            pair_key = rid or _record_id(matched_base) or q
        if matched_base is not None and pair_key is not None and pair_key not in seen_keys:
            seen_keys.add(pair_key)
            paired.append((pair_key, matched_base, exit_row))
    return paired


def _extract_sentence_rows(
    exit_row: Mapping[str, Any],
    score_row: Mapping[str, Any] | None,
    *,
    threshold: float,
    use_recorded_selections: bool,
    top_k: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Return normalized sentence entries and whether scores were available."""
    source: Mapping[str, Any] | None = None
    if score_row is not None and "sentences" in score_row and "relevance_scores" in score_row:
        source = score_row
    elif "sentences" in exit_row and "relevance_scores" in exit_row:
        source = exit_row
    if source is None:
        return [], False

    sentences = source["sentences"]
    scores = source["relevance_scores"]
    if "document_indices" in source:
        doc_indices = [int(i) for i in source["document_indices"]]
    elif "sentence_keys" in source:
        doc_indices = [int(k[0]) for k in source["sentence_keys"]]
    else:
        return [], False

    if not (len(sentences) == len(scores) == len(doc_indices)):
        return [], False

    recorded_sel = source.get("sentence_selections") if use_recorded_selections else None
    if recorded_sel is None and use_recorded_selections:
        recorded_sel = exit_row.get("sentence_selections")
    has_recorded = isinstance(recorded_sel, list) and len(recorded_sel) == len(sentences)

    rows: list[dict[str, Any]] = []
    sent_counters: dict[int, int] = {}
    for idx, (sent, score, doc_idx) in enumerate(zip(sentences, scores, doc_indices)):
        if doc_idx < 0 or doc_idx >= top_k:
            continue
        score_f = float(score)
        selected = bool(recorded_sel[idx]) if has_recorded else (score_f >= threshold)
        sent_idx = sent_counters.get(doc_idx, 0)
        sent_counters[doc_idx] = sent_idx + 1
        rows.append(
            {
                "doc_idx": doc_idx,
                "sent_idx": sent_idx,
                "sentence": str(sent),
                "score": score_f,
                "selected": selected,
            }
        )
    return rows, True


def _empty_score_buckets() -> dict[str, int]:
    return {name: 0 for name in _SCORE_BUCKET_NAMES}


def _new_cohort_acc() -> dict[str, Any]:
    return {
        "count": 0,
        "orig_tokens": [],
        "exit_tokens": [],
        "selected_sentences": [],
        "selected_docs": [],
        "doc_count_hist": Counter({"0": 0, "1": 0, "2": 0, "3+": 0}),
    }


def _update_cohort_acc(acc: dict[str, Any], orig_tok: int | None, exit_tok: int | None, n_sent: int | None, n_doc: int | None) -> None:
    acc["count"] += 1
    if orig_tok is not None:
        acc["orig_tokens"].append(orig_tok)
    if exit_tok is not None:
        acc["exit_tokens"].append(exit_tok)
    if n_sent is not None:
        acc["selected_sentences"].append(n_sent)
    if n_doc is not None:
        acc["selected_docs"].append(n_doc)
        acc["doc_count_hist"][_doc_count_bucket(n_doc)] += 1


def _finish_cohort_acc(acc: dict[str, Any]) -> dict[str, Any]:
    orig_sum = sum(acc["orig_tokens"])
    exit_sum = sum(acc["exit_tokens"])
    retained = (exit_sum / orig_sum) if (orig_sum > 0 and len(acc["orig_tokens"]) == len(acc["exit_tokens"])) else None
    return {
        "count": acc["count"],
        "mean_orig_tokens": fmean(acc["orig_tokens"]) if acc["orig_tokens"] else None,
        "mean_exit_tokens": fmean(acc["exit_tokens"]) if acc["exit_tokens"] else None,
        "retained_pct": (100.0 * retained) if retained is not None else None,
        "mean_selected_sentences": fmean(acc["selected_sentences"]) if acc["selected_sentences"] else None,
        "mean_selected_docs": fmean(acc["selected_docs"]) if acc["selected_docs"] else None,
        "selected_doc_histogram": {k: acc["doc_count_hist"].get(k, 0) for k in ("0", "1", "2", "3+")},
    }


def _new_root_cause_acc() -> dict[str, Any]:
    return {
        "total": 0,
        "with_scores": 0,
        "with_ctxs": 0,
        "empty_context": 0,
        "answer_in_orig_context": 0,
        "answer_in_exit_context": 0,
        "answer_dropped": 0,
        "answer_only_in_title": 0,
        "answer_only_in_selected_doc_title": 0,
        "answer_in_dropped_sentence": 0,
        "dropped_answer_sent_buckets": _empty_score_buckets(),
        "single_doc_selected": 0,
        "single_doc_best_unselected_buckets": _empty_score_buckets(),
        "anaphora_without_title": 0,
        "answer_kept_but_wrong": 0,
        "rerank_improves_answer_rank": 0,
        "supporting_facts": {
            "examples_with_supporting_facts": 0,
            "retrieved_all_gold": 0,
            "exit_kept_all_gold": 0,
            "exit_kept_partial_gold": 0,
            "exit_kept_zero_gold": 0,
            "missed_gold_scores": [],
            "missed_gold_score_buckets": _empty_score_buckets(),
            "bridge_forward_title_in_kept_sentences": 0,
            "bridge_reverse_kept_title_in_missed_doc": 0,
            "bridge_either_direction": 0,
            "bridge_candidate_dropped_doc_counts": [],
        },
    }


def _finish_root_cause_acc(acc: dict[str, Any]) -> dict[str, Any]:
    sf = acc["supporting_facts"]
    return {
        "total": acc["total"],
        "with_scores": acc["with_scores"],
        "with_ctxs": acc["with_ctxs"],
        "empty_context": acc["empty_context"],
        "answer_in_orig_context": acc["answer_in_orig_context"],
        "answer_in_exit_context": acc["answer_in_exit_context"],
        "answer_dropped": acc["answer_dropped"],
        "answer_only_in_title": acc["answer_only_in_title"],
        "answer_only_in_selected_doc_title": acc["answer_only_in_selected_doc_title"],
        "answer_in_dropped_sentence": acc["answer_in_dropped_sentence"],
        "dropped_answer_sent_buckets": dict(acc["dropped_answer_sent_buckets"]),
        "single_doc_selected": acc["single_doc_selected"],
        "single_doc_best_unselected_buckets": dict(acc["single_doc_best_unselected_buckets"]),
        "anaphora_without_title": acc["anaphora_without_title"],
        "answer_kept_but_wrong": acc["answer_kept_but_wrong"],
        "rerank_improves_answer_rank": acc["rerank_improves_answer_rank"],
        "supporting_facts": {
            "examples_with_supporting_facts": sf["examples_with_supporting_facts"],
            "retrieved_all_gold": sf["retrieved_all_gold"],
            "exit_kept_all_gold": sf["exit_kept_all_gold"],
            "exit_kept_partial_gold": sf["exit_kept_partial_gold"],
            "exit_kept_zero_gold": sf["exit_kept_zero_gold"],
            "mean_missed_gold_max_score": fmean(sf["missed_gold_scores"]) if sf["missed_gold_scores"] else None,
            "missed_gold_score_buckets": dict(sf["missed_gold_score_buckets"]),
            "bridge_forward_title_in_kept_sentences": sf["bridge_forward_title_in_kept_sentences"],
            "bridge_reverse_kept_title_in_missed_doc": sf["bridge_reverse_kept_title_in_missed_doc"],
            "bridge_either_direction": sf["bridge_either_direction"],
            "mean_bridge_candidate_dropped_docs": (
                fmean(sf["bridge_candidate_dropped_doc_counts"])
                if sf["bridge_candidate_dropped_doc_counts"]
                else None
            ),
        },
    }


def _pct(num: int, denom: int) -> float:
    return (100.0 * num / denom) if denom else 0.0


def analyze_exit_errors(
    baseline_records: Sequence[Mapping[str, Any]],
    exit_records: Sequence[Mapping[str, Any]],
    *,
    score_records: Sequence[Mapping[str, Any]] | None = None,
    dataset_records: Sequence[Mapping[str, Any]] | None = None,
    threshold: float = 0.5,
    use_recorded_selections: bool = True,
    top_k: int = 20,
    sample_limit: int = 50,
) -> dict[str, Any]:
    """Compare paired baseline vs. EXIT predictions and categorize compression errors."""
    if not isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be a finite number between 0 and 1")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if sample_limit < 0:
        raise ValueError("sample_limit must be nonnegative")

    paired = _pair_records(baseline_records, exit_records)
    if not paired:
        raise ValueError("no paired records found between baseline and exit predictions")

    score_lookup = _build_lookup(score_records)
    dataset_lookup = _build_lookup(dataset_records, merge_by_key=True)

    base_ems: list[float] = []
    base_f1s: list[float] = []
    exit_ems: list[float] = []
    exit_f1s: list[float] = []

    contingency = {
        "both_correct": 0,
        "exit_regression": 0,
        "exit_gain": 0,
        "both_wrong": 0,
        "f1_regression_ge_0_2": 0,
        "f1_gain_ge_0_2": 0,
    }
    cohorts = {
        name: _new_cohort_acc()
        for name in ("all", "both_correct", "exit_regression", "exit_gain", "both_wrong", "exit_wrong")
    }
    root_causes = {
        "exit_regression": _new_root_cause_acc(),
        "exit_wrong": _new_root_cause_acc(),
    }
    overall_sf = _new_root_cause_acc()["supporting_facts"]

    regressions_sample: list[dict[str, Any]] = []
    gains_sample: list[dict[str, Any]] = []

    examples_with_scores = 0
    examples_with_ctxs = 0

    for pair_id, base_row, exit_row in paired:
        query = _record_query(exit_row) or _record_query(base_row)
        answers = _record_answers(base_row) or _record_answers(exit_row)

        base_em, base_f1 = _record_metrics(base_row, answers)
        exit_em, exit_f1 = _record_metrics(exit_row, answers)
        base_ems.append(base_em)
        base_f1s.append(base_f1)
        exit_ems.append(exit_em)
        exit_f1s.append(exit_f1)

        if base_em >= 1.0 and exit_em >= 1.0:
            cohort_name = "both_correct"
        elif base_em >= 1.0 and exit_em < 1.0:
            cohort_name = "exit_regression"
        elif base_em < 1.0 and exit_em >= 1.0:
            cohort_name = "exit_gain"
        else:
            cohort_name = "both_wrong"
        contingency[cohort_name] += 1
        if base_f1 - exit_f1 >= 0.2:
            contingency["f1_regression_ge_0_2"] += 1
        if exit_f1 - base_f1 >= 0.2:
            contingency["f1_gain_ge_0_2"] += 1

        raw_ctxs = exit_row.get("ctxs") or base_row.get("ctxs")
        dataset_row = _lookup_match(pair_id, query, _doc_ids(raw_ctxs), dataset_lookup, merge_by_key=True)
        if not raw_ctxs and dataset_row is not None:
            raw_ctxs = dataset_row.get("ctxs")
        ctxs = list(raw_ctxs[:top_k]) if isinstance(raw_ctxs, list) else []
        if ctxs:
            examples_with_ctxs += 1

        doc_ids = _doc_ids(ctxs)
        score_row = _lookup_match(pair_id, query, doc_ids, score_lookup)
        sent_rows, has_scores = _extract_sentence_rows(
            exit_row,
            score_row,
            threshold=threshold,
            use_recorded_selections=use_recorded_selections,
            top_k=len(ctxs) if ctxs else top_k,
        )
        if has_scores:
            examples_with_scores += 1

        orig_tok = _record_tokens(base_row, ("original_tokens", "context_tokens"))
        if orig_tok is None:
            orig_tok = _record_tokens(exit_row, ("original_tokens",))
        exit_tok = _record_tokens(exit_row, ("context_tokens", "compressed_tokens"))

        exit_context = exit_row.get("context", exit_row.get("compressed_context", ""))
        if not isinstance(exit_context, str):
            exit_context = ""
        orig_context = base_row.get("original_context", "") or exit_row.get("original_context", "")
        if not orig_context and ctxs:
            orig_context = "\n\n".join(
                f"{(d.get('title') or '').strip()}\n{d.get('text', '')}".strip()
                if (d.get("title") or "").strip()
                else str(d.get("text", ""))
                for d in ctxs
            )

        selected_rows = [r for r in sent_rows if r["selected"]]
        by_doc_all: dict[int, list[dict[str, Any]]] = {}
        by_doc_sel: dict[int, list[dict[str, Any]]] = {}
        for r in sent_rows:
            by_doc_all.setdefault(r["doc_idx"], []).append(r)
            if r["selected"]:
                by_doc_sel.setdefault(r["doc_idx"], []).append(r)

        n_sent = len(selected_rows) if has_scores else None
        n_doc = len(by_doc_sel) if has_scores else None

        _update_cohort_acc(cohorts["all"], orig_tok, exit_tok, n_sent, n_doc)
        _update_cohort_acc(cohorts[cohort_name], orig_tok, exit_tok, n_sent, n_doc)
        if exit_em < 1.0:
            _update_cohort_acc(cohorts["exit_wrong"], orig_tok, exit_tok, n_sent, n_doc)

        # Document-level lookup helpers
        doc_titles: dict[int, str] = {}
        doc_texts: dict[int, str] = {}
        for idx, doc in enumerate(ctxs):
            doc_titles[idx] = str(doc.get("title") or "").strip()
            doc_texts[idx] = str(doc.get("text") or "")

        title_to_doc_indices: dict[str, list[int]] = {}
        for idx, t in doc_titles.items():
            norm_t = _normalize_title_key(t)
            if norm_t:
                title_to_doc_indices.setdefault(norm_t, []).append(idx)
        selected_doc_indices = sorted(by_doc_sel)
        unselected_doc_indices = [idx for idx in by_doc_all if idx not in by_doc_sel]
        doc_max_score = {idx: max(r["score"] for r in rows) for idx, rows in by_doc_all.items()}
        sel_doc_max_score = {idx: max(r["score"] for r in rows) for idx, rows in by_doc_sel.items()}

        # Check title inclusion heuristic (if non-empty title appears inside exit_context)
        omitted_titles_in_selected: set[int] = set()
        for doc_idx in selected_doc_indices:
            title = doc_titles.get(doc_idx, "")
            if title and title not in exit_context:
                omitted_titles_in_selected.add(doc_idx)

        kept_sentences_text = " ".join(r["sentence"] for r in selected_rows) if has_scores else exit_context

        # Gold supporting_facts analysis
        sf_titles = (
            _extract_supporting_fact_titles(dataset_row)
            if dataset_row is not None
            else []
        )
        if not sf_titles:
            sf_titles = _extract_supporting_fact_titles(exit_row) or _extract_supporting_fact_titles(base_row)

        sf_info: dict[str, Any] | None = None
        if sf_titles and ctxs:
            retrieved_gold_groups: list[list[int]] = []
            gold_doc_indices: list[int] = []
            for title in sf_titles:
                norm_t = _normalize_title_key(title)
                if norm_t in title_to_doc_indices:
                    chunk_indices = title_to_doc_indices[norm_t]
                    retrieved_gold_groups.append(chunk_indices)
                    gold_doc_indices.extend(chunk_indices)
            all_gold_retrieved = len(retrieved_gold_groups) == len(sf_titles)
            kept_gold: list[int] = []
            missed_gold: list[int] = []
            if has_scores:
                for chunk_indices in retrieved_gold_groups:
                    selected_chunks = [idx for idx in chunk_indices if idx in by_doc_sel]
                    if selected_chunks:
                        kept_gold.extend(selected_chunks)
                    else:
                        best_chunk = max(chunk_indices, key=lambda idx: doc_max_score.get(idx, -1.0))
                        missed_gold.append(best_chunk)

            bridge_fwd = False
            bridge_rev = False
            bridge_cand_count = 0
            if all_gold_retrieved and has_scores and kept_gold and missed_gold:
                for m_idx in missed_gold:
                    if _title_mentioned_in_text(doc_titles.get(m_idx, ""), kept_sentences_text):
                        bridge_fwd = True
                for k_idx in kept_gold:
                    k_title = doc_titles.get(k_idx, "")
                    for m_idx in missed_gold:
                        if _title_mentioned_in_text(k_title, doc_texts.get(m_idx, "")):
                            bridge_rev = True
                bridge_cand_count = sum(
                    1
                    for u_idx in unselected_doc_indices
                    if _title_mentioned_in_text(doc_titles.get(u_idx, ""), kept_sentences_text)
                )

            sf_info = {
                "all_gold_retrieved": all_gold_retrieved,
                "gold_doc_indices": gold_doc_indices,
                "kept_gold": kept_gold,
                "missed_gold": missed_gold,
                "bridge_fwd": bridge_fwd,
                "bridge_rev": bridge_rev,
                "bridge_cand_count": bridge_cand_count,
            }

            overall_sf["examples_with_supporting_facts"] += 1
            if all_gold_retrieved and has_scores:
                overall_sf["retrieved_all_gold"] += 1
                if not missed_gold:
                    overall_sf["exit_kept_all_gold"] += 1
                elif not kept_gold:
                    overall_sf["exit_kept_zero_gold"] += 1
                else:
                    overall_sf["exit_kept_partial_gold"] += 1
                    m_max = max(doc_max_score.get(m_idx, 0.0) for m_idx in missed_gold)
                    overall_sf["missed_gold_scores"].append(m_max)
                    bucket = _score_bucket(m_max, threshold)
                    if bucket:
                        overall_sf["missed_gold_score_buckets"][bucket] += 1
                    if bridge_fwd:
                        overall_sf["bridge_forward_title_in_kept_sentences"] += 1
                    if bridge_rev:
                        overall_sf["bridge_reverse_kept_title_in_missed_doc"] += 1
                    if bridge_fwd or bridge_rev:
                        overall_sf["bridge_either_direction"] += 1
                    overall_sf["bridge_candidate_dropped_doc_counts"].append(bridge_cand_count)

        # Tags & root-cause flags
        tags: list[str] = []
        is_empty = not exit_context.strip()
        ans_in_orig = _contains_answer(orig_context, answers) if orig_context else False
        ans_in_exit = _contains_answer(exit_context, answers) if exit_context else False
        ans_dropped = ans_in_orig and not ans_in_exit

        ans_in_any_body = any(_contains_answer(doc_texts[i], answers) for i in doc_texts) if ctxs else False
        ans_in_any_title = any(_contains_answer(doc_titles[i], answers) for i in doc_titles) if ctxs else False
        ans_only_in_title = bool(ctxs and ans_in_any_title and not ans_in_any_body)
        ans_only_in_selected_title = bool(
            has_scores
            and ctxs
            and not ans_in_exit
            and any(
                i in omitted_titles_in_selected
                and _contains_answer(doc_titles.get(i, ""), answers)
                and not _contains_answer(" ".join(r["sentence"] for r in by_doc_sel[i]), answers)
                for i in selected_doc_indices
            )
        )

        dropped_ans_max: float | None = None
        if has_scores and ans_dropped:
            dropped_ans_scores = [r["score"] for r in sent_rows if not r["selected"] and _contains_answer(r["sentence"], answers)]
            if dropped_ans_scores:
                dropped_ans_max = max(dropped_ans_scores)

        single_doc = bool(has_scores and len(selected_doc_indices) == 1)
        best_unselected_score: float | None = None
        if single_doc and unselected_doc_indices:
            best_unselected_score = max(doc_max_score[i] for i in unselected_doc_indices)

        anaphora_no_title = bool(
            has_scores
            and any(
                doc_idx in omitted_titles_in_selected
                and _starts_with_anaphora(by_doc_sel[doc_idx][0]["sentence"])
                for doc_idx in selected_doc_indices
            )
        )

        ans_kept_but_wrong = bool(exit_em < 1.0 and ans_in_exit)
        rerank_improves = False
        if ans_kept_but_wrong and has_scores and len(selected_doc_indices) >= 2:
            ans_sel_docs = [
                doc_idx
                for doc_idx in selected_doc_indices
                if _contains_answer(
                    f"{doc_titles.get(doc_idx, '')} {' '.join(r['sentence'] for r in by_doc_sel[doc_idx])}",
                    answers,
                )
            ]
            if ans_sel_docs:
                orig_rank = min(selected_doc_indices.index(d) for d in ans_sel_docs)
                reranked_order = sorted(selected_doc_indices, key=lambda d: (-sel_doc_max_score[d], d))
                new_rank = min(reranked_order.index(d) for d in ans_sel_docs)
                rerank_improves = new_rank < orig_rank

        if is_empty:
            tags.append("empty_context")
        if ans_dropped:
            tags.append("answer_dropped")
        if ans_only_in_selected_title:
            tags.append("answer_only_in_selected_doc_title")
        elif ans_only_in_title and ans_dropped:
            tags.append("answer_only_in_title")
        if dropped_ans_max is not None:
            tags.append(f"answer_sent_{_score_bucket(dropped_ans_max, threshold) or 'kept'}")
        if single_doc:
            tags.append("single_doc_selected")
        if anaphora_no_title:
            tags.append("anaphora_without_title")
        if ans_kept_but_wrong:
            tags.append("answer_kept_but_wrong")
        if rerank_improves:
            tags.append("rerank_improves_answer_rank")
        if sf_info and sf_info["all_gold_retrieved"] and has_scores:
            if sf_info["missed_gold"] and sf_info["kept_gold"]:
                tags.append("hop2_missed_gold")
                if sf_info["bridge_fwd"]:
                    tags.append("bridge_forward_link")
                if sf_info["bridge_rev"]:
                    tags.append("bridge_reverse_link")
            elif sf_info["missed_gold"] and not sf_info["kept_gold"]:
                tags.append("missed_all_gold")

        target_cohorts: list[str] = []
        if cohort_name == "exit_regression":
            target_cohorts.append("exit_regression")
        if exit_em < 1.0:
            target_cohorts.append("exit_wrong")

        for rc_name in target_cohorts:
            rc = root_causes[rc_name]
            rc["total"] += 1
            if has_scores:
                rc["with_scores"] += 1
            if ctxs:
                rc["with_ctxs"] += 1
            if is_empty:
                rc["empty_context"] += 1
            if ans_in_orig:
                rc["answer_in_orig_context"] += 1
            if ans_in_exit:
                rc["answer_in_exit_context"] += 1
            if ans_dropped:
                rc["answer_dropped"] += 1
            if ans_only_in_title:
                rc["answer_only_in_title"] += 1
            if ans_only_in_selected_title:
                rc["answer_only_in_selected_doc_title"] += 1
            if dropped_ans_max is not None:
                rc["answer_in_dropped_sentence"] += 1
                bucket = _score_bucket(dropped_ans_max, threshold)
                if bucket:
                    rc["dropped_answer_sent_buckets"][bucket] += 1
            if single_doc:
                rc["single_doc_selected"] += 1
                bucket = _score_bucket(best_unselected_score, threshold)
                if bucket:
                    rc["single_doc_best_unselected_buckets"][bucket] += 1
            if anaphora_no_title:
                rc["anaphora_without_title"] += 1
            if ans_kept_but_wrong:
                rc["answer_kept_but_wrong"] += 1
            if rerank_improves:
                rc["rerank_improves_answer_rank"] += 1
            if sf_info is not None:
                rc_sf = rc["supporting_facts"]
                rc_sf["examples_with_supporting_facts"] += 1
                if sf_info["all_gold_retrieved"] and has_scores:
                    rc_sf["retrieved_all_gold"] += 1
                    if not sf_info["missed_gold"]:
                        rc_sf["exit_kept_all_gold"] += 1
                    elif not sf_info["kept_gold"]:
                        rc_sf["exit_kept_zero_gold"] += 1
                    else:
                        rc_sf["exit_kept_partial_gold"] += 1
                        m_max = max(doc_max_score.get(m_idx, 0.0) for m_idx in sf_info["missed_gold"])
                        rc_sf["missed_gold_scores"].append(m_max)
                        bucket = _score_bucket(m_max, threshold)
                        if bucket:
                            rc_sf["missed_gold_score_buckets"][bucket] += 1
                        if sf_info["bridge_fwd"]:
                            rc_sf["bridge_forward_title_in_kept_sentences"] += 1
                        if sf_info["bridge_rev"]:
                            rc_sf["bridge_reverse_kept_title_in_missed_doc"] += 1
                        if sf_info["bridge_fwd"] or sf_info["bridge_rev"]:
                            rc_sf["bridge_either_direction"] += 1
                        rc_sf["bridge_candidate_dropped_doc_counts"].append(sf_info["bridge_cand_count"])

        def _build_sample() -> dict[str, Any]:
            kept_docs = [
                {
                    "doc_idx": d_idx,
                    "title": doc_titles.get(d_idx, ""),
                    "max_score": sel_doc_max_score[d_idx],
                    "sentences": [{"sentence": r["sentence"], "score": r["score"]} for r in by_doc_sel[d_idx]],
                }
                for d_idx in selected_doc_indices
            ]
            top_dropped = sorted(unselected_doc_indices, key=lambda d: (-doc_max_score[d], d))[:3]
            top_dropped_docs = [
                {
                    "doc_idx": d_idx,
                    "title": doc_titles.get(d_idx, ""),
                    "max_score": doc_max_score[d_idx],
                    "best_sentence": max(by_doc_all[d_idx], key=lambda r: r["score"])["sentence"],
                }
                for d_idx in top_dropped
            ]
            missed_gold_docs = []
            if sf_info and sf_info["missed_gold"]:
                for m_idx in sf_info["missed_gold"]:
                    best_sent = (
                        max(by_doc_all[m_idx], key=lambda r: r["score"])["sentence"]
                        if m_idx in by_doc_all
                        else ""
                    )
                    missed_gold_docs.append(
                        {
                            "doc_idx": m_idx,
                            "title": doc_titles.get(m_idx, ""),
                            "max_score": doc_max_score.get(m_idx),
                            "best_sentence": best_sent,
                        }
                    )
            return {
                "id": pair_id,
                "question": query,
                "answers": answers,
                "baseline_prediction": base_row.get("prediction", ""),
                "exit_prediction": exit_row.get("prediction", ""),
                "baseline_em": base_em,
                "exit_em": exit_em,
                "baseline_f1": base_f1,
                "exit_f1": exit_f1,
                "tags": tags,
                "num_selected_docs": len(selected_doc_indices) if has_scores else None,
                "kept_docs": kept_docs,
                "top_dropped_docs": top_dropped_docs,
                "missed_gold_docs": missed_gold_docs,
            }

        if cohort_name == "exit_regression" and len(regressions_sample) < sample_limit:
            regressions_sample.append(_build_sample())
        elif cohort_name == "exit_gain" and len(gains_sample) < sample_limit:
            gains_sample.append(_build_sample())

    base_em_pct = 100.0 * fmean(base_ems)
    base_f1_pct = 100.0 * fmean(base_f1s)
    exit_em_pct = 100.0 * fmean(exit_ems)
    exit_f1_pct = 100.0 * fmean(exit_f1s)

    overall_all = _finish_cohort_acc(cohorts["all"])
    overall_sf_summary = {
        "examples_with_supporting_facts": overall_sf["examples_with_supporting_facts"],
        "retrieved_all_gold": overall_sf["retrieved_all_gold"],
        "exit_kept_all_gold": overall_sf["exit_kept_all_gold"],
        "exit_kept_partial_gold": overall_sf["exit_kept_partial_gold"],
        "exit_kept_zero_gold": overall_sf["exit_kept_zero_gold"],
        "mean_missed_gold_max_score": (
            fmean(overall_sf["missed_gold_scores"]) if overall_sf["missed_gold_scores"] else None
        ),
        "missed_gold_score_buckets": dict(overall_sf["missed_gold_score_buckets"]),
        "bridge_forward_title_in_kept_sentences": overall_sf["bridge_forward_title_in_kept_sentences"],
        "bridge_reverse_kept_title_in_missed_doc": overall_sf["bridge_reverse_kept_title_in_missed_doc"],
        "bridge_either_direction": overall_sf["bridge_either_direction"],
        "mean_bridge_candidate_dropped_docs": (
            fmean(overall_sf["bridge_candidate_dropped_doc_counts"])
            if overall_sf["bridge_candidate_dropped_doc_counts"]
            else None
        ),
    }

    return {
        "config": {
            "threshold": threshold,
            "use_recorded_selections": use_recorded_selections,
            "top_k": top_k,
            "sample_limit": sample_limit,
        },
        "overview": {
            "paired_examples": len(paired),
            "examples_with_scores": examples_with_scores,
            "examples_with_ctxs": examples_with_ctxs,
            "baseline_em_pct": base_em_pct,
            "baseline_f1_pct": base_f1_pct,
            "exit_em_pct": exit_em_pct,
            "exit_f1_pct": exit_f1_pct,
            "delta_em_pct": exit_em_pct - base_em_pct,
            "delta_f1_pct": exit_f1_pct - base_f1_pct,
            "mean_orig_tokens": overall_all["mean_orig_tokens"],
            "mean_exit_tokens": overall_all["mean_exit_tokens"],
            "retained_pct": overall_all["retained_pct"],
        },
        "contingency": contingency,
        "cohorts": {name: _finish_cohort_acc(acc) for name, acc in cohorts.items()},
        "root_causes": {name: _finish_root_cause_acc(acc) for name, acc in root_causes.items()},
        "overall_supporting_facts": overall_sf_summary,
        "regressions_sample": regressions_sample,
        "gains_sample": gains_sample,
    }


def _fmt_num(val: float | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}{suffix}"


def _fmt_count_pct(num: int, denom: int) -> str:
    if not denom:
        return f"{num} (n/a)"
    return f"{num} ({_pct(num, denom):.1f}%)"


def format_markdown_report(analysis: dict[str, Any]) -> str:
    """Render a concise Markdown summary report from analyze_exit_errors output."""
    ov = analysis["overview"]
    ct = analysis["contingency"]
    rc_reg = analysis["root_causes"]["exit_regression"]
    rc_wrong = analysis["root_causes"]["exit_wrong"]
    sf_all = analysis["overall_supporting_facts"]

    lines: list[str] = [
        "# EXIT Error Analysis Report",
        "",
        "## 1. Overall Comparison",
        "",
        "| Metric | Baseline | EXIT | Delta |",
        "| :--- | ---: | ---: | ---: |",
        f"| EM (%) | {ov['baseline_em_pct']:.2f} | {ov['exit_em_pct']:.2f} | {ov['delta_em_pct']:+.2f} |",
        f"| F1 (%) | {ov['baseline_f1_pct']:.2f} | {ov['exit_f1_pct']:.2f} | {ov['delta_f1_pct']:+.2f} |",
        f"| Mean tokens | {_fmt_num(ov['mean_orig_tokens'])} | {_fmt_num(ov['mean_exit_tokens'])} | {_fmt_num(ov['retained_pct'], suffix='%')} retained |",
        "",
        f"- Paired examples: **{ov['paired_examples']}** "
        f"(with scores: {ov['examples_with_scores']}, with ctxs: {ov['examples_with_ctxs']})",
        f"- EM contingency: both_correct={ct['both_correct']}, "
        f"**exit_regression={ct['exit_regression']}**, "
        f"exit_gain={ct['exit_gain']}, both_wrong={ct['both_wrong']}",
        f"- F1 swings (>=0.2): regressions={ct['f1_regression_ge_0_2']}, gains={ct['f1_gain_ge_0_2']}",
        "",
        "## 2. Selected Context Shape by Cohort",
        "",
        "| Cohort | Count | Mean Exit Tok | Mean Sents | Mean Docs | Docs=0 | Docs=1 | Docs=2 | Docs=3+ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("all", "both_correct", "exit_regression", "exit_gain", "both_wrong"):
        c = analysis["cohorts"][name]
        h = c["selected_doc_histogram"]
        lines.append(
            f"| `{name}` | {c['count']} | {_fmt_num(c['mean_exit_tokens'])} | "
            f"{_fmt_num(c['mean_selected_sentences'])} | {_fmt_num(c['mean_selected_docs'])} | "
            f"{h['0']} | {h['1']} | {h['2']} | {h['3+']} |"
        )

    lines.extend(["", "## 3. Root-Cause Breakdown", ""])
    lines.extend(
        [
            "| Error Category | EXIT Regression (Orig=1, EXIT=0) | All EXIT Wrong (EXIT=0) |",
            "| :--- | ---: | ---: |",
            f"| Total | {rc_reg['total']} | {rc_wrong['total']} |",
            f"| Empty context | {_fmt_count_pct(rc_reg['empty_context'], rc_reg['total'])} | {_fmt_count_pct(rc_wrong['empty_context'], rc_wrong['total'])} |",
            f"| Answer in orig context | {_fmt_count_pct(rc_reg['answer_in_orig_context'], rc_reg['total'])} | {_fmt_count_pct(rc_wrong['answer_in_orig_context'], rc_wrong['total'])} |",
            f"| Answer dropped (in orig, missing in EXIT) | {_fmt_count_pct(rc_reg['answer_dropped'], rc_reg['total'])} | {_fmt_count_pct(rc_wrong['answer_dropped'], rc_wrong['total'])} |",
            f"| Answer only in doc title | {_fmt_count_pct(rc_reg['answer_only_in_title'], rc_reg['total'])} | {_fmt_count_pct(rc_wrong['answer_only_in_title'], rc_wrong['total'])} |",
            f"| Answer only in omitted selected-doc title | {_fmt_count_pct(rc_reg['answer_only_in_selected_doc_title'], rc_reg['total'])} | {_fmt_count_pct(rc_wrong['answer_only_in_selected_doc_title'], rc_wrong['total'])} |",
            f"| Answer in dropped sentence | {_fmt_count_pct(rc_reg['answer_in_dropped_sentence'], rc_reg['total'])} | {_fmt_count_pct(rc_wrong['answer_in_dropped_sentence'], rc_wrong['total'])} |",
            f"| Single doc selected (`docs == 1`) | {_fmt_count_pct(rc_reg['single_doc_selected'], rc_reg['with_scores'])} | {_fmt_count_pct(rc_wrong['single_doc_selected'], rc_wrong['with_scores'])} |",
            f"| Anaphora without title | {_fmt_count_pct(rc_reg['anaphora_without_title'], rc_reg['with_scores'])} | {_fmt_count_pct(rc_wrong['anaphora_without_title'], rc_wrong['with_scores'])} |",
            f"| Answer kept but wrong | {_fmt_count_pct(rc_reg['answer_kept_but_wrong'], rc_reg['total'])} | {_fmt_count_pct(rc_wrong['answer_kept_but_wrong'], rc_wrong['total'])} |",
            f"| Rerank improves answer doc rank | {_fmt_count_pct(rc_reg['rerank_improves_answer_rank'], rc_reg['answer_kept_but_wrong'])} | {_fmt_count_pct(rc_wrong['rerank_improves_answer_rank'], rc_wrong['answer_kept_but_wrong'])} |",
        ]
    )

    lines.extend(["", "### Score Buckets (EXIT Regression)", ""])
    lines.append(
        "- Dropped answer-bearing sentence max score: "
        + ", ".join(f"`{k}`={v}" for k, v in rc_reg["dropped_answer_sent_buckets"].items())
    )
    lines.append(
        "- Single-doc (`docs==1`) best unselected doc max score: "
        + ", ".join(f"`{k}`={v}" for k, v in rc_reg["single_doc_best_unselected_buckets"].items())
    )

    if sf_all["examples_with_supporting_facts"] > 0:
        sf_reg = rc_reg["supporting_facts"]
        lines.extend(
            [
                "",
                "## 4. Gold Supporting-Facts & Cross-Doc Bridge Analysis",
                "",
                "| Metric | All Paired | EXIT Regression |",
                "| :--- | ---: | ---: |",
                f"| With supporting_facts | {sf_all['examples_with_supporting_facts']} | {sf_reg['examples_with_supporting_facts']} |",
                f"| Retrieved all gold docs | {sf_all['retrieved_all_gold']} | {sf_reg['retrieved_all_gold']} |",
                f"| EXIT kept all gold | {_fmt_count_pct(sf_all['exit_kept_all_gold'], sf_all['retrieved_all_gold'])} | {_fmt_count_pct(sf_reg['exit_kept_all_gold'], sf_reg['retrieved_all_gold'])} |",
                f"| EXIT kept partial gold (Hop-2 miss) | {_fmt_count_pct(sf_all['exit_kept_partial_gold'], sf_all['retrieved_all_gold'])} | {_fmt_count_pct(sf_reg['exit_kept_partial_gold'], sf_reg['retrieved_all_gold'])} |",
                f"| EXIT kept zero gold | {_fmt_count_pct(sf_all['exit_kept_zero_gold'], sf_all['retrieved_all_gold'])} | {_fmt_count_pct(sf_reg['exit_kept_zero_gold'], sf_reg['retrieved_all_gold'])} |",
                f"| Mean missed gold max score | {_fmt_num(sf_all['mean_missed_gold_max_score'], digits=3)} | {_fmt_num(sf_reg['mean_missed_gold_max_score'], digits=3)} |",
                f"| Bridge forward (missed title in kept sents) | {_fmt_count_pct(sf_all['bridge_forward_title_in_kept_sentences'], sf_all['exit_kept_partial_gold'])} | {_fmt_count_pct(sf_reg['bridge_forward_title_in_kept_sentences'], sf_reg['exit_kept_partial_gold'])} |",
                f"| Bridge reverse (kept title in missed doc) | {_fmt_count_pct(sf_all['bridge_reverse_kept_title_in_missed_doc'], sf_all['exit_kept_partial_gold'])} | {_fmt_count_pct(sf_reg['bridge_reverse_kept_title_in_missed_doc'], sf_reg['exit_kept_partial_gold'])} |",
                f"| Bridge either direction | {_fmt_count_pct(sf_all['bridge_either_direction'], sf_all['exit_kept_partial_gold'])} | {_fmt_count_pct(sf_reg['bridge_either_direction'], sf_reg['exit_kept_partial_gold'])} |",
                f"| Mean bridge-candidate dropped docs | {_fmt_num(sf_all['mean_bridge_candidate_dropped_docs'])} | {_fmt_num(sf_reg['mean_bridge_candidate_dropped_docs'])} |",
                "",
                "- Missed gold max-score buckets (EXIT regression): "
                + ", ".join(f"`{k}`={v}" for k, v in sf_reg["missed_gold_score_buckets"].items()),
            ]
        )

    lines.extend(["", "## 5. Diagnostic Takeaways", ""])
    reg_tot = rc_reg["total"]
    if reg_tot:
        if rc_reg["with_scores"] and _pct(rc_reg["single_doc_selected"], rc_reg["with_scores"]) >= 20:
            lines.append(
                f"- High single-doc collapse: **{_pct(rc_reg['single_doc_selected'], rc_reg['with_scores']):.1f}%** "
                "of regressions retain only 1 document — strong signal for cross-document / multi-hop rescue."
            )
        if _pct(rc_reg["anaphora_without_title"], max(rc_reg["with_scores"], 1)) >= 15:
            lines.append(
                f"- Frequent anaphora without title: **{_pct(rc_reg['anaphora_without_title'], rc_reg['with_scores']):.1f}%** "
                "of regressions start a selected doc with a pronoun/demonstrative after omitting its title."
            )
        if rc_reg["answer_kept_but_wrong"] and _pct(rc_reg["rerank_improves_answer_rank"], rc_reg["answer_kept_but_wrong"]) >= 20:
            lines.append(
                f"- Document ordering loss: reranking by max sentence score moves the answer doc earlier in "
                f"**{_pct(rc_reg['rerank_improves_answer_rank'], rc_reg['answer_kept_but_wrong']):.1f}%** "
                "of answer-kept regressions."
            )
        sf_reg = rc_reg["supporting_facts"]
        if sf_reg["exit_kept_partial_gold"] > 0:
            lines.append(
                f"- Hop-2 gold miss: **{sf_reg['exit_kept_partial_gold']}** regressions kept only part of the gold docs; "
                f"**{_pct(sf_reg['bridge_either_direction'], sf_reg['exit_kept_partial_gold']):.1f}%** "
                "have a direct title-based bridge link to the missed gold doc."
            )
    if len(lines) > 0 and lines[-1] == "":
        lines.append("- Review `regressions_sample.jsonl` and `root_causes` counts to identify the dominant error mode.")

    return "\n".join(lines) + "\n"

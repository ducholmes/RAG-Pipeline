"""EXIT extractive compression and ablation variants for RAG-Pipeline."""

from .compressor import CachedScoreEXITMethod, EXITGemmaScorer, EXITMethod, make_spacy_splitter
from .error_analysis import analyze_exit_errors, format_markdown_report
from .core import (
    COMPRESSION_PROMPT_TEMPLATE,
    VARIANT_PRESETS,
    EXITVariantConfig,
    SentenceCandidate,
    assemble_context,
    build_compression_prompt,
    prepare_candidates,
    resolve_variant_config,
    select_sentences,
)

__all__ = [
    "COMPRESSION_PROMPT_TEMPLATE",
    "VARIANT_PRESETS",
    "CachedScoreEXITMethod",
    "EXITGemmaScorer",
    "EXITMethod",
    "EXITVariantConfig",
    "SentenceCandidate",
    "analyze_exit_errors",
    "assemble_context",
    "build_compression_prompt",
    "format_markdown_report",
    "make_spacy_splitter",
    "prepare_candidates",
    "resolve_variant_config",
    "select_sentences",
]

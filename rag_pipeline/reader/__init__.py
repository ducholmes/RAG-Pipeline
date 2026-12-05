"""QA formatting and an optional Transformers reader, loaded on explicit use."""

from .prompts import QA_PROMPT_TEMPLATE, build_qa_prompt, format_context

__all__ = ["QA_PROMPT_TEMPLATE", "build_qa_prompt", "format_context", "TransformersReader"]


def __getattr__(name):
    if name != "TransformersReader":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from .transformers import TransformersReader
    except ModuleNotFoundError as error:
        if error.name in {"torch", "transformers", "numpy"}:
            raise ImportError(
                'Reader inference requires the reader extra: pip install -e ".[reader]"'
            ) from error
        raise
    return TransformersReader

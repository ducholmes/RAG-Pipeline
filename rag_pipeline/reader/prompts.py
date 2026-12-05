"""Model-independent context formatting and the EXIT Table 7 QA prompt.

The default prompt and title/newline/text convention follow the adjacent
EXIT-RAG checkout's compressors/baselines/exit/core.py and exit_rag.py.
"""

from collections.abc import Mapping, Sequence
from string import Formatter

from ..types import Document


QA_PROMPT_TEMPLATE = """Context information is below.
---------------------
{context}
---------------------
Given the context information and not prior knowledge, answer the query. Do not provide any explanation.
Query: {question}
Answer:"""


def _validate_template(template):
    if not isinstance(template, str) or not template.strip():
        raise ValueError("prompt_template must be a non-empty string")
    fields = set()
    try:
        for _, field, spec, conversion in Formatter().parse(template):
            if field is not None:
                if field not in {"question", "context"} or spec or conversion:
                    raise ValueError("only plain {question} and {context} placeholders are supported")
                fields.add(field)
    except ValueError as error:
        raise ValueError(f"invalid prompt_template: {error}") from error
    if fields != {"question", "context"}:
        raise ValueError("prompt_template must contain both {question} and {context}")


def build_qa_prompt(question: str, context: str, prompt_template=QA_PROMPT_TEMPLATE) -> str:
    """Render a user-message body without modifying the question or context."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not isinstance(context, str):
        raise ValueError("context must be a string (an empty context is allowed)")
    _validate_template(prompt_template)
    return prompt_template.format(question=question, context=context)


def format_context(documents: Sequence[Document | Mapping]) -> str:
    """Join title + newline + text passages with one blank line, in order.

    IDs and scores are excluded. Text is preserved, including whitespace.
    Missing/null titles become empty strings. An empty sequence returns "".
    """
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise ValueError("documents must be a sequence of Document objects or mappings")
    passages = []
    for position, document in enumerate(documents):
        if isinstance(document, Document):
            title, text = document.title, document.text
        elif isinstance(document, Mapping):
            title, text = document.get("title"), document.get("text")
        else:
            raise ValueError(f"document {position}: expected a Document or mapping")
        if title is None:
            title = ""
        if not isinstance(title, str):
            raise ValueError(f"document {position}: title must be a string or null")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"document {position}: text must be a non-empty string")
        passages.append(f"{title}\n{text}" if title else text)
    return "\n\n".join(passages)

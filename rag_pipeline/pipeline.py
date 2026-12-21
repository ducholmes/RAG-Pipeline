"""Run retrieval, optional compression, and answer generation for one question."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict
import json
import math
import sys
import time

from . import Document
from .evaluation.results import _measurement
from .experiment import run_experiment as run_experiment
from .reader import format_context


_READER_MEASUREMENTS = ("context_tokens", "prompt_tokens", "output_tokens", "reading_time")


def _synchronize_cuda():
    # Real Transformers components already import torch. Keep pure/fake pipeline
    # use independent of the optional model stack.
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)


def _prepare_context(documents, top_k):
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence) or len(documents) < top_k:
        raise ValueError(f"requires at least {top_k} retrieved documents")
    selected = []
    for rank, document in enumerate(documents[:top_k], 1):
        if isinstance(document, Document):
            selected.append(document)
        elif isinstance(document, Mapping):
            identifier = document.get("id", f"ctx:{rank}")
            if isinstance(identifier, bool) or not isinstance(identifier, (str, int)) or not str(identifier).strip():
                raise ValueError("document ID must be a non-empty string or integer")
            title = document.get("title")
            selected.append(Document(str(identifier), "" if title is None else title, document.get("text"), document.get("score")))
        else:
            raise ValueError("documents must contain Document objects or mappings")
    original_context = format_context(selected)
    for document in selected:
        if not isinstance(document.id, str) or not document.id.strip():
            raise ValueError("Document.id must be a non-empty string")
        if document.score is not None and (isinstance(document.score, bool) or not isinstance(document.score, (int, float)) or not math.isfinite(document.score)):
            raise ValueError("document score must be a finite number or null")
    return selected, original_context


def _reader_measurements(reader_result):
    if not isinstance(reader_result, dict) or not isinstance(reader_result.get("answer"), str):
        raise ValueError("reader must return an answer string and token/latency measurements")
    if any(name not in reader_result or reader_result[name] is None for name in _READER_MEASUREMENTS):
        raise ValueError("reader result is missing token/latency measurements")
    return {
        name: _measurement(reader_result[name], name, tokens=name != "reading_time")
        for name in _READER_MEASUREMENTS
    }


class RAGPipeline:
    """Compose injected components; compressor(question, list[Document]) -> str."""

    def __init__(self, reader, retriever=None, compressor=None, *, method_name=None, method_config=None):
        if compressor is not None and not callable(compressor):
            raise ValueError("compressor must be callable or None")
        self.reader, self.retriever, self.compressor = reader, retriever, compressor
        self.method_name = method_name or ("none" if compressor is None else "custom")
        if not isinstance(self.method_name, str) or not self.method_name.strip():
            raise ValueError("method_name must be a non-empty string")
        if method_config is not None and not isinstance(method_config, dict):
            raise ValueError("method_config must be a JSON object")
        self.method_config = json.loads(json.dumps(method_config or {}, allow_nan=False))

    @property
    def metadata(self):
        return {"reader": self.reader.metadata,
                "retriever": self.retriever.metadata if self.retriever is not None else None,
                "method": {"name": self.method_name, "config": deepcopy(self.method_config)}}

    def run(self, question, documents=None, top_k=20):
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        retrieval_time = None
        if documents is None:
            documents, retrieval_time = self._retrieve_documents(question, top_k)
        selected_documents, original_context = _prepare_context(documents, top_k)
        context, compression_time = self._compress_context(question, selected_documents, original_context)
        reader_result = self.reader.generate_answer(question, context)

        measurements = _reader_measurements(reader_result)
        original_tokens = len(self.reader.tokenizer.encode(original_context, add_special_tokens=False))
        total_time = compression_time + measurements["reading_time"]
        return {
            "question": question,
            "ctxs": [asdict(document) for document in selected_documents],
            "original_context": original_context,
            "context": context,
            "prediction": reader_result["answer"],
            "original_tokens": original_tokens,
            **measurements,
            "retrieval_time": retrieval_time,
            "compression_time": compression_time,
            "total_time": total_time,
            "retrieval_inclusive_time": retrieval_time + total_time if retrieval_time is not None else None,
        }

    def _retrieve_documents(self, question, top_k):
        if self.retriever is None:
            raise ValueError("live retrieval requires a retriever")
        _synchronize_cuda()
        started = time.perf_counter()
        results = self.retriever.retrieve([question], top_k=top_k)
        _synchronize_cuda()
        retrieval_time = time.perf_counter() - started
        if len(results) != 1:
            raise ValueError("retriever must return one document list per question")
        return results[0], retrieval_time

    def _compress_context(self, question, selected_documents, original_context):
        if self.compressor is None:
            return original_context, 0.0
        _synchronize_cuda()
        started = time.perf_counter()
        context = self.compressor(question, list(selected_documents))
        _synchronize_cuda()
        compression_time = time.perf_counter() - started
        if not isinstance(context, str):
            raise ValueError("compressor must return a context string (empty is allowed)")
        return context, compression_time

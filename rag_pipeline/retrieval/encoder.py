# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Adapted from the DenseEncoderModel in EXIT-RAG/utils/src/beir_utils.py and
# facebookresearch/contriever/src/beir_utils.py. Licensed under CC BY-NC 4.0;
# see LICENSE-contriever.txt and NOTICE.md.
# Changes: single-device inference, streaming, Document inputs, validation, metadata.

"""DenseEncoderModel with the query/corpus API used by the EXIT utilities."""

from collections.abc import Iterable, Mapping, Sequence
from itertools import islice

import numpy as np
import torch

from ..types import Document
from . import normalize_text as text_normalization


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _model_device(model):
    return next(model.parameters()).device


def _model_metadata(model):
    parameter = next(model.parameters())
    metadata = dict(getattr(model, "_rag_pipeline_metadata", {}))
    metadata.setdefault("model_name", getattr(model.config, "_name_or_path", None) or type(model).__name__)
    metadata.setdefault("requested_revision", None)
    metadata.setdefault("resolved_revision", getattr(model.config, "_commit_hash", None))
    metadata.update({
        "dimension": model.config.hidden_size,
        "pooling": getattr(model.config, "pooling", "average"),
        "device": str(parameter.device),
        "dtype": str(parameter.dtype).removeprefix("torch."),
    })
    return metadata


class DenseEncoderModel:
    """Encode finite query/corpus lists or stream (IDs, embeddings) by batch.

    Models must follow Contriever's pooled output / normalize keyword contract.
    No BEIR or distributed runtime is required. Outputs are CPU NumPy float32.
    """

    def __init__(
        self,
        query_encoder,
        doc_encoder=None,
        tokenizer=None,
        max_length=512,
        add_special_tokens=True,
        norm_query=False,
        norm_doc=False,
        lower_case=False,
        normalize_text=False,
        **kwargs,
    ):
        _positive_integer(max_length, "max_length")
        if tokenizer is None:
            raise ValueError("tokenizer is required")
        self.query_encoder = query_encoder
        self.doc_encoder = query_encoder if doc_encoder is None else doc_encoder
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.add_special_tokens = add_special_tokens
        self.norm_query = norm_query
        self.norm_doc = norm_doc
        self.lower_case = lower_case
        self.normalize_text = normalize_text
        self.dimension = query_encoder.config.hidden_size
        if self.doc_encoder.config.hidden_size != self.dimension:
            raise ValueError("query and document encoders must have the same embedding dimension")
        limits = [
            getattr(query_encoder.config, "max_position_embeddings", None),
            getattr(self.doc_encoder.config, "max_position_embeddings", None),
            getattr(tokenizer, "model_max_length", None),
        ]
        limits = [value for value in limits if isinstance(value, int) and 0 < value < 10**9]
        if limits and max_length > min(limits):
            raise ValueError(f"max_length={max_length} exceeds the model/tokenizer limit {min(limits)}")
        if add_special_tokens and max_length < tokenizer.num_special_tokens_to_add(pair=False):
            raise ValueError("max_length is smaller than the required special tokens")
        self.tokenizer.padding_side = "right"
        self.tokenizer.truncation_side = "right"

    @property
    def metadata(self) -> dict:
        """JSON-serializable settings for a future embedding/index manifest."""

        tokenizer_metadata = dict(getattr(self.tokenizer, "_rag_pipeline_metadata", {}))
        tokenizer_metadata.setdefault("tokenizer_name", getattr(self.tokenizer, "name_or_path", None))
        tokenizer_metadata.setdefault("requested_revision", None)
        tokenizer_metadata.setdefault(
            "resolved_revision", getattr(self.tokenizer, "init_kwargs", {}).get("_commit_hash")
        )
        return {
            "query_encoder": _model_metadata(self.query_encoder),
            "doc_encoder": _model_metadata(self.doc_encoder),
            "tokenizer": tokenizer_metadata,
            "max_length": self.max_length,
            "add_special_tokens": self.add_special_tokens,
            "norm_query": self.norm_query,
            "norm_doc": self.norm_doc,
            "lower_case": self.lower_case,
            "normalize_text": self.normalize_text,
            "passage_format": "title + space + text when title is nonempty",
            "padding_side": self.tokenizer.padding_side,
            "truncation_side": self.tokenizer.truncation_side,
            "pooling_dtype": "float32",
            "output_dtype": "float32",
        }

    def _preprocess(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("encoder input must be a non-empty string")
        # Preserve the preprocessing order in the reference DenseEncoderModel.
        if self.normalize_text:
            text = text_normalization.normalize(text)
        if self.lower_case:
            text = text.lower()
        if not text.strip():
            raise ValueError("encoder input is empty after preprocessing")
        return text

    def _encode(self, texts, model, normalize):
        model.eval()
        with torch.inference_mode():
            encoded = self.tokenizer.batch_encode_plus(
                texts,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                add_special_tokens=self.add_special_tokens,
                return_tensors="pt",
            )
            encoded = {key: value.to(_model_device(model)) for key, value in encoded.items()}
            embeddings = model(**encoded, normalize=normalize)
            if tuple(embeddings.shape) != (len(texts), self.dimension):
                raise ValueError("encoder returned an unexpected embedding shape")
            result = embeddings.detach().to(device="cpu", dtype=torch.float32).numpy()
        if not np.isfinite(result).all():
            raise ValueError("encoder returned non-finite embeddings")
        return np.ascontiguousarray(result)

    @staticmethod
    def _passage(document, require_id=False):
        if isinstance(document, Document):
            identifier, title, text = document.id, document.title, document.text
        elif isinstance(document, Mapping):
            identifier = document.get("id")
            title, text = document.get("title"), document.get("text")
        else:
            raise ValueError("corpus entries must be Document objects or dictionaries")
        title = "" if title is None else title
        if not isinstance(title, str) or not isinstance(text, str) or not text.strip():
            raise ValueError("corpus entries need string title and non-empty string text")
        if require_id:
            if isinstance(identifier, bool) or not isinstance(identifier, (str, int)) or not str(identifier).strip():
                raise ValueError("streaming corpus entries require a non-empty string or integer id")
            identifier = str(identifier)
        return identifier, title + " " + text if title else text

    @staticmethod
    def _batches(values, batch_size):
        if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
            raise ValueError("corpus must be an iterable of passages")
        iterator = iter(values)
        while batch := list(islice(iterator, batch_size)):
            yield batch

    def encode_queries(self, queries: Sequence[str], batch_size=32, **kwargs) -> np.ndarray:
        """Encode a finite sequence of questions, preserving order."""

        _positive_integer(batch_size, "batch_size")
        if isinstance(queries, (str, bytes)) or not isinstance(queries, Sequence):
            raise ValueError("queries must be a sequence of strings, not a single string")
        queries = [self._preprocess(query) for query in queries]
        batches = [
            self._encode(queries[start:start + batch_size], self.query_encoder, self.norm_query)
            for start in range(0, len(queries), batch_size)
        ]
        return np.concatenate(batches) if batches else np.empty((0, self.dimension), dtype=np.float32)

    def encode_corpus(self, corpus, batch_size=32, **kwargs) -> np.ndarray:
        """Reference finite corpus API; dictionaries do not require an ID.

        The result accumulates all embeddings. Use iter_encode_corpus for large
        corpora and preserve (ID, embedding) alignment without accumulating them.
        """

        _positive_integer(batch_size, "batch_size")
        batches = []
        for batch in self._batches(corpus, batch_size):
            texts = [self._preprocess(self._passage(document)[1]) for document in batch]
            batches.append(self._encode(texts, self.doc_encoder, self.norm_doc))
        return np.concatenate(batches) if batches else np.empty((0, self.dimension), dtype=np.float32)

    def iter_encode_corpus(self, corpus, batch_size=32):
        """Yield (document_ids, embeddings) batches, requiring a source ID.

        Consumes one batch at a time, without sorting, deduplicating or rewriting
        input documents. Repeated IDs remain repeated, as in the source corpus.
        """

        _positive_integer(batch_size, "batch_size")
        for batch in self._batches(corpus, batch_size):
            identifiers, texts = [], []
            for document in batch:
                identifier, text = self._passage(document, require_id=True)
                identifiers.append(identifier)
                texts.append(self._preprocess(text))
            yield identifiers, self._encode(texts, self.doc_encoder, self.norm_doc)

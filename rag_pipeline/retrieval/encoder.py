# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Adapted from the DenseEncoderModel in EXIT-RAG/utils/src/beir_utils.py and
# facebookresearch/contriever/src/beir_utils.py. Licensed under CC BY-NC 4.0;
# https://creativecommons.org/licenses/by-nc/4.0/
# Changes: CPU/CUDA placement, streaming, Document inputs, validation, metadata.

"""DenseEncoderModel with the query/corpus API used by the EXIT utilities."""

import builtins
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from importlib.util import find_spec, module_from_spec
from itertools import islice
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from .. import Document
from . import normalize_text as text_normalization


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _model_device(model):
    return next(model.parameters()).device


def _gather_embeddings(embeddings):
    size = torch.tensor([len(embeddings)], device=embeddings.device, dtype=torch.int)
    sizes = [torch.zeros_like(size) for _ in range(dist.get_world_size())]
    dist.all_gather(sizes, size)
    counts = [int(value.item()) for value in sizes]
    maximum = max(counts)
    if maximum == 0:
        return embeddings
    padded = embeddings.new_empty((maximum, embeddings.shape[1]))
    padded[:len(embeddings)] = embeddings
    gathered = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(gathered, padded)
    return torch.cat([value[:count] for value, count in zip(gathered, counts)], dim=0)


@cache
def _load_utils_encoder():
    spec = find_spec("utils.src.beir_utils")
    if spec is None or spec.loader is None:
        raise ImportError("The bundled EXIT encoder could not be found")
    module = module_from_spec(spec)
    legacy_src = SimpleNamespace(
        normalize_text=text_normalization,
        dist_utils=SimpleNamespace(varsize_gather_nograd=_gather_embeddings),
    )

    def import_dependency(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in ("src", "src.dist_utils"):
            return legacy_src
        return builtins.__import__(name, globals, locals, fromlist, level)

    # Resolve the EXIT imports inside its module without registering a top-level src.
    module.__dict__["__builtins__"] = dict(vars(builtins), __import__=import_dependency)
    spec.loader.exec_module(module)
    return module.DenseEncoderModel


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
    Distributed calls split identical inputs by rank and gather in input order.
    Outputs are CPU NumPy float32. CUDA without a process group uses the
    encoder from the EXIT utilities.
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
        self.doc_encoder = doc_encoder
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.add_special_tokens = add_special_tokens
        self.norm_query = norm_query
        self.norm_doc = norm_doc
        self.lower_case = lower_case
        self.normalize_text = normalize_text
        self.dimension = query_encoder.config.hidden_size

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
            "doc_encoder": _model_metadata(self.doc_encoder) if self.doc_encoder is not None else None,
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
            "pooling_dtype": "model_output",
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
        device = _model_device(model)
        if device.type == "cuda" and not (dist.is_available() and dist.is_initialized()):
            return self._encode_with_utils(texts, model, normalize, device)
        with torch.no_grad():
            encoded = self.tokenizer.batch_encode_plus(
                texts,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                add_special_tokens=self.add_special_tokens,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            embeddings = model(**encoded, normalize=normalize)
            self._validate_embeddings(embeddings, len(texts))
            return embeddings.detach().cpu()

    def _encode_with_utils(self, texts, model, normalize, device):
        try:
            utils_encoder = _load_utils_encoder()
        except ModuleNotFoundError as error:
            if error.name != "beir":
                raise
            raise ImportError(
                'The CUDA encoder requires the retrieval extra: pip install -e ".[retrieval]"'
            ) from error

        def forward(**inputs):
            embeddings = model(**inputs)
            self._validate_embeddings(embeddings, len(texts))
            return embeddings.detach().to(dtype=torch.float32)

        # Passage inputs already have their title and text joined and preprocessed.
        encoder = utils_encoder(
            forward,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            add_special_tokens=self.add_special_tokens,
            norm_query=normalize,
        )
        with torch.cuda.device(device):
            return torch.from_numpy(encoder.encode_queries(texts, batch_size=len(texts)))

    def _validate_embeddings(self, embeddings, batch_size):
        if tuple(embeddings.shape) != (batch_size, self.dimension):
            raise ValueError("encoder returned an unexpected embedding shape")
        if not torch.isfinite(embeddings).all():
            raise ValueError("encoder returned non-finite embeddings")

    def _encode_texts(self, texts, model, normalize, batch_size):
        distributed = dist.is_available() and dist.is_initialized()
        if distributed:
            indices = np.array_split(range(len(texts)), dist.get_world_size())[dist.get_rank()]
            texts = [texts[index] for index in indices]
        error = None
        try:
            batches = [
                self._encode(texts[start:start + batch_size], model, normalize)
                for start in range(0, len(texts), batch_size)
            ]
            embeddings = torch.cat(batches, dim=0) if batches else torch.empty(
                (0, self.dimension), dtype=next(model.parameters()).dtype,
            )
        except Exception as caught:
            if not distributed:
                raise
            error = f"rank {dist.get_rank()}: {type(caught).__name__}: {caught}"
        if distributed:
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, error)
            if any(errors):
                raise RuntimeError("distributed encoding failed: " + "; ".join(value for value in errors if value))
            embeddings = _gather_embeddings(embeddings.to(_model_device(model)))
        return np.ascontiguousarray(embeddings.to(device="cpu", dtype=torch.float32).numpy())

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

    def encode_queries(self, queries: Sequence[str], batch_size, **kwargs) -> np.ndarray:
        """Encode a finite sequence of questions, preserving order."""

        _positive_integer(batch_size, "batch_size")
        if isinstance(queries, (str, bytes)) or not isinstance(queries, Sequence):
            raise ValueError("queries must be a sequence of strings, not a single string")
        queries = [self._preprocess(query) for query in queries]
        return self._encode_texts(queries, self.query_encoder, self.norm_query, batch_size)

    def encode_corpus(self, corpus, batch_size, **kwargs) -> np.ndarray:
        """Reference finite corpus API; dictionaries do not require an ID.

        The result accumulates all embeddings. Use iter_encode_corpus for large
        corpora and preserve (ID, embedding) alignment without accumulating them.
        """

        _positive_integer(batch_size, "batch_size")
        if dist.is_available() and dist.is_initialized():
            texts = [self._preprocess(self._passage(document)[1]) for batch in self._batches(corpus, batch_size) for document in batch]
            return self._encode_texts(texts, self.doc_encoder, self.norm_doc, batch_size)
        batches = []
        for batch in self._batches(corpus, batch_size):
            texts = [self._preprocess(self._passage(document)[1]) for document in batch]
            batches.append(self._encode_texts(texts, self.doc_encoder, self.norm_doc, batch_size))
        return np.concatenate(batches) if batches else np.empty((0, self.dimension), dtype=np.float32)

    def iter_encode_corpus(self, corpus, batch_size):
        """Yield (document_ids, embeddings) batches, requiring a source ID.

        Consumes one batch at a time, without sorting, deduplicating or rewriting
        input documents. Repeated IDs remain repeated, as in the source corpus.
        In a distributed group, all ranks supply identical ordered inputs;
        each yielded window contains at most batch_size * world_size documents.
        """

        _positive_integer(batch_size, "batch_size")
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        for batch in self._batches(corpus, batch_size * world_size):
            identifiers = []
            for document in batch:
                identifier, _ = self._passage(document, require_id=True)
                identifiers.append(identifier)
            yield identifiers, self.encode_corpus(batch, batch_size=batch_size)

"""Compose an injected encoder, index and passage mapping for dense retrieval.

No model or FAISS imports are needed here; each component can also be used
separately by a paper's experiment code.
"""

from collections.abc import Mapping, Sequence
from numbers import Integral

from ..types import Document


class DenseRetriever:
    """Return scored source passages, preserving the index's order and scores.

    The caller supplies compatible query/document encoders and a corpus mapping
    (e.g. data.load_passages). The CLI additionally checks artifact provenance.
    """

    def __init__(self, encoder, index, passages: Mapping[str, Document]):
        if encoder.dimension != index.vector_sz:
            raise ValueError("encoder dimension does not match the index")
        if not isinstance(passages, Mapping):
            raise ValueError("passages must map string IDs to Document objects")
        self.encoder = encoder
        self.index = index
        self.passages = passages
        self.corpus_metadata = None

    @classmethod
    def from_index(cls, index_dir, passages, *, encoder_device="cpu", encoder_dtype="float32",
                   index_device="cpu", use_float16=False, cache_dir=None, local_files_only=False):
        """Load a verified artifact/corpus and its recorded query encoder."""
        from .loading import load_from_index
        return load_from_index(index_dir, passages, encoder_device=encoder_device, encoder_dtype=encoder_dtype,
                               index_device=index_device, use_float16=use_float16,
                               cache_dir=cache_dir, local_files_only=local_files_only)

    @property
    def metadata(self):
        return {"encoder": self.encoder.metadata, "index": self.index.metadata,
                "corpus": self.corpus_metadata,
                "execution": {"index_device": self.index.device, "use_float16": self.index.use_float16,
                              "float16_quantized": self.index.float16_quantized}}

    def close(self):
        close = getattr(self.passages, "close", None)
        if close is not None:
            close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def retrieve(self, questions: Sequence[str], top_k=20, batch_size=32) -> list[list[Document]]:
        """Retrieve a list of passages per question; an empty sequence returns [].

        A single string is not a batch. Questions must be nonblank strings.
        Query embeddings are processed in bounded batches; the finite returned
        result list still grows with the number of questions and Top-k.
        """
        for name, value in (("top_k", top_k), ("batch_size", batch_size)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(questions, (str, bytes)) or not isinstance(questions, Sequence):
            raise ValueError("questions must be a sequence of non-empty strings")
        if any(not isinstance(question, str) or not question.strip() for question in questions):
            raise ValueError("questions must be a sequence of non-empty strings")
        results = []
        for start in range(0, len(questions), batch_size):
            batch = questions[start:start + batch_size]
            vectors = self.encoder.encode_queries(batch, batch_size=batch_size)
            matches = self.index.search_knn(vectors, top_docs=top_k, index_batch_size=batch_size)
            if len(matches) != len(batch):
                raise ValueError("index result count does not match the question count")
            for ids, scores in matches:
                if len(ids) != len(scores):
                    raise ValueError("index ID and score counts do not match")
                documents = []
                if hasattr(self.passages, "get_many"):
                    try:
                        found = self.passages.get_many(ids)
                    except KeyError as error:
                        raise ValueError(f"indexed passage is missing from corpus: {error}") from error
                    results.append([Document(doc.id, doc.title, doc.text, float(score)) for doc, score in zip(found, scores)])
                    continue
                for identifier, score in zip(ids, scores):
                    if identifier not in self.passages:
                        raise ValueError(f"indexed passage ID {identifier!r} is missing from the corpus")
                    passage = self.passages[identifier]
                    if not isinstance(passage, Document) or passage.id != identifier:
                        raise ValueError(f"passage mapping entry {identifier!r} must be a matching Document")
                    documents.append(Document(passage.id, passage.title, passage.text, float(score)))
                results.append(documents)
        return results

"""Compose an injected encoder, index and passage mapping for dense retrieval.

No model or FAISS imports are needed here; each component can also be used
separately by a paper's experiment code.
"""

from collections.abc import Mapping, Sequence
import json
import logging
from numbers import Integral
from pathlib import Path

from .. import Document
from .._artifacts import file_info
from . import DEFAULT_BATCH_SIZE


logger = logging.getLogger(__name__)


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
    def from_index(cls, index_dir, passages, *, encoder_device="cpu", index_device="cpu", use_float16=False):
        """Load a verified artifact/corpus and its recorded query encoder."""
        from ..data import load_passages
        from .index import Indexer, _read_index_manifest

        directory = Path(index_dir)
        with (directory / "manifest.json").open(encoding="utf-8") as stream:
            kind = json.load(stream).get("kind")
        if kind == "sharded_faiss_index":
            if use_float16:
                raise ValueError("full-corpus shards use float32 only")
            from ..data import SQLitePassageStore
            from .shards import ShardedIndex
            store = SQLitePassageStore(passages)
            try:
                sharded = ShardedIndex(directory, store, device=index_device)
                embedding = _embedding_provenance(sharded.metadata)
                encoder = _load_query_encoder(embedding["encoder"], device=encoder_device)
                retriever = DenseRetriever(encoder, sharded, store)
                retriever.corpus_metadata = store.identity
                return retriever
            except BaseException:
                store.close()
                raise
        manifest = _read_index_manifest(directory)
        index = Indexer(manifest["dimension"], manifest.get("n_subquantizers", 0), manifest.get("n_bits", 8),
                        device=index_device, use_float16=use_float16)
        index.deserialize_from(directory)
        embedding = _embedding_provenance(index.metadata)
        corpus = Path(passages)
        before = corpus.stat()
        source = embedding["source"]
        logger.info("Verifying corpus, then loading selected passage text into RAM")
        info = file_info(corpus)
        if any(info[key] != source[key] for key in ("size_bytes", "sha256")):
            raise ValueError("corpus size/SHA-256 differs from the source used for embeddings")
        loaded = load_passages(corpus, limit=source["limit"])
        after = corpus.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("corpus changed while loading passages")
        if len(loaded) != embedding["total_passages"]:
            raise ValueError("loaded passage count differs from the embedding manifest")
        if any(identifier not in loaded for identifier in index.index_id_to_db_id):
            raise ValueError("index contains passage IDs missing from the corpus")
        encoder = _load_query_encoder(embedding["encoder"], device=encoder_device)
        retriever = DenseRetriever(encoder, index, loaded)
        retriever.corpus_metadata = {"path": str(corpus.resolve()), **info, "limit": source["limit"]}
        return retriever

    @classmethod
    def from_prebuilt_shards(cls, index_dir, passages, *, encoder, index_device="cpu"):
        """Open manifestless shards whose vectors follow the full passage store's row order.

        The caller supplies the matching query encoder and confirms the row order.
        """
        from ..data import SQLitePassageStore
        from .shards import ShardedIndex

        store = SQLitePassageStore(passages)
        try:
            index = ShardedIndex(index_dir, store, device=index_device, _prebuilt=True)
            retriever = cls(encoder, index, store)
            retriever.corpus_metadata = index.metadata["store"]
            return retriever
        except BaseException:
            store.close()
            raise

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

    def retrieve(self, questions: Sequence[str], top_k=20, batch_size=DEFAULT_BATCH_SIZE) -> list[list[Document]]:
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


def _embedding_provenance(index_metadata):
    """Require the embedded provenance snapshot, not the original artifact path."""
    try:
        embedding = index_metadata["source"]["embedding_manifest"]
        if embedding["kind"] != "passage_embeddings" or embedding["complete"] is not True:
            raise ValueError("expected completed passage embeddings")
        if type(embedding["format_version"]) is not int or embedding["format_version"] != 1:
            raise ValueError("unsupported embedding format version")
        if embedding["config"]["dimension"] != index_metadata["dimension"]:
            raise ValueError("embedding dimension differs from index")
        if embedding["total_passages"] != index_metadata["vectors"]:
            raise ValueError("embedding passage count differs from index")
        source = embedding["source"]
        if not isinstance(source["sha256"], str) or len(source["sha256"]) != 64:
            raise ValueError("missing corpus SHA-256")
        if type(source["size_bytes"]) is not int or source["size_bytes"] < 0:
            raise ValueError("invalid corpus size")
        if source["limit"] is not None and (type(source["limit"]) is not int or source["limit"] < 1):
            raise ValueError("invalid corpus limit")
        if not isinstance(embedding["encoder"], dict):
            raise ValueError("missing encoder configuration")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "index needs valid corpus/encoder metadata from build_index; "
            f"rebuild it from completed embeddings ({error})"
        ) from error
    return embedding


def _load_query_encoder(metadata, *, device):
    from rag_pipeline.retrieval import DenseEncoderModel, load_retriever

    try:
        query = metadata["query_encoder"]
        tokenizer = metadata["tokenizer"]
        name = query["model_name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("query model_name is missing")
        if not isinstance(tokenizer["tokenizer_name"], str) or not tokenizer["tokenizer_name"].strip():
            raise ValueError("tokenizer_name is missing")
        for field in ("requested_revision", "resolved_revision"):
            for identity in (query, tokenizer):
                if identity[field] is not None and not isinstance(identity[field], str):
                    raise ValueError(f"invalid {field}")
        if query["pooling"] not in {"average", "cls"}:
            raise ValueError("unsupported query pooling")
        if type(query["dimension"]) is not int or query["dimension"] < 1:
            raise ValueError("invalid query dimension")
        options = {key: metadata[key] for key in (
            "max_length", "add_special_tokens", "norm_query", "norm_doc", "lower_case", "normalize_text",
        )}
        if type(options["max_length"]) is not int or options["max_length"] < 1:
            raise ValueError("invalid max_length")
        if any(type(value) is not bool for key, value in options.items() if key != "max_length"):
            raise ValueError("encoder preprocessing flags must be booleans")
        if any(metadata[field] not in {"left", "right"} for field in ("padding_side", "truncation_side")):
            raise ValueError("unsupported padding/truncation side")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"index has unsupported or missing encoder metadata: {error}") from error
    model, tokenizer, _ = load_retriever(name, device=device)
    model.eval()
    encoder = DenseEncoderModel(model, doc_encoder=model, tokenizer=tokenizer, **options)
    if encoder.dimension != query["dimension"]:
        raise ValueError("loaded query model dimension differs from saved encoder metadata")
    actual = encoder.metadata
    if actual["query_encoder"]["pooling"] != query["pooling"]:
        raise ValueError("loaded query pooling differs from saved encoder metadata")
    if actual["tokenizer"]["tokenizer_name"] != metadata["tokenizer"]["tokenizer_name"]:
        raise ValueError("loaded tokenizer differs from saved encoder metadata")
    for field in ("padding_side", "truncation_side"):
        if actual[field] != metadata[field]:
            raise ValueError(f"loaded {field} differs from saved encoder metadata")
    for component in ("query_encoder", "tokenizer"):
        saved_revision = metadata[component]["resolved_revision"]
        if saved_revision is not None and actual[component]["resolved_revision"] != saved_revision:
            raise ValueError("loaded query model/tokenizer revision differs from the saved revision")
    return encoder

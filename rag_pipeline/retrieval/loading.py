"""Load a retriever from verified index/encoder/corpus provenance."""

import logging
from pathlib import Path

from ..data import load_passages
from .._artifacts import file_info

logger = logging.getLogger(__name__)


def _embedding_metadata(index_metadata):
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


def _load_encoder(metadata, *, device, dtype, cache_dir, local_files_only):
    from rag_pipeline.retrieval import DenseEncoderModel, load_retriever

    try:
        query = metadata["query_encoder"]
        tokenizer = metadata["tokenizer"]
        name = query["model_name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("query model_name is missing")
        if tokenizer["tokenizer_name"] != name:
            raise ValueError("CLI requires the tokenizer saved with the query checkpoint")
        for field in ("requested_revision", "resolved_revision"):
            for identity in (query, tokenizer):
                if identity[field] is not None and not isinstance(identity[field], str):
                    raise ValueError(f"invalid {field}")
        if tokenizer["resolved_revision"] != query["resolved_revision"]:
            raise ValueError("query model and tokenizer revisions differ")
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
        if metadata["padding_side"] != "right" or metadata["truncation_side"] != "right":
            raise ValueError("only right padding/truncation are supported")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"index has unsupported or missing encoder metadata: {error}") from error
    model, tokenizer, _ = load_retriever(
        name, pooling=query["pooling"],
        revision=query["resolved_revision"] or query["requested_revision"],
        cache_dir=cache_dir, device=device, dtype=dtype, local_files_only=local_files_only,
    )
    encoder = DenseEncoderModel(model, tokenizer=tokenizer, **options)
    if encoder.dimension != query["dimension"]:
        raise ValueError("loaded query model dimension differs from saved encoder metadata")
    actual = encoder.metadata
    if query["resolved_revision"] is not None and (
        actual["query_encoder"]["resolved_revision"] != query["resolved_revision"]
        or actual["tokenizer"]["resolved_revision"] != query["resolved_revision"]
    ):
        raise ValueError("loaded query model/tokenizer revision differs from the saved revision")
    return encoder



def load_from_index(index_dir, passages, *, encoder_device="cpu", encoder_dtype="float32",
                    index_device="cpu", use_float16=False, cache_dir=None, local_files_only=False):
    from .index import Indexer, _read_index_manifest
    from .retriever import DenseRetriever

    directory = Path(index_dir)
    import json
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
            embedding = _embedding_metadata(sharded.metadata)
            encoder = _load_encoder(embedding["encoder"], device=encoder_device, dtype=encoder_dtype,
                                    cache_dir=cache_dir, local_files_only=local_files_only)
            retriever = DenseRetriever(encoder, sharded, store)
            retriever.corpus_metadata = store.identity
            return retriever
        except BaseException:
            store.close()
            raise
    manifest = _read_index_manifest(directory)
    index = Indexer(manifest["dimension"], device=index_device, use_float16=use_float16)
    index.deserialize_from(directory)
    embedding = _embedding_metadata(index.metadata)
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
    encoder = _load_encoder(embedding["encoder"], device=encoder_device, dtype=encoder_dtype,
                            cache_dir=cache_dir, local_files_only=local_files_only)
    retriever = DenseRetriever(encoder, index, loaded)
    retriever.corpus_metadata = {"path": str(corpus.resolve()), **info, "limit": source["limit"]}
    return retriever


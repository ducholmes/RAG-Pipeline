"""EXIT-compatible dense encoding APIs, with optional model dependencies.

Importing rag_pipeline or its data package never imports these dependencies.
Models are loaded only by an explicit load_retriever call.
"""

__all__ = ["Contriever", "DenseEncoderModel", "DenseRetriever", "load_retriever", "EmbeddingError", "embed_passages", "iter_embeddings", "Indexer", "build_index", "ShardedIndex", "retrieve_to_file"]

DEFAULT_BATCH_SIZE = 128


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        if name == "ShardedIndex":
            from .shards import ShardedIndex
            return ShardedIndex
        if name == "retrieve_to_file":
            from .sharded_retrieval import retrieve_to_file
            return retrieve_to_file
        if name == "DenseRetriever":
            from .retriever import DenseRetriever

            return DenseRetriever
        if name in {"Indexer", "build_index"}:
            from .index import Indexer, build_index

            return {"Indexer": Indexer, "build_index": build_index}[name]
        if name in {"EmbeddingError", "embed_passages", "iter_embeddings"}:
            from . import embeddings

            return getattr(embeddings, name)
        if name == "DenseEncoderModel":
            from .encoder import DenseEncoderModel

            return DenseEncoderModel
        from .contriever import Contriever, load_retriever

        return {"Contriever": Contriever, "load_retriever": load_retriever}[name]
    except ModuleNotFoundError as error:
        if name in {"Indexer", "build_index", "ShardedIndex", "retrieve_to_file"} and error.name in {"numpy", "faiss"}:
            raise ImportError(
                'FAISS indexing requires an extra: pip install -e ".[index]" (CPU) '
                'or pip install -e ".[index-gpu]" (CUDA 12); install only one FAISS distribution.'
            ) from error
        if error.name in {"numpy", "torch", "transformers"}:
            raise ImportError(
                'Dense encoding requires the retrieval extra: pip install -e ".[retrieval]"'
            ) from error
        raise

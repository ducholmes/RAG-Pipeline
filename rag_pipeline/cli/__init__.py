"""Command implementations for RAG-Pipeline."""


def _load_retriever(args):
    from rag_pipeline.retrieval import DenseRetriever

    if args.prebuilt_shards_encoder is None:
        return DenseRetriever.from_index(
            args.index_dir, args.passages, encoder_device=args.encoder_device,
            index_device=args.index_device, use_float16=args.use_float16,
        )
    if args.use_float16:
        raise ValueError("full-corpus shards use float32 only")

    import json
    from pathlib import Path
    from rag_pipeline.retrieval.retriever import _load_query_encoder

    config_path = Path(args.prebuilt_shards_encoder)
    try:
        metadata = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise ValueError(f"{config_path}: invalid encoder JSON: {error}") from error
    encoder = _load_query_encoder(metadata, device=args.encoder_device)
    return DenseRetriever.from_prebuilt_shards(
        args.index_dir, args.passages, encoder=encoder, index_device=args.index_device,
    )

"""Generate resumable Contriever-style passage embedding artifacts."""

import argparse
import logging
import os
import sys

from rag_pipeline.retrieval import DEFAULT_BATCH_SIZE

def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="Encode a passage corpus into resumable pickle files")
    parser.add_argument("--passages", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name_or_path", default="facebook/contriever-msmarco")
    parser.add_argument("--per_gpu_batch_size", type=_positive_int, default=DEFAULT_BATCH_SIZE, help="inference batch size per process on CPU or CUDA")
    parser.add_argument("--passage_maxlength", type=_positive_int, default=512)
    parser.add_argument("--passages_per_file", type=_positive_int, default=100000)
    parser.add_argument("--prefix", default="passages")
    parser.add_argument("--limit", type=_positive_int)
    parser.add_argument("--device")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lowercase", action="store_true")
    parser.add_argument("--normalize_text", action="store_true")
    parser.add_argument("--norm_doc", action="store_true")
    parser.add_argument("--memory_budget_mb", type=float)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    owns_group = False
    try:
        import torch
        from rag_pipeline.retrieval import DenseEncoderModel, embed_passages, load_retriever

        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            local_rank = int(os.environ["LOCAL_RANK"])
            device = torch.device(args.device or "cuda")
            if device.type != "cuda" or not torch.cuda.is_available():
                raise ValueError("distributed embedding launch requires CUDA and NCCL; use one process for CPU")
            if device.index is not None and device.index != local_rank:
                raise ValueError("--device must match LOCAL_RANK; omit --device or use cuda with torchrun")
            torch.cuda.set_device(local_rank)
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(backend="nccl", init_method="env://")
                owns_group = True
        model, tokenizer, _ = load_retriever(args.model_name_or_path, device=args.device)
        model.eval()
        encoder = DenseEncoderModel(
            model, doc_encoder=model, tokenizer=tokenizer, max_length=args.passage_maxlength,
            lower_case=args.lowercase, normalize_text=args.normalize_text, norm_doc=args.norm_doc,
        )
        manifest = embed_passages(
            encoder, args.passages, args.output_dir, batch_size=args.per_gpu_batch_size,
            passages_per_file=args.passages_per_file, prefix=args.prefix,
            limit=args.limit, resume=args.resume,
            memory_budget_mb=args.memory_budget_mb,
        )
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(manifest.resolve())
    except (OSError, ValueError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        if owns_group:
            torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

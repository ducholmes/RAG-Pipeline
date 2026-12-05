"""A passage-selection demo showing how a paper imports the experiment runner.

Replace compress() with an adapter around the paper's own method. This demo
keeps the first retrieved passage; it does not implement a paper algorithm.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--reader_model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--top_k", type=int, default=20)
    args = parser.parse_args()

    from rag_pipeline.pipeline import RAGPipeline, run_experiment
    from rag_pipeline.reader import TransformersReader, format_context

    def compress(question, documents):
        return format_context(documents[:1])

    reader = TransformersReader(args.reader_model, device=args.device, dtype=args.dtype)
    pipeline = RAGPipeline(reader, compressor=compress, method_name="first_passage_demo", method_config={"keep_passages": 1})
    run_experiment(pipeline, args.input, args.output_dir, mode="cached", top_k=args.top_k)


if __name__ == "__main__":
    main()

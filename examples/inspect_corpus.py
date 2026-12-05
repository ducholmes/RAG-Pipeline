"""Run after installing rag-pipeline, from this or another project directory."""

import argparse

from rag_pipeline.data import iter_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a few source passages")
    parser.add_argument("corpus")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    for document in iter_corpus(args.corpus, limit=args.limit):
        print(f"[{document.id}] {document.title}\n{document.text}\n")


if __name__ == "__main__":
    main()

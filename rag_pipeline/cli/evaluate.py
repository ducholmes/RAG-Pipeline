"""Score existing reader/experiment predictions without model dependencies."""

import argparse
import json
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate EXIT-style answer EM/F1, tokens and latency")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args(argv)
    try:
        from rag_pipeline.evaluation import evaluate_predictions
        result = evaluate_predictions(args.input, args.output_dir)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

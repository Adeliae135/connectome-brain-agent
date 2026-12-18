"""Command-line entry point for native H01 C3 Avro ingestion."""
import argparse
import json

from .h01 import build_h01_connectome


def main():
    parser = argparse.ArgumentParser(
        description="Stream H01 C3 Avro synapse exports into a provenance-aware graph."
    )
    parser.add_argument("--input", required=True, help="Avro shard or directory of shards")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--batch-size", type=int, default=10000)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    result = build_h01_connectome(args.input, args.output, batch_size=args.batch_size)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

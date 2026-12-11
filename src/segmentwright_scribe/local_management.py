"""Dispatch optional runtime management without loading ML dependencies."""

import argparse
import json
import sys


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="segmentwright-scribe local")
    parser.add_argument("command", choices=("install", "doctor"))
    parser.add_argument(
        "--preset",
        choices=("granite-qwen", "haas-ja", "cohere"),
        default="granite-qwen",
        help="Local preset to manage (default: granite-qwen).",
    )
    args = parser.parse_args(argv)
    if args.preset == "granite-qwen":
        from .local.runtime import main as granite_main

        return granite_main([args.command])
    if args.preset == "cohere":
        from .cohere import runtime
    else:
        from .haas import runtime

    try:
        result = runtime.install() if args.command == "install" else runtime.doctor()
        print(json.dumps(result, indent=2))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"segmentwright-scribe local: {exc or 'Cancelled.'}", file=sys.stderr)
        return 1

#!/usr/bin/env python3
"""Create a deterministic small train/eval split from the released split."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=8)
    parser.add_argument("--eval", type=int, default=2)
    args = parser.parse_args()

    source = json.loads(args.source.read_text())
    split = {"train": source["train"][: args.train], "eval": source["eval"][: args.eval]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(split, indent=2))
    print(json.dumps(split, indent=2))


if __name__ == "__main__":
    main()


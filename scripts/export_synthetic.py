#!/usr/bin/env python3
import _bootstrap
import argparse
import json
from pathlib import Path
from persona_robot_bench.datasets.synthetic import SyntheticDataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="data/processed/synthetic/samples.json")
    args = parser.parse_args()
    ds = SyntheticDataset(args.root).prepare()
    if not ds.samples:
        parser.error("No existing task configs found")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps([s.to_dict() for s in ds.samples.values()], indent=2) + "\n")
    print(f"Exported {len(ds.samples)} authored examples from existing task configs")

if __name__ == "__main__": main()

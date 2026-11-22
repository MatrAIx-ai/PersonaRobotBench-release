#!/usr/bin/env python3
import _bootstrap
import argparse
import json
from pathlib import Path
from persona_robot_bench.datasets.registry import ADAPTERS, get_dataset

def main():
    p = argparse.ArgumentParser(description="Validate bounded manifests and export the unified schema; no implicit downloads")
    p.add_argument("dataset", choices=[*ADAPTERS, "all"])
    p.add_argument("--root", default=".")
    p.add_argument("--manifest")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    for name in ADAPTERS if args.dataset == "all" else [args.dataset]:
        path = args.manifest or str(Path(args.root) / "manifests" / f"{name}.json")
        ds = get_dataset(name, path, args.root).prepare()
        if args.export:
            out = Path(args.root) / "data/processed" / name / "samples.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps([s.to_dict() for s in ds.samples.values()], indent=2) + "\n")
        print(json.dumps(ds.summary()))

if __name__ == "__main__": main()

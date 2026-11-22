#!/usr/bin/env python3
import _bootstrap
import argparse
import json
from pathlib import Path
from persona_robot_bench.datasets.selection import select_pilot

def main():
    p = argparse.ArgumentParser(description="Choose a bounded provenance-bearing index (default 10, explicit expansion up to 100)")
    p.add_argument("source")
    p.add_argument("output")
    p.add_argument("--limit", type=int, default=10)
    args = p.parse_args()
    source = Path(args.source)
    dest = Path(args.output)
    if source.resolve() == dest.resolve():
        p.error("Source index must not be overwritten")
    data = json.loads(source.read_text())
    data["samples"] = select_pilot(data["samples"], args.limit)
    data["selection"] = {"method": "deterministic_user_action_overlap_v1", "limit": args.limit}
    data["sample_limit"] = args.limit
    data["pilot_phase"] = "expanded_100" if args.limit > 10 else "initial_10"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Selected {len(data['samples'])} real indexed samples")

if __name__ == "__main__": main()

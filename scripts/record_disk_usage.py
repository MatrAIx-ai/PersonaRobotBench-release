#!/usr/bin/env python3
import _bootstrap
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from persona_robot_bench.datasets.registry import ADAPTERS

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--phase", default="pilot_complete")
    args = parser.parse_args()
    root = Path(args.root)
    output = root / "reports/disk_usage.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    exists = output.exists()
    with output.open("a", newline="") as stream:
        writer = csv.writer(stream)
        if not exists:
            writer.writerow(["timestamp_utc", "dataset", "path", "allocated_bytes", "du_human", "phase"])
        for dataset in ADAPTERS:
            for area in ("raw", "pilot", "processed", "v2d", "isaac"):
                path = root / "data" / area / dataset
                size = subprocess.check_output(["du", "-sB1", "-L", str(path)],text=True).split()[0] if path.exists() else "0"
                human = subprocess.check_output(["du", "-shL", str(path)],text=True).split()[0] if path.exists() else "0"
                writer.writerow([datetime.now(timezone.utc).isoformat(), dataset, str(path), size, human, args.phase])
                print(f"{dataset}: {path} {human}")

if __name__ == "__main__": main()

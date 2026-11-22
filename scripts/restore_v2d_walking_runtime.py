"""Restore only the two exact NVIDIA assets pinned by the existing walking task.

Downloads no new model family and never calls inference. Large assets remain in
ignored outputs. Existing matching files are reused; mismatching files are not
overwritten. The original manifest and policy/driver versions remain unchanged.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "motion_player/task_models/candidates/v2d_g1_walking/asset_manifest.json"
PREFIX = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def restore(output):
    manifest = json.loads(MANIFEST.read_text())
    usd = next(r for r in manifest["usd_roots"] if r["version"] == "6.0" and r["root"] == "Isaac/IsaacLab/Robots/Unitree/G1/g1_minimal.usd")
    if len(usd["files"]) != 1 or usd["missing"]:
        raise ValueError("Expected the pinned self-contained minimal G1 USD")
    policy = next(r for r in manifest["policies"] if r["version"] == "5.1")
    plan = [(Path("tree/6.0") / usd["root"], usd["files"][0]), (Path("policy/5.1/checkpoint.pt"), policy)]
    records = []
    for relative, expected in plan:
        dest = Path(output) / relative
        if not expected["url"].startswith(PREFIX):
            raise ValueError("Asset URL is outside the pinned official NVIDIA root")
        if dest.exists():
            if dest.stat().st_size != expected["bytes"] or digest(dest) != expected["sha256"]:
                raise ValueError(f"Existing asset differs; preserve and inspect it: {dest}")
            downloaded = False
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_name(dest.name + ".partial")
            if pending.exists():
                raise FileExistsError(f"Previous partial download preserved: {pending}")
            with urllib.request.urlopen(expected["url"], timeout=60) as response, pending.open("xb") as stream:
                if not response.url.startswith(PREFIX):
                    raise ValueError("Unexpected asset redirect")
                count = 0
                while block := response.read(1 << 20):
                    count += len(block)
                    if count > expected["bytes"]:
                        raise ValueError("Asset exceeds pinned byte count")
                    stream.write(block)
            if pending.stat().st_size != expected["bytes"] or digest(pending) != expected["sha256"]:
                raise ValueError(f"Downloaded asset does not match original manifest: {pending}")
            pending.rename(dest)
            downloaded = True
        records.append(dict(relative_path=str(relative), url=expected["url"], bytes=dest.stat().st_size,
                            sha256=digest(dest), downloaded=downloaded))
    result = dict(status="PINNED_ASSETS_RESTORED", original_manifest_sha256=digest(MANIFEST),
                  bytes=sum(r["bytes"] for r in records), files=records,
                  model_calls=0, inference_executed=False,
                  scope="Existing free-base 37-joint G1 velocity-task dependencies; not 29-DOF G1 fixture or source gait reproduction")
    (Path(output) / "restoration.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/v2d_tasks/_g1_walk_dev/assets")
    args = parser.parse_args()
    report = restore(args.out)
    print(json.dumps({k: report[k] for k in ("status", "bytes", "model_calls")}))

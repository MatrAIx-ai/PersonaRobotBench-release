#!/usr/bin/env python3
"""Audit actual manifest files and local asset hashes without simulation."""
import _bootstrap
import argparse
import hashlib
import json
from pathlib import Path
from persona_robot_bench.datasets.registry import ADAPTERS, get_dataset
from persona_robot_bench.datasets.synthetic import SyntheticDataset
from persona_robot_bench.datasets.limits import manifest_sample_limit

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--output", type=Path, help="Save a new audit without replacing the historical report")
    args = p.parse_args()
    root = Path(args.root)
    summaries = []
    for name in ADAPTERS:
        ds = get_dataset(name, root / "manifests" / f"{name}.json", root).prepare()
        limit = manifest_sample_limit(ds.manifest)
        if len(ds.samples) not in (0, limit):
            raise ValueError(f"Expected {limit} samples or documented inaccessible manifest: {name}")
        if not ds.samples and not ds.manifest.get("access_notes"):
            raise ValueError(f"Inaccessible manifest needs an access explanation: {name}")
        hashes, motion_hashes, asset_hashes = 0, 0, 0
        for sample in ds.samples.values():
            prov = sample.metadata["provenance"]
            path = sample.observation.get("files", {}).get("video")
            expected = prov.get("video_sha256", prov.get("sha256"))
            if path and expected:
                if digest(ds.resolve_file(path)) != expected:
                    raise ValueError(f"Source hash mismatch {sample.sample_id}")
                hashes += 1
            files = sample.observation.get("files", {})
            source_hashes = {}
            for asset in prov.get("source_files", []):
                if not isinstance(asset, dict) or not asset.get("local_path") or not asset.get("sha256"):
                    continue
                asset_path = ds.resolve_file(asset["local_path"])
                if digest(asset_path) != asset["sha256"]:
                    raise ValueError(f"Source asset hash mismatch {sample.sample_id}: {asset_path.name}")
                source_hashes[asset["local_path"]] = asset["sha256"]
                asset_hashes += 1
            motion = files.get("skeleton", files.get("motion"))
            motion_expected = (prov.get("skeleton_sha256", prov.get("xsens", {}).get("sha256"))
                               or source_hashes.get(motion))
            if motion and motion_expected:
                if digest(ds.resolve_file(motion)) != motion_expected:
                    raise ValueError(f"Motion source hash mismatch {sample.sample_id}")
                motion_hashes += 1
        summaries.append(ds.summary() | {"sample_limit": limit, "verified_video_hashes": hashes, "verified_motion_hashes": motion_hashes,
                                          "verified_additional_source_asset_hashes": asset_hashes})
    synthetic = SyntheticDataset(root).prepare()
    tasks = sorted({s.metadata["task_package"] for s in synthetic.samples.values()})
    for task in tasks:
        values = [s for s in synthetic.samples.values() if s.metadata["task_package"] == task]
        if len(values) != 2 or values[0].observation != values[1].observation or values[0].task != values[1].task:
            raise ValueError(f"Synthetic pair must keep task and observation fixed: {task}")
        if values[0].target == values[1].target:
            raise ValueError(f"Synthetic counterfactual must change the personalized target: {task}")
    report = {"status": "PASS", "datasets": summaries, "synthetic_examples": len(synthetic.samples),
              "synthetic_packages": tasks, "scope": "Manifest/schema/local-source checks; synthetic authored targets, not robot execution"}
    output = args.output or root / "reports/pilot_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__ == "__main__": main()

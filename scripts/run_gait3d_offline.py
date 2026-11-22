#!/usr/bin/env python3
"""Evaluate the locally authorized, selected Gait3D SMPL observations."""
import _bootstrap
import argparse
import json
from pathlib import Path

from persona_robot_bench.datasets.gait3d import Gait3DDataset
from persona_robot_bench.evaluation.gait import evaluate_gait3d, gait_features


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--features-output")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    manifest = Path(args.manifest) if args.manifest else root / "manifests/gait3d.json"
    dataset = Gait3DDataset(manifest, root).prepare()
    features = {}
    for sample in dataset.samples.values():
        files = sample.observation.get("files", {})
        index = files.get("smpl_sequence_index")
        if not index:
            raise ValueError(f"Missing local smpl_sequence_index: {sample.sample_id}")
        sequence = dataset.read_smpl_sequence(dataset.resolve_file(index))
        if sequence["sample_id"] != sample.sample_id or sequence["user_id"] != sample.user_id:
            raise ValueError(f"Manifest/source identity mismatch: {sample.sample_id}")
        # Bind leakage checks to the actual loaded original frame contents as well
        # as the original recording aliases supplied by the manifest.
        context = sample.metadata.get("source_context", {})
        declared = context.get("trajectory_hashes", [])
        if not set(sequence["source_frame_sha256"]).issubset(set(declared)):
            raise ValueError(f"Manifest trajectory hashes do not cover loaded source frames: {sample.sample_id}")
        features[sample.sample_id] = gait_features(sequence)
    result = evaluate_gait3d(list(dataset.samples.values()), features)
    fixture_data = bool(dataset.manifest.get("fixture_data")) or any(
        sample.metadata.get("source_kind") == "synthetic" for sample in dataset.samples.values())
    result.update(fixture_data=fixture_data, manifest_sha256=dataset.manifest_sha256,
                  source_observation="released ROMP SMPL24 joints", capture_fps=None)
    # Preserve all pair evidence once; duplicating thousands of candidate lists
    # under the metric envelope needlessly doubles the 100-sample report.
    if len(dataset.samples) > 10:
        result["auxiliary_metrics"]["counterfactual_retrieval"] = {
            key: value for key, value in result["counterfactual"].items() if key != "pairs"}
        result["auxiliary_metrics"]["counterfactual_retrieval"]["pairs_json_pointer"] = "/counterfactual/pairs"
    if fixture_data:
        result["provenance"]["episode_origin"] = "synthetic_unit_fixture"
        result["source_observation"] = "synthetic unit observations; not released participant data"
    output = Path(args.output) if args.output else root / "reports/offline_gait3d.json"
    feature_path = Path(args.features_output) if args.features_output else root / "data/processed/gait3d/gait_features.json"
    for path, payload in ((feature_path, features), (output, result)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"dataset": "gait3d", "status": result["status"],
                      "episodes": result["episode_count"], "primary_metric": result["primary_metric"],
                      "metrics": result["metrics"], "counterfactual_pairs": result["counterfactual"]["pair_count"],
                      "report": str(output)}, indent=2))
    return result


if __name__ == "__main__":
    main()

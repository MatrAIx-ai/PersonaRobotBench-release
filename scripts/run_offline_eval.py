#!/usr/bin/env python3
import _bootstrap
import argparse
import json
from pathlib import Path
from persona_robot_bench.datasets.registry import ADAPTERS, get_dataset
from persona_robot_bench.evaluation.features import video_features
from persona_robot_bench.evaluation.retrieval import evaluate
from persona_robot_bench.evaluation.persona_consistency import counterfactual_pairs

def main():
    p = argparse.ArgumentParser(description="Run real-media frame-difference retrieval with held-out-action support")
    p.add_argument("dataset", choices=ADAPTERS)
    p.add_argument("--manifest")
    p.add_argument("--root", default=".")
    p.add_argument("--output")
    p.add_argument("--features-output", type=Path, help="Use a new feature artifact when expanding an existing pilot")
    p.add_argument("--features", choices=["video", "xsens", "ntu_skeleton", "arctic_translation"], default="video")
    p.add_argument("--allow-same-recording", action="store_true",
                   help="Explicitly relax cross-recording support to verified disjoint source-time intervals")
    args = p.parse_args()
    root = Path(args.root)
    ds = get_dataset(args.dataset, args.manifest or root / "manifests" / f"{args.dataset}.json", root).prepare()
    features, unavailable = {}, []
    for sample in ds.samples.values():
        files = sample.observation.get("files", {})
        if args.features == "arctic_translation":
            if args.dataset != "arctic":
                p.error("ARCTIC translation parameter layout is defined only for ARCTIC")
            from persona_robot_bench.evaluation.motion import arctic_features
            mano, obj = files.get("motion"), files.get("articulated_object_motion")
            if mano and obj and ds.resolve_file(mano).is_file() and ds.resolve_file(obj).is_file():
                hashes = {record["local_path"]: record["sha256"]
                          for record in sample.metadata["provenance"].get("source_files", [])
                          if "local_path" in record and "sha256" in record}
                features[sample.sample_id] = arctic_features(ds.resolve_file(mano), ds.resolve_file(obj),
                    mano_sha256=hashes.get(mano), object_sha256=hashes.get(obj))
            else:
                unavailable.append({"sample_id": sample.sample_id, "reason": "no_local_arctic_parameters"})
            continue
        if args.features == "ntu_skeleton":
            if args.dataset != "ntu120":
                p.error("NTU skeleton topology is defined only for NTU120")
            from persona_robot_bench.evaluation.motion import ntu_features
            motion = files.get("skeleton", files.get("motion"))
            if motion and ds.resolve_file(motion).is_file():
                features[sample.sample_id] = ntu_features(ds.resolve_file(motion))
            else:
                unavailable.append({"sample_id": sample.sample_id, "reason": "no_local_ntu_skeleton"})
            continue
        if args.features == "xsens":
            if args.dataset != "actionsense":
                p.error("Xsens topology is defined only for ActionSense")
            from persona_robot_bench.evaluation.motion import xsens_features
            motion = files.get("motion")
            if motion and ds.resolve_file(motion).is_file():
                features[sample.sample_id] = xsens_features(ds.resolve_file(motion))
            else:
                unavailable.append({"sample_id": sample.sample_id, "reason": "no_local_xsens_motion"})
            continue
        video = files.get("video", files.get("rgb"))
        if not video or not ds.resolve_file(video).is_file():
            unavailable.append({"sample_id": sample.sample_id, "reason": "no_local_video"})
            continue
        # Published annotation times are source-relative. Local files must already be trimmed.
        features[sample.sample_id] = video_features(ds.resolve_file(video))
    feature_path = args.features_output or root / "data/processed" / args.dataset / f"{args.features}_features.json"
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    feature_path.write_text(json.dumps(features, indent=2) + "\n")
    result = evaluate(list(ds.samples.values()), features, cross_action=True, allow_same_recording=args.allow_same_recording)
    methods = {"video": "grayscale_frame_difference_v1", "xsens": "pelvis_relative_hand_kinematics_v1",
               "ntu_skeleton": "pelvis_relative_hand_per_frame_kinematics_v1",
               "arctic_translation": "object_relative_mano_translation_per_frame_v1"}
    result.update({"dataset": args.dataset, "feature_method": methods[args.features],
                   "unavailable": unavailable, "fixture_data": False,
                   "manifest_sha256": ds.manifest_sha256, "sample_count": len(ds.samples),
                   "user_count": len(ds.list_users())})
    if args.features == "arctic_translation":
        result["limitations"].extend([
            "Uses released MANO translation parameters relative to object translation, not decoded wrist joints",
            "Object translation is converted from millimeters; features are per frame without assumed FPS",
            "No demographic, identity or MANO shape parameter enters the feature vector; no learned style model",
            "Held-out actions are not a chronological or cross-session generalization test",
        ])
    result["counterfactual"] = counterfactual_pairs(result)
    result["auxiliary_metrics"]["counterfactual_retrieval"] = result["counterfactual"]
    output = Path(args.output) if args.output else root / "reports" / f"offline_{args.dataset}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"dataset": args.dataset, "status": result["status"], "episodes": result["episode_count"],
                      "primary_metric": result["primary_metric"],
                      "metrics": result["metrics"], "counterfactual_pairs": result["counterfactual"]["pair_count"]}, indent=2))

if __name__ == "__main__": main()

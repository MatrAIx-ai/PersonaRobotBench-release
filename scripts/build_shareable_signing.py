#!/usr/bin/env python3
"""Export accepted AUTSL/WLASL robot results, excluding source human data.

Read-only inputs are the reviewed pilot reports and local artifacts. A sample
output must not already exist. Shared robot assets come from the published
ActionSense example; no dataset RGB, human parameters or weights are copied.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from pxr import Sdf, UsdUtils

ROOT = Path(__file__).resolve().parents[1]
REPORTS = {"autsl": "autsl_pilot10.json", "wlasl": "wlasl_pilot10_isaac.json"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def source_path(path):
    resolved = path.resolve()
    return "data/" + str(resolved.relative_to((ROOT / "data").resolve()))


def export(dataset, row, source_manifest, collection):
    sid = row["sample_id"]
    target = collection / (dataset + "_" + sid)
    if target.exists():
        raise FileExistsError(f"Refusing to replace {target}")
    retarget = Path(row["retarget_output"])
    isaac = Path(row["isaac_output"])
    report_file = retarget / "result.json"
    report = json.loads(report_file.read_text())
    evidence_file = isaac / "replay_evidence.json"
    evidence = json.loads(evidence_file.read_text())
    source = retarget / report["output_file"]
    video = isaac / "replay.mp4"
    if (report["status"] != "PASS_POSITION_IK_AND_URDF_FK"
            or (retarget / "superseded.json").exists()
            or evidence["status"] != "PASS" or not evidence["full_sequence_replayed"]
            or sha(source) != report["output_sha256"]
            or sha(video) != row["video_sha256"] or sha(video) != evidence["video_sha256"]):
        raise ValueError(f"Accepted artifact binding failed for {dataset}/{sid}")
    review = json.loads((isaac / "visual_review.json").read_text())
    if review.get("status") != "PASS":
        raise ValueError(f"Missing visual review for {sid}")
    arrays, joints, links = {}, {}, {}
    with np.load(source, allow_pickle=False) as motion:
        arrays["timestamps"] = motion["timestamps_seconds"].copy()
        for side in ("left", "right"):
            q = motion[side + "_qpos_xyzw"]
            arrays[side + "_position"] = q[:, :3].astype(np.float32)
            arrays[side + "_quaternion"] = q[:, [6, 3, 4, 5]].astype(np.float32)
            arrays[side + "_joints"] = q[:, 7:].astype(np.float32)
            joints[side] = motion[side + "_finger_joint_names"].tolist()
            links[side] = report["hands"][side]["compared_urdf_links"]
            indices = [motion[side + "_frame_names"].tolist().index(n) for n in links[side]]
            frames = motion[side + "_frames_wxyz"][:, indices]
            arrays[side + "_link_positions"] = frames[:, :, :3]
            arrays[side + "_link_wxyz"] = frames[:, :, 3:]
    count = len(arrays["timestamps"])
    if count != row["frame_count"] or count != evidence["frames_written"]:
        raise ValueError(f"Frame-count mismatch for {sid}")
    target.mkdir(parents=True)
    np.savez_compressed(target / "motion.npz", **arrays)
    shutil.copyfile(video, target / "replay.mp4")
    scene = target / "scene/replay_scene.usda"
    scene.parent.mkdir()
    shutil.copyfile(isaac / "replay_scene.usda", scene)
    layer = Sdf.Layer.FindOrOpen(str(scene))
    for side in ("left", "right"):
        old = evidence["converted_assets"][side]
        new = f"../../actionsense_s00_slice/scene/converted_assets/{side}/{side}_sharpa_wave/{side}_sharpa_wave.usda"
        layer.UpdateExternalReference(old, new)
    layer.documentation = "PersonaRobotBench publication: original static signing robot stage, actor references relocated to shared Apache-2.0 Sharpa assets. No source video, human mesh, object or model weights. Kinematic playback is not sign recognition or task success."
    layer.Save()
    if '/home/' in layer.ExportToString() or '/tmp/' in layer.ExportToString():
        raise ValueError("Local path remained in static stage")
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(scene))
    if missing or any(not Path(x.realPath).is_relative_to(collection) for x in layers):
        raise ValueError(f"Unresolved/nonportable stage dependency: {missing}")
    original = source_manifest[sid]
    annotation = original["provenance"]
    condition = original.get("condition", {})
    label = ({"class_id": annotation["class_id"], "turkish_gloss": annotation["turkish_gloss"],
              "split": original.get("split")} if dataset == "autsl" else
             {"variation_id": condition.get("variation_id"), "split": row.get("released_split")})
    save(target / "sample.json", {
        "schema_version": 1, "dataset": dataset, "sample_id": sid,
        "user_id": str(row["user_id"]), "source_subject_id": str(row["user_id"]),
        "semantic_action": row["action"], "instruction": None,
        "explicit_persona": {}, "latent_style": None, "condition": condition,
        "released_labels": label, "frames": count, "fps": evidence["source_fps"],
        "clock": report["timestamp_clock"], "resampling_applied": False,
        "motion": "motion.npz", "assets_root": "../assets", "object_name": None,
        "urdfs": {side: f"../assets/urdfs/sharpawave/{side}_sharpa_wave.urdf" for side in ("left", "right")},
        "joint_names": joints, "link_names": links,
        "preview": "replay.mp4", "static_scene": "scene/replay_scene.usda",
        "publication_scope": "Independent predicted/retargeted robot research results; no original data or human-model geometry/parameters",
        "terms": "../signing_notices.md", "robot_embodiment": "dual Sharpa Wave floating hands",
        "replay_kind": "kinematic_state_replay", "personalized_task_success": "NOT_EVALUATED",
        "source_retarget_limitations": report["limitations"],
        "limitations": [
            "Position-only IK; predicted human motion is not calibrated ground truth.",
            "Original relative video timestamps are retained; replay uses the approximately uniform source FPS without interpolating robot states.",
            "Two floating robot hands; no human body, object, gravity or collision simulation.",
            "No semantic sign recognition or physical/identity goal success is established.",
            "Robot morphology and predicted motion differ from the source signer.",
            "Static USD has no time-sampled animation; motion.npz drives the replay."]})
    inputs = [source, report_file, evidence_file, isaac / "visual_review.json", video, isaac / "replay_scene.usda"]
    save(target / "provenance.json", {
        "dataset": dataset, "sample_id": sid, "user_id": str(row["user_id"]),
        "source_annotation_url": annotation.get("annotation_url", annotation.get("label_source_url")),
        "source_video_sha256": row["source_video_sha256"],
        "source_video_included": False, "human_mesh_or_parameters_included": False,
        "original_skeletons_or_keypoints_included": False, "model_weights_included": False,
        "input_files": [{"path": source_path(p), "sha256": sha(p)} for p in inputs],
        "motion_export": "Only robot qpos and physical-link FK plus relative presentation times; same float32 root/joint conversion and wxyz order as accepted replay. Source keypoints, MHR rotations/coordinates and IK diagnostics are excluded.",
        "scene_export": "Only static stage references/documentation changed; shared converted Sharpa geometry reused from ActionSense package.",
        "original_video_sha256": sha(video), "original_technical_replay": {k: evidence[k] for k in
            ("status", "source_frames", "frames_written", "source_fps", "full_sequence_replayed", "maximum_state_errors")},
        "generator": "scripts/build_shareable_signing.py", "generator_sha256": sha(Path(__file__)),
        "primary_metric_status": "NOT_EVALUATED"})
    dependencies = set(target.rglob("*")) | set((collection / "assets").rglob("*"))
    dependencies.update(Path(x.realPath) for x in layers)
    dependencies.update(Path(x) for x in assets)
    dependencies.update([collection / "signing_notices.md", collection / "licenses/Apache-2.0.txt",
                         collection / "licenses/WLASL-C-UDA-1.0.pdf"])
    dependencies = {p for p in dependencies if p.is_file() and p.name != "checksums.json"}
    if any(p.is_symlink() or p.stat().st_size > 10 * 1024**2 for p in dependencies):
        raise ValueError("Unreviewed symlink or large dependency")
    save(target / "checksums.json", {"hash": "sha256", "files": [
        {"path": os.path.relpath(p, target), "sha256": sha(p), "bytes": p.stat().st_size}
        for p in sorted(dependencies)]})
    return {"dataset": dataset, "sample_id": sid, "user_id": str(row["user_id"]),
            "action": row["action"], "frames": count, "path": str(target.relative_to(ROOT)),
            "bytes": sum(p.stat().st_size for p in target.rglob("*") if p.is_file()),
            "video_sha256": sha(video), "status": "EXPORTED_ACCEPTED_ROBOT_RESULT"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["autsl", "wlasl", "all"], default="all")
    parser.add_argument("--collection", type=Path, default=ROOT / "examples/real_human")
    parser.add_argument("--summary", type=Path, default=ROOT / "outputs/published_signing_export.json")
    args = parser.parse_args()
    collection = args.collection.resolve()
    if not (collection / "signing_notices.md").is_file():
        parser.error("Provide the publication notices before exporting")
    results = []
    for dataset, name in REPORTS.items():
        if args.dataset not in (dataset, "all"):
            continue
        rows = json.loads((ROOT / "reports" / name).read_text())["samples"]
        manifest = {s["sample_id"]: s for s in json.loads((ROOT / "manifests" / (dataset + ".json")).read_text())["samples"]}
        if len(rows) != 10:
            raise ValueError("Expected the exact ten-sample pilot")
        for row in rows:
            result = export(dataset, row, manifest, collection)
            results.append(result)
            print(result["path"], result["bytes"], flush=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    save(args.summary, {"samples": results, "total_sample_bytes_excluding_shared_assets": sum(x["bytes"] for x in results)})


if __name__ == "__main__":
    main()

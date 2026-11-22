#!/usr/bin/env python3
"""Package the accepted ActionSense replay without source videos or model assets.

Requires local pilot artifacts, NumPy, SciPy, PyArrow and USD Python. Originals
are read-only; refuse to replace a previously built sample or vendor directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from pxr import Sdf

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "actionsense_s00_slice"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def save_clean_usd(layer, destination):
    """Write fresh storage so old crate string tables cannot retain local paths."""
    semantic_text = layer.ExportToString()
    local_markers = ("/home/", "/tmp/")
    if any(marker in semantic_text for marker in local_markers):
        raise ValueError(f"Unexpected local path remains in USD: {destination}")
    # Transfer the active specs into a new layer instead of retaining the
    # source crate's obsolete string table through an in-place Save().
    clean = Sdf.Layer.CreateAnonymous("sanitized.usda")
    clean.TransferContent(layer)
    file_format = "usdc" if destination.read_bytes().startswith(b"PXR-USDC") else "usda"
    with tempfile.TemporaryDirectory(prefix=".usd-clean-", dir=destination.parent) as temporary:
        rewritten = Path(temporary) / destination.name
        if not clean.Export(str(rewritten), args={"format": file_format}):
            raise ValueError(f"Could not export sanitized USD: {destination}")
        verified = Sdf.Layer.FindOrOpen(str(rewritten))
        if verified is None or verified.ExportToString() != semantic_text:
            raise ValueError(f"USD semantics changed during storage cleanup: {destination}")
        if any(marker.encode() in rewritten.read_bytes() for marker in local_markers):
            raise ValueError(f"Local path bytes remain in sanitized USD: {destination}")
        rewritten.chmod(destination.stat().st_mode & 0o777)
        os.replace(rewritten, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--v2d", type=Path, default=ROOT.parent / "video_to_data")
    parser.add_argument("--output", type=Path, default=ROOT / "examples/real_human")
    args = parser.parse_args()
    root, v2d, out = args.root.resolve(), args.v2d.resolve(), args.output.resolve()
    sample, vendor = out / SAMPLE, out / "assets"
    if sample.exists() or vendor.exists():
        parser.error("Use a fresh output path; existing artifacts are never overwritten")
    src = root / "data/v2d/rgb_first/S00_split2_label008/assembled_run01"
    replay = root / "data/isaac/rgb_actionsense_native6_full"
    assets = v2d / "robotic_grounding/source/robotic_grounding/robotic_grounding/assets"
    assembly = json.loads((src / "result.json").read_text())
    evidence = json.loads((replay / "replay_evidence.json").read_text())
    video = replay / "replay.mp4"
    if evidence["status"] != "PASS" or not evidence["full_sequence_replayed"]:
        raise ValueError("Require an existing complete technical replay")
    if digest(video) != evidence["video_sha256"]:
        raise ValueError("Original replay video hash changed")
    parquets = list((src / "processed").rglob("*.parquet"))
    if len(parquets) != 1 or digest(parquets[0]) != assembly["parquet_files"][0]["sha256"]:
        raise ValueError("Require the exact accepted source motion partition")
    data = pq.read_table(parquets[0]).to_pylist()
    if len(data) != 1:
        raise ValueError("Expected one motion row")
    row = data[0]
    sample.mkdir(parents=True)
    source_records = []

    def record(source, destination, change="byte-identical copy"):
        source = source.resolve()
        source_root = v2d if source.is_relative_to(v2d) else root
        logical = str(source.relative_to(source_root)) if source.is_relative_to(source_root) else None
        # The local data directory is a symlink; name its reproducible logical path.
        if logical is None:
            staging = (root / "data").resolve()
            logical = "data/" + str(source.relative_to(staging))
        source_records.append({"source_repository": "video_to_data" if source_root == v2d else "PersonaRobotBench",
                               "source_file": logical, "source_sha256": digest(source),
                               "published_file": str(destination.relative_to(out)),
                               "published_sha256": digest(destination), "change": change})

    def copy(source, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        record(source, destination)

    # Keep vendor meshes once. Resolve upstream's symlink before copying, then
    # correct only the relative mesh prefix in our two published URDF copies.
    for side in ("left", "right"):
        urdf = assets / f"urdfs/sharpawave/{side}_sharpa_wave.urdf"
        dest = vendor / urdf.relative_to(assets)
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = urdf.read_text().replace('filename="../meshes/', 'filename="../../meshes/')
        text = re.sub(r'(<robot\b)', '<!-- PersonaRobotBench packaging modification: only mesh references changed from ../meshes/ to ../../meshes/. -->\n' + r'\1', text, count=1)
        dest.write_text(text)
        record(urdf, dest, "mesh paths ../meshes/ changed to ../../meshes/ and modification comment added; joint/geometry definitions unchanged")
        for node in ET.parse(urdf).getroot().findall(".//mesh"):
            mesh = (urdf.parent / node.attrib["filename"]).resolve()
            target = vendor / mesh.relative_to(assets)
            if not target.exists():
                copy(mesh, target)
    for name in ("urdfs/sharpawave/LICENSE", "urdfs/sharpawave/NOTICE", "urdfs/sharpawave/README.md",
                 "meshes/sharpa_wave/LICENSE", "meshes/sharpa_wave/NOTICE"):
        copy(assets / name, vendor / name)
    for name in ("knife_metric.obj", "knife_metric_rigid.urdf"):
        copy(src / "object_assets" / name, sample / "object" / name)
    copy(video, sample / "replay.mp4")
    # Publish the existing static USD export with all referenced converted assets.
    # It is not an animation: motion.npz plus the replay script supplies time.
    scene = sample / "scene"
    for source in sorted((replay / "converted_assets").rglob("*")):
        if not source.is_file():
            continue
        destination = scene / source.relative_to(replay)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        layer = Sdf.Layer.FindOrOpen(str(destination))
        if layer is None:
            raise ValueError(f"Could not open converted USD: {destination}")
        layer.documentation = "PersonaRobotBench packaging modification: replaced generated local-path documentation with this notice. Geometry, joints and relative asset references retained. See bundle provenance and THIRD_PARTY_NOTICES.md."
        save_clean_usd(layer, destination)
        record(source, destination, "replaced generated documentation metadata and exported fresh USD storage to remove obsolete local-path strings; active geometry/joints unchanged")
    source = replay / "replay_scene.usda"
    text = source.read_text().replace(str(replay.resolve()) + "/", "./")
    destination = scene / source.name
    destination.write_text(text)
    layer = Sdf.Layer.FindOrOpen(str(destination))
    layer.documentation = "PersonaRobotBench packaging modification: absolute actor references relocated to ./converted_assets/. Static kinematic stage export, not a time-sampled animation. See THIRD_PARTY_NOTICES.md and provenance.json."
    save_clean_usd(layer, destination)
    record(source, destination, "absolute asset references replaced by ./converted_assets/ relative references; modification notice added")

    arrays = {}
    names = {}
    for side in ("left", "right"):
        arrays[side + "_position"] = np.asarray(row[f"robot_{side}_wrist_position"], dtype=np.float32)
        arrays[side + "_quaternion"] = np.asarray(row[f"robot_{side}_wrist_wxyz"], dtype=np.float32)
        arrays[side + "_joints"] = np.asarray(row[f"robot_{side}_finger_joints"], dtype=np.float32)
        names[side] = row[f"{side}_robot_finger_joint_names"]
    arrays["object_position"] = np.asarray(row["object_root_position"], dtype=np.float32)
    arrays["object_quaternion"] = Rotation.from_rotvec(row["object_root_axis_angle"]).as_quat(scalar_first=True).astype(np.float32)
    count = len(arrays["left_position"])
    fps = float(row["fps"])
    arrays["timestamps"] = np.arange(count, dtype=np.float64) / fps
    if count != 176 or fps != 22.0:
        raise ValueError("Unexpected accepted sequence timing")
    np.savez_compressed(sample / "motion.npz", **arrays)
    conditioning = json.loads((root / "docs/examples/actionsense_S00_conditioning.json").read_text())
    write_json(sample / "sample.json", {
        "schema_version": 1, "dataset": "actionsense", "sample_id": "S00_split2_label008",
        "user_id": "S00", "source_subject_id": "S00", "semantic_action": "Slice a cucumber",
        "instruction": None, "explicit_persona": conditioning["persona"]["explicit_persona"],
        "latent_style": None, "history_sample_ids": ["S00_split2_label002"],
        "conditioning_example": "../../../docs/examples/actionsense_S00_conditioning.json",
        "frames": count, "fps": fps, "clock": "nominal 22 Hz replay clock, seconds from selected clip start",
        "motion": "motion.npz", "assets_root": "../assets", "object_name": "knife",
        "urdfs": {"left": "../assets/urdfs/sharpawave/left_sharpa_wave.urdf",
                  "right": "../assets/urdfs/sharpawave/right_sharpa_wave.urdf",
                  "object": "object/knife_metric_rigid.urdf"},
        "joint_names": names, "preview": "replay.mp4", "static_scene": "scene/replay_scene.usda",
        "robot_embodiment": "dual Sharpa Wave floating hands",
        "license": "CC-BY-NC-SA-4.0 for ActionSense-derived demo artifacts; Apache-2.0 for Sharpa vendor assets",
        "replay_kind": "kinematic_state_replay", "personalized_task_success": "NOT_EVALUATED",
        "limitations": assembly["limitations"] + [
            "Collisions and gravity are disabled; no physical cutting or grasp success is claimed.",
            "Hand/knife alignment remains PARTIAL: median right fingertip-to-knife-surface gap about 13 cm.",
            "USD is a static stage export, not a time-sampled motion animation.",
            "Profile values are released subject-mapped metadata, not persona-specific goal labels."]})
    write_json(sample / "provenance.json", {
        "source_dataset": "ActionSense", "source_sample": "S00_split2_label008", "source_subject": "S00",
        "source_url": "https://data.csail.mit.edu/ActionNet/external_data/2022-06-07_experiment_S00/PG1_2022-06-07-18-10-57.avi",
        "source_camera": "C01", "source_frame_interval_half_open": [12820, 12996],
        "selected_video_sha256": assembly["source_video_sha256"],
        "v2d_commit": "8c778f905cb35f76f8e6cd6e2ea486da4fb9e0ef",
        "source_parquet_sha256": digest(parquets[0]), "source_assembly_sha256": digest(src / "result.json"),
        "source_replay_evidence_sha256": digest(replay / "replay_evidence.json"),
        "source_video_included": False, "model_weights_or_human_meshes_included": False,
        "motion_transformation": "Replay-required columns exported to NPZ with identical float32 conversions and axis-angle-to-wxyz conversion as replay_v2d_isaac6.py; nominal timestamps added.",
        "copied_or_relocated_files": source_records,
        "generator": "scripts/build_shareable_actionsense.py", "generator_sha256": digest(Path(__file__)),
        "original_technical_replay": {k: evidence[k] for k in ("status", "source_frames", "source_fps", "frames_written", "full_sequence_replayed", "maximum_state_errors", "video_sha256")},
        "primary_metric_status": "NOT_EVALUATED"})
    files = [p for p in out.rglob("*") if p.is_file() and p.name != "checksums.json"]
    write_json(sample / "checksums.json", {"hash": "sha256", "files": [
        {"path": os.path.relpath(p, sample), "sha256": digest(p), "bytes": p.stat().st_size}
        for p in sorted(files)]})
    print(json.dumps({"sample": str(sample), "files": len(files) + 1,
                      "bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file())}, indent=2))


if __name__ == "__main__":
    main()

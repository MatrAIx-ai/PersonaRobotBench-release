#!/usr/bin/env python3
"""Verify selected Gait3D sequences and update the bounded common manifest.

Acquisition is a separate explicitly invoked step. No raw data is overwritten,
no FPS or participant traits are guessed, and no full dataset is downloaded.
"""
import _bootstrap
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from persona_robot_bench.datasets.gait3d import Gait3DDataset

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=ROOT / "outputs/gait3d_access/selection.json")
    parser.add_argument("--selected-root", type=Path, default=ROOT / "data/raw/gait3d/selected")
    parser.add_argument("--parsing-root", type=Path, default=ROOT / "data/raw/gait3d/parsing_selected")
    parser.add_argument("--parsing-report", type=Path, default=ROOT / "reports/gait3d_parsing_validation.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/gait3d.json")
    parser.add_argument("--sample-limit", type=int, choices=(10, 100), default=10)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    selected = selection["samples"]
    if len(selected) != args.sample_limit or len({row["sample_id"] for row in selected}) != args.sample_limit:
        raise ValueError(f"Require exactly {args.sample_limit} unique selected sequences")
    if sorted(Counter(row["user_id"] for row in selected).values()) != [2] * (args.sample_limit // 2):
        raise ValueError("Require two recordings per anonymous user")
    partition_path = ROOT / "data/raw/gait3d/partition.json"
    partition = json.loads(partition_path.read_text())
    raw_root = (ROOT / "data").resolve()
    def logical(path):
        return "data/" + path.resolve().relative_to(raw_root).as_posix()
    records, parsing_records = [], []
    for choice in selected:
        sid, uid = choice["sample_id"], choice["user_id"]
        path = args.selected_root / sid / "sequence_index.json"
        index = json.loads(path.read_text())
        if index.get("status") != "DOWNLOADED_VERIFIED" or index.get("expected_frames") != len(index["frames"]):
            raise ValueError(f"Incomplete source acquisition: {sid}")
        source = Gait3DDataset.read_smpl_sequence(path)
        if source["sample_id"] != sid or source["user_id"] != uid or uid not in partition["TEST_SET"]:
            raise ValueError("Source identity differs from selection/official test identities")
        count = len(source["frame_indices"])
        if count != choice["frames"] or count < 4:
            raise ValueError("Selected frame count differs from verified data")
        _, camera_video, sequence = sid.split("-")
        role = "probe" if sid in partition["PROBE_SET"] else "gallery"
        source_partition = "PROBE_SET" if role == "probe" else "GALLERY_SET"
        if choice.get("source_partition") != source_partition:
            raise ValueError("Selection partition conflicts with official probe list")
        local = logical(path)
        records.append({
            "sample_id": sid, "user_id": uid, "source_subject_id": uid,
            "action": "walking", "instruction": "Walk.",
            "instruction_source": "benchmark_template", "source_file": local,
            "source_video_id": "gait3d:" + camera_video,
            "start_time": None, "end_time": None, "fps": None, "num_frames": count,
            "source_frame_indices": source["frame_indices"].tolist(),
            "available_modalities": ["smpl", "skeleton_3d", "predicted_human_mesh"],
            "dataset_modalities": ["silhouette", "2d_pose", "smpl"],
            "files": {"motion": local, "smpl_sequence_index": local},
            "available_user_metadata": [], "explicit_persona": {}, "latent_style": None,
            "condition": {"camera_video_id": camera_video, "sequence_id": sequence, "protocol_role": role},
            "split": source_partition, "media_status": "downloaded_verified",
            "license": "Gait3D approved noncommercial research; no dataset redistribution",
            "target": {"behavior": {}, "motion": {"file": local, "kind": "released_romp_predicted_human_motion", "retargeted": False}},
            "metadata": {
                "source_context": {"recording_groups": ["gait3d:" + camera_video],
                                   "trajectory_hashes": source["source_frame_sha256"], "clock": None},
                "identity_related_observations": {
                    "kind": "released_per_frame_model_predictions", "model": "ROMP/SMPL",
                    "fields": ["poses", "betas", "j3d_smpl24", "verts"],
                    "input_channel": "permitted user-history motion observations",
                    "explicit_persona_supervision": False, "independent_static_subject_template": False,
                    "note": "All original arrays remain in NPZ; per-frame predicted body shape is not a measured or demographic user trait."},
                "source_capture_timing_available": False,
            },
            "provenance": {
                "source_url": "https://gait3d.github.io/",
                "annotation_url": "https://raw.githubusercontent.com/Gait3D/Gait3D-Benchmark/cbbafe7c28b11da85aaabb2b5a4303503c82f70c/datasets/Gait3D/Gait3D.json",
                "annotation_sha256": sha(partition_path), "source_partition": source_partition,
                "source_record": sid, "source_video_id": "gait3d:" + camera_video,
                "source_archive": "3D_SMPLs_part.zip + .z01-.z12",
                "source_member_pattern": f"3D_SMPLs/{uid}/{camera_video}/{sequence}/human_crop_f*.npz",
                "sequence_index_sha256": sha(path),
                "source_files": [{"local_path": local, "sha256": sha(path)}],
                "selection_rule": selection["selection_rule"],
                "action_origin": "dataset_walking_scope", "instruction_origin": "benchmark_template",
                "source_kind": "released_ROMP_predictions_not_mocap_ground_truth",
                "acquisition": "Verified HTTP range reads, ZIP member CRC32 and SHA256; per-frame evidence retained in the local sequence index",
                "capture_fps": None,
            },
        })
        parsing_index = args.parsing_root / sid / "parsing_index.json"
        if parsing_index.exists():
            parsed = Gait3DDataset.read_parsing_sequence(parsing_index)
            if parsed["sample_id"] != sid or parsed["user_id"] != uid:
                raise ValueError("Parsing identity differs from selected SMPL sequence")
            source_parsing = json.loads(parsing_index.read_text())
            parsing_file = parsing_index.parent / source_parsing["file"]
            detail = {
                "source_dataset": "Gait3D-Parsing", "sample_id": sid, "user_id": uid,
                "status": "PASS", "shape": list(parsed["masks"].shape), "dtype": str(parsed["masks"].dtype),
                "file": logical(parsing_file), "sha256": parsed["source_sha256"],
                "source_member": source_parsing["source_member"],
                "parsing_index": logical(parsing_index), "parsing_index_sha256": sha(parsing_index),
                "source_capture_fps": None, "original_frame_indices": None,
                "frame_alignment_to_3d": "UNKNOWN_NOT_ASSUMED", "ordinal_alignment_to_3d_permitted": False,
                "association": "same released anonymous subject and sequence ID; sequence-level only",
                "validation": "SHA256 and restricted NumPy-only decoding; original download index retained unchanged",
            }
            record = records[-1]
            record["available_modalities"].append("human_parsing_2d")
            record["files"].update(human_parsing=logical(parsing_file), parsing_index=logical(parsing_index))
            record["metadata"]["human_parsing"] = detail
            record["provenance"]["source_files"].append({"local_path": logical(parsing_file), "sha256": parsed["source_sha256"]})
            parsing_records.append(detail)
    role_groups = {role: {r["source_video_id"] for r in records if r["condition"]["protocol_role"] == role}
                   for role in ("probe", "gallery")}
    if role_groups["probe"] & role_groups["gallery"]:
        raise ValueError("Support and candidate recording pools overlap")
    manifest = {"dataset": "Gait3D", "status": "downloaded_verified", "samples": records,
                "sample_limit": args.sample_limit,
                "pilot_phase": "expanded_100" if args.sample_limit > 10 else "initial_10",
                "access_notes": [
                    "Official Gait3D and Gait3D-Parsing approvals supplied by the user on 2026-10-01; bounded SMPL and optional parsing transfers verified.",
                    f"Exactly {args.sample_limit} sequences from {args.sample_limit // 2} released identities; paired probe/gallery recordings are disjoint across the complete pools.",
                    "The original acquired ten-sample manifest is frozen in manifests/pilot10/gait3d.json for the expansion.",
                    "Existing released ROMP SMPL joints are used directly; no video reconstruction or SMPL model download required.",
                    "Original pose, shape, camera, rough translation, detection confidence, joints, vertices and frame IDs are preserved locally.",
                    "Optional Gait3D-Parsing masks associate by sequence ID only; no original frame IDs or SMPL alignment are assumed.",
                    "No participant-level demographics/preferences or calibrated capture time/world trajectory are inferred.",
                    "Walking only: cross-action evaluation is not applicable. Primary personalized success remains NOT_EVALUATED.",
                    "Original data and derived sequence artifacts are not added to Git or the public preview."]}
    # Validate through the common schema before replacing the prior catalog.
    from persona_robot_bench.persona.schema import PersonaSample
    for record in records:
        PersonaSample.from_index("gait3d", record)
    if args.sample_limit > 10:
        frozen = json.loads((ROOT / "manifests/pilot10/gait3d.json").read_text())
        by_id = {row["sample_id"]: row for row in records}
        for old in frozen["samples"]:
            current = by_id.get(old["sample_id"])
            if current is None or current["provenance"]["sequence_index_sha256"] != old["provenance"]["sequence_index_sha256"]:
                raise ValueError("Expansion must retain each original source sequence unchanged")
        # Preserve the original ten manifest rows byte-for-value, including their historical selection evidence.
        frozen_by_id = {row["sample_id"]: row for row in frozen["samples"]}
        manifest["samples"] = [frozen_by_id.get(row["sample_id"], row) for row in records]
    backup = ROOT / "data/raw/gait3d/authorization/previous_metadata_only_manifest.json"
    if args.manifest.exists() and not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(args.manifest.read_bytes())
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    if parsing_records:
        args.parsing_report.parent.mkdir(parents=True, exist_ok=True)
        args.parsing_report.write_text(json.dumps({
            "dataset": "Gait3D-Parsing", "status": "PASS", "samples": parsing_records,
            "sample_count": len(parsing_records), "manifest_sha256": sha(args.manifest),
            "usage": "Optional sequence-level 2D observation; not used by the SMPL retarget or retrieval baseline",
            "raw_data_in_git": False, "public_preview_updated": False,
        }, indent=2) + "\n")
    print(json.dumps({"samples": len(records), "users": len({row["user_id"] for row in records}),
                      "frames": sum(row["num_frames"] for row in records), "manifest": str(args.manifest)}, indent=2))


if __name__ == "__main__":
    main()

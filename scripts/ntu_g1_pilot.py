#!/usr/bin/env python3
"""Run the remaining selected NTU clips after two inspected G1 replay pilots.

The exact ten manifest rows are the cap. Assets are shared by verified paths.
Visual inspection is deliberately a separate step from numerical render checks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from ntu_first_retarget import sha256


def verified_replay(path, require_visual=False):
    report = json.loads((path / "replay_evidence.json").read_text())
    if path.name != report["sample_id"]:
        raise ValueError("Replay directory and reported source identity differ")
    video = path / "replay.mp4"
    if (report.get("status") != "PASS" or not report.get("full_sequence_replayed")
            or not (path / "replay.success").is_file() or sha256(video) != report["video_sha256"]):
        raise ValueError(f"Unverified full replay: {path}")
    rows = json.loads(Path("manifests/ntu120.json").read_text())["samples"]
    row = next(item for item in rows if item["sample_id"] == report["sample_id"])
    fit_folder = Path("data/v2d/ntu120/g1_pilot10") / row["sample_id"]
    fits = [p for p in sorted(fit_folder.glob("retarget_run*/retarget_result.json"))
            if not (p.parent / "superseded.json").exists()]
    if not fits:
        raise ValueError("Replay has no accepted retarget result")
    fit_path = fits[-1]
    fit = json.loads(fit_path.read_text())
    if fit.get("status") != "PASS_KINEMATIC_RETARGET" or fit.get("converged_frames") != row["num_frames"]:
        raise ValueError("Accepted retarget does not have converged fits for every manifest frame")
    source_sha = sha256(row["files"]["skeleton"])
    if not (source_sha == row["provenance"]["skeleton_sha256"] == fit["source_skeleton_sha256"]
            == report["source_skeleton_sha256"]):
        raise ValueError("Replay/fit/manifest/current raw skeleton hashes differ")
    if (report["retarget_result_sha256"] != sha256(fit_path)
            or report["motion_sha256"] != fit["motion_sha256"]
            or fit["motion_sha256"] != sha256(fit["motion_file"])):
        raise ValueError("Replay is not bound to the current accepted fit and actual motion")
    if not (report["mjcf_sha256"] == fit["assets"]["prepared_mjcf_sha256"]
            == sha256(fit["assets"]["prepared_mjcf"])):
        raise ValueError("Replay/fit/actual prepared robot model hashes differ")
    for asset in fit["assets"]["meshes"]:
        if sha256(asset["file"]) != asset["sha256"]:
            raise ValueError("Actual robot mesh differs from fit provenance")
    for key in ("sample_id", "user_id", "action"):
        if not report[key] == fit[key] == row[key]:
            raise ValueError(f"Replay/fit/manifest {key} mismatch")
    if not (report["source_frames"] == report["requested_frames"] == report["frames_written"]
            == fit["source_frames"] == row["num_frames"]):
        raise ValueError("Replay/fit/manifest frame count mismatch")
    if fit["condition"] != row["condition"]:
        raise ValueError("Temporary capture conditions differ from selected source")
    frozen_source = Path(fit["provenance"]["source_record_path"])
    if sha256(frozen_source) != fit["provenance"]["source_record_sha256"]:
        raise ValueError("Immutable source row hash mismatch")
    frozen = json.loads(frozen_source.read_text())
    if any(frozen[key] != row[key] for key in ("sample_id", "user_id", "action", "condition", "num_frames")):
        raise ValueError("Frozen source identity/action/conditions no longer match the manifest")
    import numpy as np
    from persona_robot_bench.datasets.ntu120 import NTU120Dataset
    positions, tracking = NTU120Dataset.read_skeleton(row["files"]["skeleton"])
    motion = np.load(fit["motion_file"], allow_pickle=False)
    if (not np.array_equal(motion["source_positions_m"], positions)
            or not np.array_equal(motion["source_tracking_states"], tracking)
            or not np.array_equal(motion["source_frame_indices"], np.arange(row["num_frames"]))):
        raise ValueError("Motion artifact did not preserve original XYZ, tracking states and frame IDs exactly")
    if require_visual:
        review = json.loads((path / "visual_review.json").read_text())
        if review.get("status") != "PASS" or review.get("video_sha256") != report["video_sha256"]:
            raise ValueError(f"Missing hash-bound visual review: {path}")
    return report


def media_check(path):
    video = path / "replay.mp4"
    report = verified_replay(path)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-xerror", "-i", str(video),
                    "-f", "null", "-"], check=True)
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                         "-show_entries", "stream=nb_read_frames,width,height,duration", "-of", "json", str(video)], text=True))
    stream = probe["streams"][0]
    if int(stream["nb_read_frames"]) != report["source_frames"]:
        raise ValueError("Decoded frame count differs from original skeleton")
    frames = sorted(set(round(i * (report["source_frames"] - 1) / 8) for i in range(9)))
    expression = "+".join(f"eq(n\\,{frame})" for frame in frames)
    sheet = path / "contact_sheet.png"
    if not sheet.exists():
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video), "-vf",
                        f"select={expression},scale=320:240,tile=3x3", "-frames:v", "1", str(sheet)], check=True)
    check = {"status": "PASS", "scope": "full video decoding and frame count only; separate visual review required",
             "video_sha256": sha256(video), "decoded_frames": int(stream["nb_read_frames"]),
             "width": stream["width"], "height": stream["height"], "nominal_duration_seconds": float(stream["duration"]),
             "contact_sheet": str(sheet), "contact_sheet_sha256": sha256(sheet), "contact_sheet_source_frames": frames}
    (path / "media_validation.json").write_text(json.dumps(check, indent=2) + "\n")
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-remaining", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="CPU fits only, after the same two-sample gate")
    parser.add_argument("--retarget-python", default=".venv-direct3d/bin/python")
    parser.add_argument("--isaac-python", default=".venv-isaac6-v2d/bin/python")
    args = parser.parse_args()
    manifest = Path("manifests/ntu120.json")
    rows = json.loads(manifest.read_text())["samples"]
    if len(rows) != 10:
        raise ValueError("This pilot requires exactly the ten existing selected manifest rows")
    batch = Path("data/v2d/ntu120/g1_pilot10")
    replay_root = Path("data/isaac/ntu120_g1_pilot10")
    seed = batch / rows[0]["sample_id"] / "retarget_run01/retarget_result.json"
    batch.mkdir(parents=True, exist_ok=True)
    if args.run_remaining or args.prepare_only:
        for row in rows[:2]:
            verified_replay(replay_root / row["sample_id"], require_visual=True)
        for row in rows[2:]:
            sid = row["sample_id"]
            retarget = batch / sid / "retarget_run01"
            replay = replay_root / sid
            failure = batch / sid / "pipeline_failure.json"
            try:
                if not (retarget / "retarget_result.json").exists():
                    retarget.parent.mkdir(parents=True, exist_ok=True)
                    with Path(f"reports/logs/ntu_g1_{sid}_retarget.log").open("w") as log:
                        subprocess.run([args.retarget_python, "scripts/ntu_first_retarget.py", "--sample-id", sid,
                                        "--reuse-assets-from", str(seed), "--output", str(retarget)],
                                       stdout=log, stderr=subprocess.STDOUT, check=True)
                fit = json.loads((retarget / "retarget_result.json").read_text())
                if fit["status"] != "PASS_KINEMATIC_RETARGET":
                    raise ValueError(f"Retarget gate: {fit['status']}")
                if args.prepare_only:
                    print(f"{sid}: CPU retarget PASS; Isaac not launched", flush=True)
                    continue
                if not (replay / "replay_evidence.json").exists():
                    environment = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
                    with Path(f"reports/logs/ntu_g1_{sid}_replay.log").open("w") as log:
                        subprocess.run([args.isaac_python, "scripts/replay_ntu_g1_isaac6.py", "--retarget-result",
                                        str(retarget / "retarget_result.json"), "--output", str(replay)],
                                       stdout=log, stderr=subprocess.STDOUT, env=environment, check=True)
                media_check(replay)
                print(f"{sid}: PASS numeric replay; visual review pending", flush=True)
            except Exception as exc:
                failure.parent.mkdir(parents=True, exist_ok=True)
                failure.write_text(json.dumps({"status": "FAIL", "sample_id": sid,
                                              "error_type": type(exc).__name__, "error": str(exc)}, indent=2) + "\n")
                print(f"{sid}: FAIL ({type(exc).__name__}); retained outputs", flush=True)
    import numpy as np
    summary = {"dataset": "ntu120", "scope": "ten selected released skeletons to G1 kinematic replay",
               "manifest_sha256": sha256(manifest), "primary_task_success_evaluated": False,
               "source_capture_timestamps_available": False, "samples": []}
    for row in rows:
        sid = row["sample_id"]
        folder = batch / sid
        accepted = [p for p in sorted(folder.glob("retarget_run*/retarget_result.json"))
                    if not (p.parent / "superseded.json").exists()]
        item = {"sample_id": sid, "user_id": row["user_id"], "action": row["action"],
                "source_skeleton_sha256": row["provenance"]["skeleton_sha256"],
                "source_subject_id": row["source_subject_id"], "condition": row["condition"],
                "status": "NOT_ATTEMPTED", "retarget_quality": "PARTIAL_POSITION_ONLY_SKELETON",
                "isaac_output": str(replay_root / sid)}
        if accepted:
            fit_path = accepted[-1]
            fit = json.loads(fit_path.read_text())
            item.update(retarget_output=str(fit_path.parent), retarget_result_sha256=sha256(fit_path),
                        retarget_status=fit["status"], source_frames=fit.get("source_frames"),
                        motion_sha256=fit.get("motion_sha256"), policy=fit.get("run_policy"),
                        joint_limit_violation_rad=fit.get("joint_limit_violation_rad"),
                        lateral_torso_inferred_frames=fit.get("lateral_torso_inferred_frames"))
            if fit.get("motion_file"):
                motion = np.load(fit["motion_file"], allow_pickle=False)
                delta = np.abs(np.diff(motion["joint_positions_rad"], axis=0))
                frame, joint = np.unravel_index(delta.argmax(), delta.shape)
                v = motion["target_directions"]
                source_angles = np.rad2deg(np.arccos(np.clip(np.sum(v[frame] * v[frame + 1], axis=-1), -1, 1)))
                item["largest_joint_jump_audit"] = {"from_source_frame": int(frame), "to_source_frame": int(frame + 1),
                    "joint": str(motion["joint_names"][joint]), "displacement_rad": float(delta[frame, joint]),
                    "source_segment_names": list(fit["segment_errors"]),
                    "source_segment_direction_change_degrees": source_angles.tolist(),
                    "interpretation": "Diagnostic only; source glitches and position-only axial-twist ambiguities prevent a physical style claim"}
        path = replay_root / sid
        try:
            replay = verified_replay(path)
            item.update(status="PASS_REPLAY_VISUAL_PENDING", replay_status="PASS",
                        replay_binding_audit="PASS: accepted fit, actual motion, raw source, model, identity, frame count and frozen source row",
                        replay_evidence_sha256=sha256(path / "replay_evidence.json"),
                        video_sha256=replay["video_sha256"], maximum_state_errors=replay["maximum_state_errors"],
                        frames_written=replay["frames_written"])
            review_path = path / "visual_review.json"
            if review_path.exists():
                verified_replay(path, require_visual=True)
                item["status"] = "PASS"
                item["visual_review_sha256"] = sha256(review_path)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            item["replay_error"] = str(exc)
            if (path / "replay_evidence.json").exists():
                item["status"] = "FAIL"
        if (folder / "pipeline_failure.json").exists():
            item["pipeline_failure"] = json.loads((folder / "pipeline_failure.json").read_text())
            if not item["status"].startswith("PASS"):
                item["status"] = "FAIL"
        summary["samples"].append(item)
    summary["status"] = "PASS_KINEMATIC_REPLAY_PILOT" if all(x["status"] == "PASS" for x in summary["samples"]) else "PARTIAL"
    summary["completed_replays"] = sum(x.get("replay_status") == "PASS" for x in summary["samples"])
    summary["visually_reviewed_replays"] = sum(x["status"] == "PASS" for x in summary["samples"])
    summary["source_frame_total"] = sum(row["num_frames"] for row in rows)
    summary["replayed_frame_total"] = sum(item.get("frames_written", 0) for item in summary["samples"])
    summary["persistent_users"] = sorted(set(row["user_id"] for row in rows))
    summary["actions"] = sorted(set(row["action"] for row in rows))
    (batch / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ["status", "completed_replays", "visually_reviewed_replays"]}))


if __name__ == "__main__":
    main()

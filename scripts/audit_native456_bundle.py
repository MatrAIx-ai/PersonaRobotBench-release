"""Bind task 456's matched controls, native-drive audit, geometry, speed, and replay evidence.

This aggregate never upgrades authored auxiliary control to source-motion or persona
success and never treats projected joint reactions as isolated motor torque.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def inspect_run(root, expected_control, expected_task_success):
    root = Path(root).resolve(strict=True)
    episode = load(root / "episode.json")
    actuator = load(root / "bounded_native_actuation.json")
    speed = load(root / "contact_speed_audit.json")
    geometry = load(root / "self_geometry.json")
    contract = load(root / "frozen_contract.json")
    score = episode["diagnostic_score"]
    frames = episode["matched_clock_frames"]

    assert episode["id"] == 456 and episode["control"] == expected_control
    assert episode["status"] == "MEASURED_AUXILIARY_CONTROL"
    assert score["task_success"] is expected_task_success
    assert score["task_status"] == ("PASS" if expected_task_success else "FAIL")
    assert score["persona_status"] == "UNVERIFIED"
    assert score["complete_workflow_acceptance"] is False
    assert episode["original_motion_loaded"] is False
    assert episode["original_motion_modified"] is False
    assert sha(root / "measured_state.npz") == episode["trace_sha256"]
    assert sha(root / "asset_scene.usdc") == episode["asset_scene_sha256"]
    assert frames == 15360 and episode["terminal_padding_physics_frames"] > 0
    assert [episode["solver_position_iterations"], episode["solver_velocity_iterations"]] == [64, 4]
    assert episode["physics_hz"] == 480

    assert actuator["status"] == "BOUNDED_NATIVE_ACTUATION_VERIFIED"
    assert actuator["articulation_iterations"] == [64, 4]
    assert actuator["physics_steps"] == frames
    assert actuator["maximum_explicit_effort_input_Nm"] == 0
    assert actuator["runtime_caps_gains_and_types_unchanged"] is True
    assert actuator["mutation_attempts"] == []
    assert actuator["source_motion_modified"] is False

    assert speed["trace_sha256"] == episode["trace_sha256"]
    assert speed["maximum_joint_speed_ratio"] <= 1
    assert speed["maximum_joint_speed_over_authored_cap_rad_s"] <= 0
    assert speed["maximum_loaded_robot_environment_penetration_m"] <= contract["loaded_penetration_m"]
    assert speed["time_range_s"][1] >= frames / episode["physics_hz"]

    assert geometry["scope"] == "ALL_RECORDED_FRAMES"
    assert geometry["frame_count"] == geometry["trace_frame_count"] == frames
    assert geometry["trace_sha256"] == episode["trace_sha256"]
    assert geometry["scene_sha256"] == episode["asset_scene_sha256"]
    assert geometry["unsupported_colliders"] == []
    assert geometry["unmodeled_collision_groups"] == []
    assert geometry["pairs_above_tolerance"] == []
    assert geometry["reference_penetration_tolerance_m"] == contract["loaded_penetration_m"]

    padding = episode["terminal_padding_physics_frames"]
    with np.load(root / "measured_state.npz", allow_pickle=False) as telemetry:
        terminal_joint_speed_ratio = float(
            np.max(
                np.abs(telemetry["joint_velocity_rad_s"][-padding:])
                / np.asarray(episode["provenance"]["joint_max_velocities_rad_s"])
            )
        )
        terminal_object_linear_speed = float(
            np.linalg.norm(telemetry["object_velocity"][-padding:, :, :3], axis=-1).max()
        )
        terminal_object_angular_speed = float(
            np.linalg.norm(telemetry["object_velocity"][-padding:, :, 3:], axis=-1).max()
        )
        terminal_environment_penetration = float(
            telemetry["loaded_robot_environment_penetration_m"][-padding:].max()
        )
        terminal_object_environment_penetration = float(
            telemetry["loaded_object_environment_penetration_m"][-padding:].max()
        )
        terminal_time_range = [
            float(telemetry["time_s"][-padding]),
            float(telemetry["time_s"][-1]),
        ]
    assert terminal_joint_speed_ratio <= 1
    assert terminal_object_linear_speed <= contract["linear_speed_m_s"]
    assert terminal_object_angular_speed <= contract["angular_speed_rad_s"]
    assert terminal_environment_penetration <= contract["loaded_penetration_m"]
    assert terminal_object_environment_penetration <= contract["loaded_penetration_m"]

    return {
        "artifact_role": root.name,
        "control": expected_control,
        "task_status": score["task_status"],
        "task_success": score["task_success"],
        "task_checks": score["task_checks"],
        "metrics": score["metrics"],
        "matched_clock_frames": frames,
        "terminal_padding_physics_frames": episode["terminal_padding_physics_frames"],
        "measured_time_range_s": speed["time_range_s"],
        "terminal_hold": {
            "physics_frames": padding,
            "time_range_s": terminal_time_range,
            "maximum_joint_speed_ratio": terminal_joint_speed_ratio,
            "maximum_object_linear_speed_m_s": terminal_object_linear_speed,
            "maximum_object_angular_speed_rad_s": terminal_object_angular_speed,
            "maximum_loaded_robot_environment_penetration_m": terminal_environment_penetration,
            "maximum_loaded_object_environment_penetration_m": terminal_object_environment_penetration,
            "frozen_speed_and_penetration_gates_pass": True,
        },
        "maximum_joint_speed_ratio": speed["maximum_joint_speed_ratio"],
        "maximum_joint_speed_over_authored_cap_rad_s": speed["maximum_joint_speed_over_authored_cap_rad_s"],
        "maximum_loaded_robot_environment_penetration_m": speed["maximum_loaded_robot_environment_penetration_m"],
        "self_geometry": {
            "frame_count": geometry["frame_count"],
            "reference_collider_count": geometry["reference_collider_count"],
            "maximum_observed_penetration_m": max(
                [row["penetration_m"] for row in geometry["observed_pairs"]] or [0.0]
            ),
            "pairs_above_tolerance": 0,
            "unsupported_colliders": 0,
            "unmodeled_collision_groups": 0,
        },
        "bounded_native_actuation": {
            "status": actuator["status"],
            "articulation_iterations": actuator["articulation_iterations"],
            "physics_steps": actuator["physics_steps"],
            "maximum_explicit_effort_input_Nm": actuator["maximum_explicit_effort_input_Nm"],
            "runtime_caps_gains_and_types_unchanged": True,
            "mutation_attempts": [],
            "calibration_sha256": actuator["calibration_sha256"],
            "scope": actuator["scope"],
        },
        "persona_status": "UNVERIFIED",
        "complete_workflow_acceptance": False,
        "hashes": {
            name: sha(root / name)
            for name in (
                "episode.json",
                "measured_state.npz",
                "asset_scene.usdc",
                "bounded_native_actuation.json",
                "contact_speed_audit.json",
                "self_geometry.json",
            )
        },
    }, episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive", type=Path, required=True)
    parser.add_argument("--idle", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    positive, positive_episode = inspect_run(args.positive, "clamp", True)
    idle, idle_episode = inspect_run(args.idle, "idle", False)
    assert positive_episode["driver_sha256"] == idle_episode["driver_sha256"]
    assert positive_episode["source_scene_sha256"] == idle_episode["source_scene_sha256"]
    assert positive_episode["matched_clock_frames"] == idle_episode["matched_clock_frames"]

    calibration = load(args.calibration)
    assert calibration["status"] == "CALIBRATION_PASS"
    assert calibration["articulation_iterations"] == [64, 4]
    assert len(calibration["cases"]) == 8
    assert sha(args.calibration) == positive["bounded_native_actuation"]["calibration_sha256"]
    assert sha(args.calibration) == idle["bounded_native_actuation"]["calibration_sha256"]

    replay = load(args.replay / "render.json")
    video = args.replay / "measured_replay.mp4"
    assert replay["status"] == "RENDERED_MEASURED_STATE_CAMERA_OVERRIDE"
    assert replay["source_trace_sha256"] == positive_episode["trace_sha256"]
    assert replay["geometry_baseline_sha256"] == positive_episode["source_scene_sha256"]
    assert replay["video_sha256"] == sha(video)
    assert replay["physics_steps"] == 0 and replay["model_calls"] == 0

    report = {
        "schema": "b07_native456_matched_bundle.v1",
        "status": "AUXILIARY_TASK_AND_BOUNDED_NATIVE_PHYSICAL_CONTROLS_PASS",
        "scope": __doc__,
        "positive": positive,
        "idle": idle,
        "matched_driver_sha256": positive_episode["driver_sha256"],
        "matched_source_scene_sha256": positive_episode["source_scene_sha256"],
        "calibration": {
            "report": args.calibration.name,
            "sha256": sha(args.calibration),
            "status": calibration["status"],
            "articulation_iterations": calibration["articulation_iterations"],
            "case_count": len(calibration["cases"]),
        },
        "replay": {
            "artifact_role": args.replay.name,
            "video": video.name,
            "video_sha256": replay["video_sha256"],
            "video_frames": replay["video_frames"],
            "video_fps": replay["video_fps"],
            "physics_steps": 0,
            "model_calls": 0,
            "renderer_sha256": replay["renderer_sha256"],
        },
        "persona_status": "UNVERIFIED",
        "persona_gap": positive_episode["diagnostic_score"]["persona_gap"],
        "complete_workflow_acceptance": False,
        "not_claimed": [
            "isolated per-frame motor torque telemetry",
            "source-motion success",
            "persona success",
            "full B07 completion",
        ],
        "auditor_sha256": sha(Path(__file__)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": report["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()

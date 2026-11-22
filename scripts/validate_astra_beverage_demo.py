#!/usr/bin/env python3
"""Independently audit saved Task 18 Astra pick/place episodes on CPU.

Usage: .runtime/isaacsim-python scripts/validate_astra_beverage_demo.py RUN_A RUN_B

Reads exact RGB-D/API artifacts, native contacts and dense physics/commands;
re-scores the unchanged task, reproduces geometric grounding and motor commands,
and decodes the videos. Never starts SimulationApp or calls a model API.
--skip-video is explicitly a partial audit and cannot qualify a complete demo.
Recorded source hashes must match the current checkout.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/beverage_selection"
sys.path[:0] = [str(ROOT), str(ROOT / "tasks")]

from beverage_selection.trajectory import evaluate_trace
from beverage_selection.motion_quality import assess
from beverage_selection.record_episode import source_manifest
from beverage_selection._support.kinematics import Joint, USDJointKinematics, transform
from beverage_selection._support.motion import arm_joint_names
from persona_bridge.astra import MODEL, load_json
from persona_bridge.astra_manipulation import (
    build_manipulation_request_body, parse_manipulation_response, prepare_manipulation_input,
)
from persona_bridge.catalog import export_case
from persona_bridge.instructions import personalize_instruction
from persona_bridge.profiles import load_profile
from scripts.bottle_depth_grounding import estimate_bottle, estimate_place_region
from scripts.visual_bottle_controller import CLOSED_HAND_RAD, TCP_LOCAL_M, bottle_pick_geometry, bottle_place_geometry

WORKFLOW_SOURCES = (
    "scripts/record_astra_beverage_demo.py", "scripts/visual_bottle_controller.py",
    "scripts/bottle_depth_grounding.py", "scripts/visual_press_controller.py",
    "scripts/astra_manipulation_worker.py", "persona_bridge/astra_manipulation.py", "persona_bridge/astra.py",
    "scripts/probe_task_inference.py", "scripts/robot_video_composite.py", "scripts/record_gr00t_task_video.py",
    "persona_bridge/catalog.py", "persona_bridge/instructions.py", "persona_bridge/profiles.py",
    "persona_bridge/runtime.py", "persona_bridge/__main__.py", "scripts/task_registry.py",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return load_json(Path(path).read_bytes())


def read_gzip(path):
    with gzip.open(path, "rb") as stream:
        return load_json(stream.read())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rgb_digest(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def close(a, b, tolerance=1e-8):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[k], b[k], tolerance) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tolerance
    return a == b


def image_array(path):
    with Image.open(path) as image:
        require(image.mode == "RGB", "Saved camera image is not RGB")
        return np.asarray(image).copy()


def image_difference(a, b):
    require(a.shape == b.shape, "Compared image dimensions differ")
    return float(np.abs(a.astype(float) - b.astype(float)).mean())


def initial_sensor_equivalence(rgb_a, rgb_b, depth_a, depth_b):
    """Bound RTX radiometric variation while requiring exact depth registration.

    A single RTX sample per pixel is not deterministic color evidence. Compare
    the unmodified submitted images with explicit 8-bit intensity, chromaticity
    and edge-alignment bounds. No adjusted image is sent to the model or saved
    as replacement evidence. Scene/state/source/camera equality is checked
    separately; no depth tolerance or spatial image alignment is introduced.
    """
    a, b = np.asarray(rgb_a), np.asarray(rgb_b)
    da, db = np.asarray(depth_a), np.asarray(depth_b)
    require(a.dtype == b.dtype == np.uint8 and a.ndim == 3 and a.shape == b.shape and a.shape[2] == 3,
            "Initial RGB dimensions/dtypes differ")
    require(da.dtype == db.dtype == np.float32 and da.shape == db.shape == a.shape[:2],
            "Initial optical depth dimensions/dtypes differ")
    positive_a, positive_b = np.isfinite(da) & (da > 0), np.isfinite(db) & (db > 0)
    masks_equal = np.array_equal(positive_a, positive_b) and np.array_equal(np.isfinite(da), np.isfinite(db))
    depth_exact = np.array_equal(da, db, equal_nan=True)
    valid = positive_a & positive_b
    a, b = a.astype(float), b.astype(float)
    absolute = np.abs(a-b)
    # Sum-normalized color suppresses achromatic lighting variation. A floor
    # of 30 summed levels prevents near-black 8-bit noise from dominating it.
    chroma_a, chroma_b = [value/np.maximum(value.sum(axis=-1, keepdims=True), 30.) for value in (a, b)]
    chroma = np.linalg.norm(chroma_a-chroma_b, axis=-1)
    local_chroma = max(float(chroma[y:y+32, x:x+32].mean())
                       for y in range(0, a.shape[0], 32) for x in range(0, a.shape[1], 32))
    gradients = []
    for value in (a, b):
        luma = gaussian_filter(value@np.array([.2126, .7152, .0722]), 1.)
        gradients.append(np.stack([sobel(luma, axis=i) for i in (0, 1)]).ravel())
    magnitude = float(np.linalg.norm(gradients[0])*np.linalg.norm(gradients[1]))
    edge_cosine = float(np.dot(*gradients)/magnitude) if magnitude > 1e-12 else 0.
    bounds = {"rgb_mean_absolute_levels": .02*255., "rgb_p99_absolute_levels": .10*255.,
              "mean_chromaticity_distance": .01, "p99_chromaticity_distance": .04,
              "maximum_32px_tile_mean_chromaticity_distance": .025,
              "minimum_smoothed_luma_gradient_cosine": .99}
    measured = {"rgb_mean_absolute_levels": float(absolute.mean()), "rgb_max_absolute_levels": float(absolute.max()),
                "rgb_p99_absolute_levels": float(np.quantile(absolute, .99)),
                "mean_chromaticity_distance": float(chroma.mean()),
                "p99_chromaticity_distance": float(np.quantile(chroma, .99)),
                "maximum_32px_tile_mean_chromaticity_distance": local_chroma,
                "smoothed_luma_gradient_cosine": edge_cosine,
                "depth_identical": bool(depth_exact), "depth_masks_identical": bool(masks_equal),
                "positive_depth_pixels": int(valid.sum()),
                "maximum_depth_difference_m": float(np.max(np.abs(da[valid].astype(float)-db[valid].astype(float)))) if valid.any() else None}
    passed = bool(depth_exact and masks_equal and valid.any()
                  and all(measured[key] <= limit for key, limit in bounds.items() if not key.startswith("minimum_"))
                  and edge_cosine >= bounds["minimum_smoothed_luma_gradient_cosine"])
    return {"passed": passed, "measured": measured, "bounds": bounds,
            "scope": "Bounded RTX color variation with exact per-pixel float32 depth; original API images remain unmodified."}


def contact_reconstruction(trace, ledger, global_events, fixture_paths):
    """Rebuild native actor lists and unexpected contacts from independent logs."""
    steps = len(trace)-1
    measured, unexpected = {}, {}
    ledger_pairs, global_pairs = Counter(), Counter()
    home = []
    for event in ledger:
        step = event["step"]
        require(type(step) is int and -60 <= step < steps, "Invalid ledger step")
        robot, fixture = event["robot_body"], event["fixture_body"]
        require(robot.startswith("/World/Robot/") and fixture in fixture_paths, "Invalid ledger actors")
        impulse, separation, points = event["impulse_Ns"], event["minimum_separation_m"], event["points"]
        require(math.isfinite(impulse) and impulse >= 0 and math.isfinite(separation)
                and type(points) is int and points > 0, "Invalid ledger contact measurement")
        ledger_pairs[(step, robot, fixture, points, impulse, separation)] += 1
        if step >= 0 and impulse > 1e-9:
            measured.setdefault(step+1, {}).setdefault(fixture, []).append(robot)
    for event in global_events:
        step, actors = event["step"], event["actors"]
        require(type(step) is int and -60 <= step < steps and isinstance(actors, list) and len(actors) == 2,
                "Invalid global contact step/actors")
        flags = [isinstance(a, str) and a.startswith("/World/Robot/") for a in actors]
        require(any(flags) and event["self_contact"] == all(flags), "Invalid robot contact classification")
        impulse, separation, points = event["impulse_Ns"], event["minimum_separation_m"], event["points"]
        require(math.isfinite(impulse) and impulse >= 0 and math.isfinite(separation)
                and type(points) is int and points > 0, "Invalid global contact measurement")
        fixture = next((a for a in actors if a in fixture_paths), None)
        if fixture is not None:
            robot = next(a for a in actors if a.startswith("/World/Robot/"))
            global_pairs[(step, robot, fixture, points, impulse, separation)] += 1
        floor_foot = "/World/Floor" in actors and any(a.endswith("_ankle_roll_link") for a in actors)
        fingers_bottle = any(a.startswith("/World/Objects/") for a in actors) and any(
            "/left_hand/" in a or "/right_hand/" in a for a in actors)
        if -12 <= step < 0 and impulse > 1e-6 and not floor_foot:
            home.append(event)
        if step >= 0:
            require(event["phase"] == trace[step+1]["phase"], "Contact phase differs from physical trace")
            if impulse > 1e-6 and not floor_foot and not fingers_bottle:
                unexpected.setdefault(step+1, []).append(event)
    normalize = lambda value: {k: sorted(v) for k, v in value.items()}
    require(ledger_pairs == global_pairs, "Independent native contact subscriptions disagree")
    require(all(normalize(row["contacts"]) == normalize(measured.get(index, {}))
                for index, row in enumerate(trace)), "Trace grasp actors do not reconstruct from native contacts")
    require(all(row["unexpected_contacts"] == unexpected.get(index, []) for index, row in enumerate(trace)),
            "Trace unexpected-contact classification does not reconstruct")
    return {"ledger_events": len(ledger), "global_events": len(global_events),
            "initial_home_clear": not home, "no_unexpected_contacts": not unexpected}


def replay_controller(metadata, dt):
    """Replay the documented sampler independently; no controller or IK calls."""
    require(metadata["constant_step_dt"] is True and metadata["step_dt_s"] == dt,
            "Controller used another or varying physics step")
    require(metadata["replay_protocol"]["sample_order"] == "sample_then_increment_elapsed"
            and metadata["replay_protocol"]["carry_segment_overshoot"] is False,
            "Unsupported controller sampling protocol")
    count = metadata["control_calls"]
    require(type(count) is int and count > 0, "Invalid controller call count")
    output = [None] * count
    segments = metadata["trajectory_segments"]
    events = [(segment["start_control_call"], "segment", segment) for segment in segments]
    events += [(hold["control_call"], "completion", hold) for hold in metadata["completion_holds"]]
    current = metadata["initial_clamped_joint_targets_rad"].copy()
    cursor = 0
    for start, kind, item in sorted(events, key=lambda row: row[0]):
        require(type(start) is int and start == cursor, "Controller events overlap or leave an unrecorded gap")
        if kind == "completion":
            require(item["dt_s"] == dt and abs(item["controller_time_s"]-start*dt) < 1e-7,
                    "Completion hold clock mismatch")
            output[cursor] = {"phase": item["mode"] + "_complete", "joint_targets_rad": current.copy()}
            cursor += 1
            continue
        require(close(current, item["initial_joint_targets_rad"], 1e-9), "Segment initial targets are discontinuous")
        require(abs(item["start_controller_time_s"] - start*dt) < 1e-7, "Segment clock mismatch")
        duration, dwell = item["duration_s"], item["dwell_s"]
        require(math.isfinite(duration) and duration > 0 and math.isfinite(dwell) and dwell >= 0,
                "Invalid segment duration")
        initial, elapsed, ticks = current.copy(), 0., 0
        while elapsed < duration+dwell:
            require(cursor < count, "Replay exceeds the declared controller calls")
            t = min(1., elapsed/duration)
            blend = t if item["kind"] == "fingers" else t*t*t*(10.-15.*t+6.*t*t)
            if item["kind"] in ("fingers", "joints"):
                targets = item["target_joint_positions_rad"]
                require(set(targets) == set(item["controlled_joint_names"]), "Joint-target field coverage mismatch")
                current.update({n: initial[n] + blend*(v-initial[n]) for n, v in targets.items()})
            elif item["kind"] == "move":
                knots, cumulative = item["joint_knots_rad"], item["cumulative"]
                require(len(knots) == len(cumulative) >= 2 and cumulative[0] == 0. and cumulative[-1] == 1.
                        and all(a < b for a, b in zip(cumulative, cumulative[1:])), "Invalid joint path fractions")
                current.update({n: float(np.interp(blend, cumulative, [k[n] for k in knots]))
                                for n in item["controlled_joint_names"]})
            else:
                require(item["kind"] == "hold" and not item["controlled_joint_names"], "Unknown replay segment")
            require(all(math.isfinite(v) for v in current.values()), "Nonfinite replayed joint target")
            output[cursor] = {"phase": item["phase"], "joint_targets_rad": current.copy()}
            cursor += 1
            ticks += 1
            elapsed += dt
        require(item["completed"] is True and item["steps_executed"] == ticks
                and abs(item["elapsed_s"] - elapsed) < 1e-8, "Segment elapsed time/count does not reproduce")
    require(cursor == count and abs(metadata["controller_time_s"] - count*dt) < 1e-7,
            "Controller total timing does not reproduce")
    return output


def replay_groundings(decisions, recorded_skills):
    """Re-ground only model-selected targets using current/past saved sensors.

    The receiving pixel identifies a visible support region. Its conservative
    interior is reconstructed with the earlier pick observation and the fitted
    bottle radius, never task fixtures, object poses or scoring information.
    """
    require(len(decisions) >= 2 and len(recorded_skills) == 2,
            "Expected one physical pick and one place")
    groundings, sensor_history = [], []
    for decision, skill, expected in zip(decisions[:2], recorded_skills, ("pick_bottle", "place_bottle")):
        action, cal = decision["action"], decision["calibration"]
        require(action["skill"] == expected and skill["decision_index"] == decision["index"]
                and skill["action"] == action and close(skill["time_s"], decision["time_s"]),
                "Physical skill lacks matching model decision")
        camera = np.asarray(cal["camera_world_opencv"])
        if expected == "pick_bottle":
            box = [action["target_box"][k] for k in ("x_min", "y_min", "x_max", "y_max")]
            geometry = estimate_bottle(decision["rgb"], decision["depth"], box, action["target_pixel"],
                                       cal["intrinsics"], camera)
        else:
            geometry = estimate_place_region(decision["rgb"], decision["depth"], action["target_pixel"],
                                              cal["intrinsics"], camera, history=sensor_history,
                                              object_radius_m=groundings[0]["radius_m"])
            geometry["history_decision_indices"] = [item["decision_index"] for item in sensor_history]
        require(close(geometry, skill["grounding"]), "Model-selected RGB-D grounding does not reproduce")
        groundings.append(geometry)
        sensor_history.append({"rgb": decision["rgb"].copy(), "depth": decision["depth"].copy(),
                               "intrinsics": cal["intrinsics"], "camera_world_opencv": camera,
                               "decision_index": decision["index"]})
    return groundings


def validated_runtime_root(recorded, authored, trace):
    """Bind the runtime USD root to independent authored and measured poses.

    PhysX writes float32 poses back to USD. Its resulting root matrix differs
    slightly from both the original authored transform and a normalized world
    quaternion in the trace. Check that discrepancy in metric/angular units,
    then use the recorded runtime frame for exact downstream geometry and FK.
    """
    root = np.asarray(recorded, dtype=float)
    require(root.shape == (4, 4) and np.isfinite(root).all()
            and np.allclose(root[3], [0., 0., 0., 1.], atol=1e-12, rtol=0.)
            and np.allclose(root[:3, :3].T @ root[:3, :3], np.eye(3), atol=1e-9, rtol=0.)
            and abs(np.linalg.det(root[:3, :3])-1.) <= 1e-9,
            "Recorded runtime robot root is not a rigid transform")
    def errors(reference):
        reference = np.asarray(reference, dtype=float)
        position = float(np.linalg.norm(root[:3, 3]-reference[:3, 3]))
        angle = float(np.linalg.norm(Rotation.from_matrix(root[:3, :3]@reference[:3, :3].T).as_rotvec()))
        return position, angle
    authored_error = errors(authored)
    require(authored_error[0] <= 1e-6 and authored_error[1] <= 1e-6,
            "Runtime robot root differs from the authored fixed base by over 1 um/1 urad")
    require(trace and "/World/Robot/pelvis" in (trace[0].get("link_poses") or {}),
            "Missing independently measured initial pelvis pose")
    samples = []
    for row in trace:
        pose = (row.get("link_poses") or {}).get("/World/Robot/pelvis")
        if pose is not None:
            samples.append(errors(transform(pose["position"], pose["orientation_wxyz"])))
    maximum = np.max(samples, axis=0)
    require(maximum[0] <= 1e-6 and maximum[1] <= 1e-6,
            "Runtime robot root differs from measured fixed-base poses by over 1 um/1 urad")
    return root.copy(), {"authored_position_difference_m": authored_error[0],
                         "authored_orientation_difference_rad": authored_error[1],
                         "measured_pelvis_samples": len(samples),
                         "maximum_measured_position_difference_m": float(maximum[0]),
                         "maximum_measured_orientation_difference_rad": float(maximum[1]),
                         "position_limit_m": 1e-6, "orientation_limit_rad": 1e-6}


class Audit:
    def __init__(self, directories, *, skip_video=False, ffmpeg=None):
        self.directories = [Path(p).resolve() for p in directories]
        self.skip_video, self.ffmpeg = skip_video, ffmpeg
        self.config = read_json(TASK / "config/task.json")
        self.checks, self.cases, self.kinematics = [], [], None

    def check(self, name, passed, detail=None):
        record = {"check": name, "passed": bool(passed)}
        if detail is not None:
            record["detail"] = detail
        self.checks.append(record)

    def section(self, name, function):
        try:
            function()
        except Exception as error:
            self.check(name + ": readable_complete_evidence", False, f"{type(error).__name__}: {error}")

    def sources(self, case):
        report, label = case["report"], case["label"]
        recorded = report["source_sha256"]
        required = set(source_manifest()) | set(WORKFLOW_SOURCES)
        self.check(label + ": source_dependency_coverage", required <= set(recorded), {"missing": sorted(required-set(recorded))})
        mismatches = [name for name, expected in recorded.items()
                      if not (ROOT/name).resolve().is_relative_to(ROOT) or not (ROOT/name).is_file()
                      or digest(ROOT/name) != expected]
        self.check(label + ": recorded_sources_match_checkout", not mismatches, {"mismatches": mismatches})
        scene = "home_backgrounds/beverage_selection_home_initial.usda"
        self.check(label + ": original_furnished_scene", report["scene"] == scene and report["scene_sha256"] == digest(ROOT/scene))

    def physics(self, case):
        report, directory, label = case["report"], case["directory"], case["label"]
        trace, commands = read_gzip(directory/"trace.json.gz"), read_gzip(directory/"commands.json.gz")
        case.update(trace=trace, commands=commands)
        dt, steps, persona = report["physics_dt"], report["physics_steps"], report["persona"]
        require(persona in ("A", "B") and dt == self.config["physics_dt"], "Unexpected task case/physics timestep")
        require(type(steps) is int and steps > 0 and len(trace) == steps+1 and len(commands) == steps,
                "Dense physics/command coverage is incomplete")
        require(all(close(row["time_s"], index*dt, 1e-7) and close(row["physics_time_s"], index*dt, 1e-6)
                    for index, row in enumerate(trace)), "Dense measured physics clock mismatch")
        require(all(command["step"] == index and command["phase"] == trace[index+1]["phase"]
                    for index, command in enumerate(commands)), "Command/physics row timing mismatch")
        require(report["initial_state"] == trace[0]
                and hashlib.sha256(json.dumps(trace[0], sort_keys=True).encode()).hexdigest() == report["initial_state_sha256"],
                "Initial-state snapshot/hash mismatch")
        self.check(label + ": complete_dense_physics_and_command_history", True, {"steps": steps, "duration_s": steps*dt})
        native = evaluate_trace(trace, persona)
        opposite = evaluate_trace(trace, "B" if persona == "A" else "A")
        case.update(evaluation=native, opposite=opposite)
        self.check(label + ": native_score_reproduces", all(report["evaluation"][key] == value for key, value in native.items()))
        self.check(label + ": opposite_score_reproduces", opposite == report["wrong_persona_evaluation"])
        self.check(label + ": actual_native_persona_completion", native["success"] is True, native["metrics"])
        self.check(label + ": opposite_persona_fails_with_same_physical_progress", opposite["success"] is False
                   and opposite["metrics"]["progress"] == native["metrics"]["progress"] == 1.)
        contacts = contact_reconstruction(trace, read_gzip(directory/"contact_events.json.gz"),
                                          read_gzip(directory/"global_contacts.json.gz"),
                                          {obj["prim_path"] for obj in self.config["objects"].values()})
        self.check(label + ": native_contacts_independently_reconstruct", True, contacts)
        self.check(label + ": no_unexpected_or_initial_home_contacts", contacts["initial_home_clear"] and contacts["no_unexpected_contacts"])
        motion = assess(trace, commands, "baseline", dt)
        self.check(label + ": motion_quality_reproduces_and_passes", motion == report["motion_quality"] and motion["passed"])
        runtime = report["runtime_checks"]
        self.check(label + ": successful_real_model_run_and_runtime_checks", report["status"] == "ok"
                   and report["success"] is True and report["real_model_inference"] is True
                   and report["baseline_diagnostic"] is False and report["model"] == MODEL and report["task_id"] == 18
                   and bool(runtime) and all(v is True for v in runtime.values()))

    def cameras(self, case):
        directory, report, label = case["directory"], case["report"], case["label"]
        initial = read_json(directory/"initial_camera.json")
        require(initial == report["camera"]["initial_calibration"], "Initial calibration/report mismatch")
        timings = [load_json(line) for line in (directory/"camera_timing.jsonl").read_text().splitlines() if line.strip()]
        require(timings, "Missing camera capture log")
        base_step = initial["simulation_physics_step"] - initial["episode_physics_step"]
        base_time = initial["simulation_time_s"] - initial["time_s"]
        last_after, captured = -1, set()
        for timing in timings:
            tick = timing["episode_physics_step"]
            require(type(tick) is int and 0 <= tick <= report["physics_steps"], "Invalid camera physics step")
            require(timing["camera"] == "head_and_third_same_graph"
                    and timing["capture_source"] == "fresh_replicator_graph" and timing["physics_steps_added_by_capture"] == 0,
                    "Cameras lack shared fresh render or capture advanced physics")
            require(timing["dispatcher_compute_after"] > timing["dispatcher_compute_before"] >= last_after,
                    "Render graph did not monotonically advance")
            last_after = timing["dispatcher_compute_after"]
            require(timing["simulation_physics_step"] - tick == base_step
                    and abs(timing["time_s"] - tick*report["physics_dt"]) < 1e-7
                    and abs(timing["simulation_time_s"] - timing["time_s"] - base_time) < 1e-5,
                    "Camera/physics clock correspondence failed")
            captured.add(tick)
        case.update(timings=timings, initial_calibration=initial)
        expected = {0, report["physics_steps"]}
        if not self.skip_video:
            stride = round(1/(report["physics_dt"]*report["video"]["fps"]))
            expected.update(range(stride, report["physics_steps"]+1, stride))
        self.check(label + ": cameras_fresh_at_every_recorded_physics_frame", expected <= captured,
                   {"capture_count": len(timings), "distinct_physics_steps": len(captured)})

    def model(self, case):
        directory, report, label = case["directory"], case["report"], case["label"]
        profile = export_case(18, report["persona"])
        compiled = personalize_instruction(self.config["instruction"], load_profile(directory/"inputs/profile.json"), task=18)
        self.check(label + ": authored_profile_and_instruction_recompile_exactly",
                   profile == read_json(directory/"inputs/profile.json") and compiled == read_json(directory/"inputs/instruction.json")
                   and compiled["personalized_instruction"] == report["instruction"]
                   and report["raw_instruction"] == self.config["instruction"] and compiled["provenance"]["uses_reference_goals"] is False)
        calls = report["inference_calls"]
        require(len(calls) == report["inference_call_count"] == 3, "Complete demo requires fresh pick, place and finish decisions")
        require(sorted(p.name for p in (directory/"exchange").glob("inference_*")) == [f"inference_{i:03d}" for i in range(3)],
                "Unaccounted API inference artifacts")
        history, decisions, ids, prior_time = [], [], set(), -1.
        for index, (call, expected_skill) in enumerate(zip(calls, ("pick_bottle", "place_bottle", "finish"))):
            obs, exchange = directory/"observations"/f"{index:03d}", directory/"exchange"
            api = exchange/f"inference_{index:03d}"
            response, request = read_json(api/"response.json"), read_json(api/"request.json")
            handoff = read_json(exchange/f"request_{index:03d}.json")
            require(call == read_json(exchange/f"response_{index:03d}.json") and call["status"] == "ok"
                    and handoff["request_id"] == call["request_id"] and call["request_index"] == index,
                    "API handoff/recorded response mismatch")
            with np.load(obs/"sensors.npz", allow_pickle=False) as sensors:
                require(set(sensors.files) == {"rgb", "joint_names", "joint_positions_rad", "joint_velocities_rad_s", "time_s"},
                        "Unexpected fields in public sensor handoff")
                rgb, names = sensors["rgb"].copy(), sensors["joint_names"].tolist()
                q, qd, timestamp = sensors["joint_positions_rad"], sensors["joint_velocities_rad_s"], sensors["time_s"]
                require(q.shape == qd.shape == (1, len(names)) and timestamp.shape == (1,), "Sensor state shape mismatch")
                q, qd, timestamp = q[0].tolist(), qd[0].tolist(), float(timestamp[0])
            require(rgb.dtype == np.uint8 and rgb.shape == (720, 960, 3), "Unexpected robot camera image")
            require(timestamp > prior_time, "Model reuses stale physical observation")
            prior_time = timestamp
            calibration = read_json(obs/"camera.json")
            tick = calibration["episode_physics_step"]
            require(type(tick) is int and 0 <= tick < len(case["trace"]) and abs(timestamp - tick*report["physics_dt"]) < 1e-7
                    and close(timestamp, call["simulation_time_s"]), "Decision/physical timestamp mismatch")
            row = case["trace"][tick]
            require(close(dict(zip(names, q)), row["joints"], 1e-6)
                    and close(qd, row["joint_velocities_rad_s"], 1e-6), "Model joints differ from actual dense physics state")
            require(any(all(calibration.get(k) == v for k, v in timing.items() if k != "camera")
                        for timing in case["timings"]), "Model image lacks matching fresh capture")
            allowed = [expected_skill, "finish"] if expected_skill != "finish" else ["finish"]
            if history:
                require(handoff["previous_skill_status"] == "executed", "Controller supplied non-enum or success feedback")
                history[-1]["status"] = "executed"
            require(handoff["available_skills"] == allowed and handoff["instruction"] == report["instruction"],
                    "Model stage/instruction mismatch")
            public = prepare_manipulation_input(report["instruction"], {"joint_names": names, "joint_positions_rad": q,
                "joint_velocities_rad_s": qd}, image_width=960, image_height=720, time_s=timestamp,
                available_skills=allowed, previous_skills=history)
            png = (api/"robot_camera.png").read_bytes()
            require(request == build_manipulation_request_body(public, png), "API body contains altered or privileged input")
            require(hashlib.sha256(png).hexdigest() == call["image_sha256"]
                    and np.array_equal(rgb, image_array(api/"robot_camera.png"))
                    and np.array_equal(rgb, image_array(obs/"robot_camera.png")), "API RGB does not match saved sensors")
            action = parse_manipulation_response(response, 960, 720, allowed)
            require(action == call["action"] and action["skill"] == expected_skill, "Executed action differs from actual model response")
            require(call["model"] == MODEL and response["id"] == call["response_id"] and response["id"] not in ids
                    and call["usage"] == response.get("usage", {}) and call["api_attempts"] == 1,
                    "Provider identity, usage or attempt evidence mismatch")
            ids.add(response["id"])
            history.append({**action, "status": "issued"})
            depth = np.load(obs/"depth_m.npy", allow_pickle=False)
            require(depth.shape == rgb.shape[:2], "RGB and depth dimensions disagree")
            decisions.append({"index": index, "action": action, "public": public, "rgb": rgb, "depth": depth,
                              "calibration": calibration, "time_s": timestamp, "tick": tick,
                              "joints": dict(zip(names, q)), "response_id": response["id"]})
            self.check(f"{label}: decision_{index:03d}_exact_api_sensor_response", True, {"skill": expected_skill, "response_id": response["id"]})
        case["decisions"] = decisions
        first = decisions[0]
        initial_rgb = image_array(directory/"initial_robot_camera.png")
        initial_depth = np.load(directory/"initial_depth_m.npy", allow_pickle=False)
        self.check(label + ": first_model_observation_matches_initial_scene", first["tick"] == 0
                   and image_difference(first["rgb"], initial_rgb) <= 2.
                   and np.array_equal(first["depth"], initial_depth, equal_nan=True))

    def robot_model(self):
        if self.kinematics is not None:
            return self.kinematics
        source = '''
import json,sys
from pxr import Usd,UsdGeom,UsdPhysics
stage=Usd.Stage.Open(sys.argv[1])
if stage is None or stage.GetCompositionErrors(): raise ValueError("Native USD composition failed")
def pose(joint,end):
 p=getattr(joint,"GetLocalPos%dAttr"%end)().Get();q=getattr(joint,"GetLocalRot%dAttr"%end)().Get()
 return {"position":list(p) if p is not None else [0,0,0],"quaternion":[q.GetReal(),*q.GetImaginary()] if q is not None else [1,0,0,0]}
def world(path): return UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
root="/World/Robot/pelvis";m=world(root)
anchor=world("/World/Robot/torso_link/d435_link")*world("/World/Robot/torso_link").GetInverse()
out={"root_path":root,"root_pose":[[m[j][i] for j in range(4)] for i in range(4)],"anchor_row":[list(r) for r in anchor],"joints":[]}
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
 movable=prim.IsA(UsdPhysics.RevoluteJoint)
 if not movable and not prim.IsA(UsdPhysics.FixedJoint): continue
 j=UsdPhysics.Joint(prim);parents=j.GetBody0Rel().GetTargets();children=j.GetBody1Rel().GetTargets()
 if not parents or not children: continue
 v=UsdPhysics.RevoluteJoint(prim) if movable else None
 out["joints"].append({"name":prim.GetName(),"parent":str(parents[0]),"child":str(children[0]),"a":pose(j,0),"b":pose(j,1),"movable":movable,"axis":str(v.GetAxisAttr().Get()) if movable else "X","lower":v.GetLowerLimitAttr().Get() if movable else 0,"upper":v.GetUpperLimitAttr().Get() if movable else 0})
print(json.dumps(out))
'''
        result = subprocess.run(["bash", str(ROOT/"scripts/usd_python.sh"), "-c", source,
                                 str(ROOT/"home_backgrounds/beverage_selection_home_initial.usda")],
                                capture_output=True, text=True, timeout=60)
        require(result.returncode == 0, "CPU USD reader failed: " + result.stderr[-1000:])
        data = load_json(result.stdout)
        model = USDJointKinematics.__new__(USDJointKinematics)
        model.root_path, model.root_pose = data["root_path"], np.asarray(data["root_pose"])
        model.by_child, model.by_name = {}, {}
        for j in data["joints"]:
            joint = Joint(j["name"], j["parent"], j["child"], transform(j["a"]["position"], j["a"]["quaternion"]),
                          np.linalg.inv(transform(j["b"]["position"], j["b"]["quaternion"])),
                          np.eye(3)["XYZ".index(j["axis"])], math.radians(j["lower"]), math.radians(j["upper"]), j["movable"])
            model.by_child[joint.child], model.by_name[joint.name] = joint, joint
        self.kinematics, self.anchor_local_row = model, np.asarray(data["anchor_row"])
        return model

    def geometry_and_controller(self, case):
        report, label, decisions = case["report"], case["label"], case["decisions"]
        model = copy.copy(self.robot_model())
        model.root_pose, root_binding = validated_runtime_root(
            report["controller"]["geometry"]["pick"]["robot_root_pose"], model.root_pose, case["trace"])
        self.check(label + ": runtime_root_matches_authored_and_measured_fixed_base", True, root_binding)
        camera_info = report["camera"]["head"]
        local = np.asarray(camera_info["local_transform_row_major"]).T
        expected_k = {"fx": 960*camera_info["focal_length_mm"]/camera_info["horizontal_aperture_mm"],
                      "fy": 720*camera_info["focal_length_mm"]/camera_info["vertical_aperture_mm"], "cx": 479.5, "cy": 359.5}
        for decision in decisions:
            cal = decision["calibration"]
            require(cal["depth_type"] == "distance_to_image_plane" and cal["depth_units"] == "meters"
                    and close(cal["intrinsics"], expected_k), "Incorrect optical depth/intrinsics convention")
            parent = cal["measured_parent_link_pose"]
            measured = transform(parent["position_m"], parent["orientation_wxyz"])
            expected = measured @ self.anchor_local_row.T @ local @ np.diag([1., -1., -1., 1.])
            require(close(expected.tolist(), cal["camera_world_opencv"], 1e-7), "Camera pose does not follow measured native parent")
            predicted = model.fk(decision["joints"], cal["native_link"])
            require(np.linalg.norm(predicted[:3, 3]-measured[:3, 3]) < .001
                    and np.linalg.norm(Rotation.from_matrix(predicted[:3,:3]@measured[:3,:3].T).as_rotvec()) < .002,
                    "Camera parent is inconsistent with measured robot joint FK")
        self.check(label + ": calibrated_camera_follows_measured_native_link", True)
        groundings = replay_groundings(decisions, report["skills"])
        metadata = report["controller"]
        require(close(metadata["initial_measured_joint_positions_rad"], decisions[0]["joints"], 1e-8)
                and close(metadata["tcp_local_m"], list(TCP_LOCAL_M)) and metadata["closed_hand_rad"] == CLOSED_HAND_RAD
                and metadata["arm_max_joint_speed_rad_s"] == .7, "Controller initialization/calibration differs")
        initial = {n: float(np.clip(v, model.by_name[n].lower, model.by_name[n].upper)) for n,v in decisions[0]["joints"].items()}
        require(close(metadata["initial_clamped_joint_targets_rad"], initial), "Initial targets were not measured and clamped")
        pick = bottle_pick_geometry(groundings[0]["center_world_m"], groundings[0]["grasp_point_world_m"][2],
                                    groundings[0]["base_z_m"], model.root_pose)
        place = bottle_place_geometry(groundings[1]["point_world_m"], pick)
        require(close(metadata["geometry"], {"pick": pick, "place": place}), "Motor waypoint geometry differs from sensed targets")
        self.check(label + ": pick_and_place_grounding_and_motor_geometry_reproduce", True)
        replay = replay_controller(metadata, report["physics_dt"])
        require(metadata["motor_sequence_done"] is True and metadata["mode"] == "place"
                and [o["mode"] for o in metadata["operations"]] == ["pick", "place"], "Incomplete motor operation history")
        require(metadata["operations"][0]["start_control_call"] == decisions[0]["tick"] == 0
                and metadata["operations"][1]["start_control_call"] == decisions[1]["tick"], "Motor/API stage timing mismatch")
        require(len(replay) == decisions[2]["tick"]
                and all(close(skill["completed_time_s"], following["time_s"])
                        for skill, following in zip(report["skills"], decisions[1:])), "Next image is not after motor completion")
        commands = case["commands"]
        require(len(commands) >= len(replay), "Missing executed commands")
        expected = replay + [{"phase": "model_finished", "joint_targets_rad": replay[-1]["joint_targets_rad"]}] * (len(commands)-len(replay))
        require(all(command["phase"] == wanted["phase"] and close(command["joint_targets_rad"], wanted["joint_targets_rad"], 1e-9)
                    for command, wanted in zip(commands, expected)), "Dense joint drives differ from reconstructed motor commands")
        self.check(label + ": every_dense_joint_command_reproduces", True, {"commands": len(commands), "motor_calls": len(replay)})
        violations = []
        max_actual = 0.
        for index, command in enumerate(commands):
            for n,v in command["joint_targets_rad"].items():
                require(n in model.by_name and model.by_name[n].movable and math.isfinite(v), "Unknown/nonfinite actuator command")
                joint = model.by_name[n]
                if not joint.lower-1e-5 <= v <= joint.upper+1e-5:
                    violations.append(index)
                actual = case["trace"][index+1]["joints"][n]
                max_actual = max(max_actual, joint.lower-actual, actual-joint.upper)
        self.check(label + ": native_drive_and_measured_joint_limits", not violations and max_actual <= .001
                   and close(max_actual, report["max_measured_limit_violation_rad"]), {"maximum_measured_violation_rad": max_actual})
        self.check_knots(metadata, model)
        self.check(label + ": native_fk_of_sensed_waypoints_and_reverse_paths", True)

    def check_knots(self, metadata, model):
        moving = arm_joint_names("left") + ["waist_yaw_joint"] + arm_joint_names("right")
        saved = {}
        for segment in metadata["trajectory_segments"]:
            if segment["kind"] != "move":
                continue
            knots = segment["joint_knots_rad"]
            require(segment["controlled_joint_names"] == moving, "Unexpected controlled arm joints")
            weights = np.asarray([max(abs(b[n]-a[n]) for n in moving) for a,b in zip(knots,knots[1:])])
            cumulative = np.r_[0., np.cumsum(np.maximum(weights, 1e-9))]
            require(close((cumulative/cumulative[-1]).tolist(), segment["cumulative"]), "Joint path arc fractions differ")
            if "reverse_of" in segment:
                original = saved[segment["reverse_of"]]
                require(knots == list(reversed(original["joint_knots_rad"])) and segment["duration_s"] == original["duration_s"],
                        "Return path does not retrace the incoming native joint path")
                continue
            desired = np.asarray(segment["target_tcp_world_m"])
            group = metadata["geometry"][segment["mode"]]
            require(close(desired.tolist(), group["waypoints"][segment["phase"]]), "IK endpoint differs from sensed waypoint")
            rotation = np.asarray(segment["target_rotation_world"])
            expected_rotation = metadata["geometry"]["pick"][
                "grasp_rotation" if segment["mode"] == "pick" or segment["phase"] == "clearance_lift" else "carry_rotation"]
            require(close(rotation.tolist(), expected_rotation), "IK orientation is not derived from sensed pick geometry")
            start = model.fk(knots[0], "/World/Robot/left_hand/left_hand_palm_link")
            start_point = (start @ np.r_[metadata["tcp_local_m"],1.])[:3]
            rv = Rotation.from_matrix(rotation@start[:3,:3].T).as_rotvec()
            require(len(segment["ik_reports"]) == len(knots)-1, "Missing IK diagnostics")
            for i, (q, recorded) in enumerate(zip(knots[1:],segment["ik_reports"]),1):
                fraction = i/(len(knots)-1)
                point = start_point+fraction*(desired-start_point)
                pose = model.fk(q,"/World/Robot/left_hand/left_hand_palm_link")
                actual = (pose@np.r_[metadata["tcp_local_m"],1.])[:3]
                orientation = Rotation.from_rotvec(fraction*rv).as_matrix()@start[:3,:3]
                position_error = float(np.linalg.norm(actual-point))
                angle_error = float(np.linalg.norm(Rotation.from_matrix(orientation@pose[:3,:3].T).as_rotvec()))
                require(position_error <= .0040001 and close(position_error,recorded["position_error_m"],1e-7)
                        and close(angle_error,recorded["orientation_error_rad"],1e-7), "Recorded native IK knot does not reproduce")
                require(all(model.by_name[n].lower-1e-6 <= v <= model.by_name[n].upper+1e-6 for n,v in q.items()),
                        "IK knot exceeds native joint limits")
            duration = max(segment["requested_duration_s"],1.875*cumulative[-1]/metadata["arm_max_joint_speed_rad_s"])
            require(close(duration,segment["duration_s"]), "IK path duration does not satisfy the motor speed rule")
            saved[segment["phase"]] = segment

    def video(self, case):
        directory, report, label = case["directory"], case["report"], case["label"]
        video, path = report["video"], directory/"rollout.mp4"
        require(path.is_file() and digest(path) == video["sha256"], "Video missing or changed")
        fps, dt = video["fps"], report["physics_dt"]
        stride = round(1/(fps*dt))
        frames = [load_json(line) for line in (directory/"video_frames.jsonl").read_text().splitlines() if line.strip()]
        require(len(frames) == video["frame_count"] == report["physics_steps"]//stride
                and report["physics_steps"] % stride == 0, "Video/physics frame count mismatch")
        for i, frame in enumerate(frames):
            tick = (i+1)*stride
            require(frame["frame_index"] == i and frame["physics_step"] == tick and close(frame["time_s"],tick*dt),
                    "Encoded frame timestamp mismatch")
            index = max(d["index"] for d in case["decisions"] if d["tick"] < tick)
            decision = case["decisions"][index]
            require(frame["latest_model_decision_index"] == index and close(frame["model_input_time_s"],decision["time_s"])
                    and frame["submitted_rgb_sha256"] == rgb_digest(decision["rgb"]), "Held model-input panel is stale or mislabeled")
            require(all(isinstance(frame[k],str) and re.fullmatch(r"[0-9a-f]{64}",frame[k]) for k in
                        ("live_head_rgb_sha256","third_person_rgb_sha256","composite_rgb_sha256")), "Missing frame hashes")
        executable = self.ffmpeg or shutil.which("ffmpeg")
        if not executable and (ROOT/".runtime/video_tools.json").is_file():
            executable = read_json(ROOT/".runtime/video_tools.json").get("ffmpeg")
        require(executable and Path(executable).is_file(), "CPU FFmpeg not found")
        decoded = subprocess.run([str(executable),"-v","error","-nostdin","-hwaccel","none","-threads","2",
            "-i",str(path),"-map","0:v:0","-f","framemd5","-"],capture_output=True,text=True,timeout=300)
        require(decoded.returncode == 0,"Video does not fully decode: "+decoded.stderr[-1000:])
        dimensions = re.search(r"#dimensions\s+0:\s*(\d+)x(\d+)",decoded.stdout)
        timebase = re.search(r"#tb\s+0:\s*(\d+/\d+)",decoded.stdout)
        require(dimensions and timebase,"Decoded video metadata missing")
        rows = [line.split(",") for line in decoded.stdout.splitlines() if line and not line.startswith("#")]
        base = float(Fraction(timebase.group(1)))
        duration = sum(int(row[3]) for row in rows)*base
        require(list(map(int,dimensions.groups())) == video["resolution"] == [1920,1080] and len(rows) == len(frames)
                and all(abs(int(row[2])*base-i/fps)<1e-6 for i,row in enumerate(rows))
                and close(duration,video["duration_s"],1e-6) and close(duration,report["duration_s"],1e-6),
                "Decoded video clock/resolution/count differs from physical history")
        self.check(label+": all_video_frames_decode_and_input_timeline_reproduces",True,
                   {"decoded_frames":len(rows),"duration_s":duration,"fps":fps})

    def pair(self):
        require(len(self.cases)==2,"A/B requires exactly two recordings")
        cases={case["report"]["persona"]:case for case in self.cases}
        require(set(cases)=={"A","B"},"Supply one A and one B recording")
        a,b=cases["A"],cases["B"];ra,rb=a["report"],b["report"]
        self.check("A/B: identical_initial_physical_state",ra["initial_state"]==rb["initial_state"]
                   and ra["initial_state_sha256"]==rb["initial_state_sha256"])
        self.check("A/B: identical_sources_scene_instruction_and_physics",all(ra[k]==rb[k] for k in
                   ("source_sha256","scene_sha256","raw_instruction","physics_dt")))
        camera_keys = ("intrinsics", "camera_world_opencv", "depth_type", "depth_units", "native_link")
        self.check("A/B: identical_camera_geometry", all(a["initial_calibration"][k] == b["initial_calibration"][k]
                   for k in camera_keys) and all(ra["camera"][k] == rb["camera"][k]
                   for k in ("head","third_person_eye","third_person_target")))
        pa,pb=a["decisions"][0]["public"].copy(),b["decisions"][0]["public"].copy()
        ia,ib=pa.pop("personalized_instruction"),pb.pop("personalized_instruction")
        self.check("A/B: initial_text_and_proprioception_differ_only_in_preference",pa==pb and ia!=ib)
        comparison = initial_sensor_equivalence(a["decisions"][0]["rgb"], b["decisions"][0]["rgb"],
                                               a["decisions"][0]["depth"], b["decisions"][0]["depth"])
        self.check("A/B: radiometric_equivalence_with_exact_depth", comparison["passed"], comparison)
        self.check("A/B: independent_provider_responses",not {d["response_id"] for d in a["decisions"]}&{d["response_id"] for d in b["decisions"]})
        self.check("A/B: distinct_selected_drinks_and_native_persona_outcomes",a["evaluation"]["success"] and b["evaluation"]["success"]
                   and a["evaluation"]["metrics"]["physical_deliveries"]==["sparkling_water"]
                   and b["evaluation"]["metrics"]["physical_deliveries"]==["orange_juice"]
                   and not a["opposite"]["success"] and not b["opposite"]["success"]
                   and a["decisions"][0]["action"]["target_pixel"]!=b["decisions"][0]["action"]["target_pixel"])

    def run(self):
        for index,directory in enumerate(self.directories):
            case={"directory":directory,"label":f"run_{index}:{directory.name}"}
            self.section(case["label"]+": report",lambda:case.update(report=read_json(directory/"report.json")))
            if "report" not in case:
                continue
            self.cases.append(case)
            for name,fn in (("sources",self.sources),("physics",self.physics),("cameras",self.cameras),
                            ("model",self.model),("geometry_and_controller",self.geometry_and_controller)):
                self.section(case["label"]+": "+name,lambda fn=fn:fn(case))
            if not self.skip_video:
                self.section(case["label"]+": video",lambda:self.video(case))
        if len(self.directories)==2:
            self.section("A/B",self.pair)
        failures=[c for c in self.checks if not c["passed"]]
        return {"schema_version":1,"validator":str(Path(__file__).relative_to(ROOT)),"validator_sha256":digest(Path(__file__)),
                "passed":not failures,"complete_ab_demo":not failures and len(self.cases)==2 and not self.skip_video,
                "scope":"partial_without_video" if self.skip_video else "A/B_demo" if len(self.directories)==2 else "single_run",
                "runs":[str(p) for p in self.directories],"passed_checks":len(self.checks)-len(failures),
                "failed_checks":len(failures),"failures":failures,"checks":self.checks}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs",type=Path,nargs="+")
    parser.add_argument("--skip-video",action="store_true",help="Partial audit; cannot qualify the complete video demo")
    parser.add_argument("--ffmpeg",type=Path)
    args=parser.parse_args(argv)
    if not 1<=len(args.runs)<=2:
        parser.error("Supply one run, or one A and one B recording")
    result=Audit(args.runs,skip_video=args.skip_video,ffmpeg=args.ffmpeg).run()
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0 if result["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())

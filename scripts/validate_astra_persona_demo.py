#!/usr/bin/env python3
"""Independently audit saved Task 87 Astra/RGB-D press demonstrations on CPU.

Usage::

    .runtime/isaacsim-python scripts/validate_astra_persona_demo.py RUN_A RUN_B

The validator only reads artifacts and repository sources. It never starts
Isaac Sim, calls a model API, executes robot commands, or rewrites evidence.
It re-scores the native dense physics history, reconstructs contacts, checks
the exact submitted RGB/model response, reproduces depth grounding and drive
commands, and decodes the videos with CPU ffmpeg. A single directory is useful
for development; only a passing A/B pair with media qualifies as a complete
demo. --skip-video explicitly produces a partial audit, never that qualification.

Source hashes must match the present checkout. Run the audit before changing
the recorded workflow, or check out its recorded revision to audit it later.
"""
from __future__ import annotations

import argparse
import base64
from fractions import Fraction
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/painter_speaker_volume"
sys.path[:0] = [str(ROOT), str(ROOT / "tasks")]

from painter_speaker_volume.task_logic import evaluate
from painter_speaker_volume.runtime import source_manifest
from persona_bridge.astra_skills import SYSTEM_PROMPT, parse_skill_response, prepare_skill_input
from scripts.visual_press_controller import estimate_surface, press_rotation

MODEL = "gpt-6-astra"
WORKFLOW_SOURCES = (
    "scripts/record_astra_persona_demo.py", "scripts/visual_press_controller.py",
    "scripts/astra_skill_policy_worker.py", "persona_bridge/astra_skills.py",
    "persona_bridge/astra.py", "scripts/robot_video_composite.py",
    "scripts/probe_task_inference.py", "scripts/record_gr00t_task_video.py",
)


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def close(a, b, tolerance=1e-8):
    """Compare nested telemetry, preserving dictionary keys and booleans."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[k], b[k], tolerance) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tolerance
    return a == b


def image_array(path):
    with Image.open(path) as image:
        require(image.mode == "RGB", f"Expected RGB image: {path}")
        return np.asarray(image).copy()


def pixel_equal(a, b):
    return a.shape == b.shape and bool(np.array_equal(a, b))


def rgb_difference(a, b):
    require(a.shape == b.shape, "Compared RGB images have different dimensions")
    return float(np.abs(a.astype(float) - b.astype(float)).mean())


class Audit:
    def __init__(self, directories, skip_video=False, ffmpeg=None):
        self.directories = [Path(p).resolve() for p in directories]
        self.skip_video, self.ffmpeg = skip_video, ffmpeg
        self.checks, self.cases = [], []
        self.config = read_json(TASK / "config/task.json")
        self.criteria = read_json(TASK / "config/success_criteria.json")
        self.paths = {item["body_path"]: item["name"] for item in read_json(TASK / "config/fixture_metadata.json")}
        self.kinematics = None

    def check(self, name, passed, detail=None):
        result = {"check": name, "passed": bool(passed)}
        if detail is not None:
            result["detail"] = detail
        self.checks.append(result)

    def section(self, name, function):
        try:
            function()
        except Exception as error:
            self.check(name + ": readable_complete_evidence", False,
                       f"{type(error).__name__}: {error}")

    def sources(self, case):
        report, label = case["report"], case["label"]
        recorded = report["source_sha256"]
        required = set(source_manifest()) | set(WORKFLOW_SOURCES)
        self.check(label + ": all_source_dependencies_recorded", required <= set(recorded),
                   {"missing": sorted(required - set(recorded))})
        mismatches = []
        for name, expected in recorded.items():
            path = (ROOT / name).resolve()
            if ROOT not in path.parents or not path.is_file() or digest(path) != expected:
                mismatches.append(name)
        self.check(label + ": recorded_sources_match_checkout", not mismatches, {"mismatches": mismatches})
        expected_scene = "tasks/painter_speaker_volume/scenes/painter_speaker_volume_g1.usda"
        self.check(label + ": native_scene_unchanged", report["scene"] == expected_scene
                   and report["scene_sha256"] == digest(ROOT / expected_scene))

    def physics(self, case):
        report, directory, label = case["report"], case["directory"], case["label"]
        trace = read_gzip(directory / "trace.json.gz")
        contacts = read_gzip(directory / "contact_events.json.gz")
        case.update(trace=trace, contacts=contacts)
        persona = report["persona"]
        require(persona in ("A", "B"), "Persona must be A or B")
        result = evaluate(trace, persona, self.criteria)
        wrong = evaluate(trace, "B" if persona == "A" else "A", self.criteria)
        case.update(evaluation=result, opposite=wrong)
        self.check(label + ": native_success", result["success"],
                   {"failed_native_checks": [k for k, v in result["checks"].items() if not v],
                    "final_volume_percent": result["metrics"].get("final_volume_percent")})
        self.check(label + ": native_score_reproduces", result == report["evaluation"])
        self.check(label + ": wrong_persona_score_reproduces", wrong == report["wrong_persona_evaluation"])
        self.check(label + ": wrong_persona_fails_only_personalization", not wrong["success"]
                   and wrong["metrics"].get("progress") == 1.
                   and {k for k, v in wrong["checks"].items() if not v} == {"persona_button", "persona_volume"})
        self.check(label + ": report_declares_successful_real_model_run", report.get("status") == "ok"
                   and report.get("success") is True and report.get("real_model_inference") is True
                   and report.get("task_id") == 87 and report.get("model") == MODEL)
        checks = report["runtime_checks"]
        self.check(label + ": runtime_checks_pass", bool(checks) and all(value is True for value in checks.values()),
                   {"failed": [key for key, value in checks.items() if value is not True]})
        dt, steps = report["physics_dt"], report["steps"]
        self.check(label + ": complete_native_rate_history", dt == self.config["physics_dt"]
                   and len(trace) == steps + 1
                   and all(abs(row["time_s"] - index * dt) < 1e-7 for index, row in enumerate(trace)))
        self.check(label + ": initial_sample_and_hash", report["initial_state"] == trace[0]
                   and hashlib.sha256(json.dumps(trace[0], sort_keys=True).encode()).hexdigest()
                   == report["initial_state_sha256"])
        self.check(label + ": physical_switch_display_matches", report["final_volume_display_percent"]
                   == result["metrics"].get("final_volume_percent"))
        recovered, unintended, home, previous_step = {}, [], [], -1
        for event in contacts:
            step, actors, impulse = event["step"], event["actors"], event["impulse_Ns"]
            require(type(step) is int and step < steps, "Invalid native contact step")
            require(isinstance(actors, list) and len(actors) == 2 and all(isinstance(a, str) for a in actors),
                    "Invalid contact actor pair")
            require(math.isfinite(impulse) and impulse >= 0 and event["points"] > 0, "Invalid native contact impulse")
            robot = [actor.startswith("/World/Robot/") for actor in actors]
            require(any(robot) and event["self_contact"] == all(robot), "Invalid robot contact classification")
            if event["phase"] == "home_settling" and impulse > 1e-6:
                home.append(event)
            if step < 0:
                continue
            require(step >= previous_step, "Native contact events are out of order")
            previous_step = step
            require(event["phase"] == trace[step + 1]["phase"], "Contact/trace phase mismatch")
            if impulse > 1e-9:
                recovered.setdefault(step, set()).update(self.paths[a] for a in actors if a in self.paths)
            if impulse > 1e-6 and not any(actor in self.paths for actor in actors):
                unintended.append(event)
        bad_rows = [index for index, row in enumerate(trace)
                    if row["robot_contacts"] != {button: button in recovered.get(index - 1, set())
                                                 for button in self.paths.values()}]
        self.check(label + ": native_contacts_reconstruct_every_sample", not bad_rows,
                   {"mismatched_rows": bad_rows[:10], "raw_contact_events": len(contacts)})
        self.check(label + ": home_has_no_robot_contact", not home)
        self.check(label + ": no_unintended_contacts", not unintended
                   and report["unintended_robot_contacts"] == unintended)

    def cameras(self, case):
        report, directory, label = case["report"], case["directory"], case["label"]
        calibration = read_json(directory / "initial_camera.json")
        case["initial_calibration"] = calibration
        self.check(label + ": initial_calibration_matches_report", calibration == report["camera"]["initial_calibration"])
        timings = [json.loads(line) for line in (directory / "camera_timing.jsonl").read_text().splitlines() if line.strip()]
        require(timings, "Camera timing log is empty")
        base_step = calibration["simulation_physics_step"] - calibration["episode_physics_step"]
        base_time = calibration["simulation_time_s"] - calibration["time_s"]
        after = -1
        captured = {"head": set(), "third_person": set()}
        for timing in timings:
            episode_step = timing["episode_physics_step"]
            require(type(episode_step) is int and 0 <= episode_step <= report["steps"], "Invalid capture step")
            require(timing["physics_steps_added_by_capture"] == 0 and timing["capture_source"] == "fresh_replicator_graph",
                    "Capture advanced physics or lacks a fresh render")
            require(timing["dispatcher_compute_after"] > timing["dispatcher_compute_before"] >= after,
                    "Rendering dispatcher did not advance monotonically")
            after = timing["dispatcher_compute_after"]
            require(timing["simulation_physics_step"] - episode_step == base_step
                    and abs(timing["time_s"] - episode_step * report["physics_dt"]) < 1e-7
                    and abs(timing["simulation_time_s"] - timing["time_s"] - base_time) < 1e-5,
                    "Capture clock disagrees with dense physical history")
            captured[timing["camera"]].add(episode_step)
        case["timings"] = timings
        self.check(label + ": all_capture_clocks_and_freshness_valid", True, {"captures": len(timings)})
        expected = {0, report["steps"]}
        if not self.skip_video:
            stride = round(1 / (report["physics_dt"] * report["video"]["fps"]))
            expected.update(range(stride, report["steps"] + 1, stride))
        self.check(label + ": robot_and_third_person_capture_coverage",
                   all(expected <= values for values in captured.values()))

    def model(self, case):
        report, directory, label = case["report"], case["directory"], case["label"]
        compiled = read_json(directory / "inputs/instruction.json")
        self.check(label + ": same_raw_instruction_and_compiled_preference",
                   compiled["raw_instruction"] == report["raw_instruction"] == self.config["instruction"]
                   and compiled["personalized_instruction"] == report["instruction"]
                   and compiled["provenance"]["uses_reference_goals"] is False
                   and not any(name in report["instruction"] for name in self.paths.values()))
        calls = report["inference_calls"]
        require(calls, "No real model calls recorded; diagnostics do not qualify")
        count = len(calls)
        self.check(label + ": all_api_calls_accounted_for", report["inference_call_count"] == count
                   and sorted(p.name for p in (directory / "exchange").glob("inference_*"))
                   == [f"inference_{i:03d}" for i in range(count)])
        decisions, history, response_ids = [], [], []
        for index, call in enumerate(calls):
            prefix = f"{label}: decision_{index:03d}"
            obs = directory / "observations" / f"{index:03d}"
            exchange = directory / "exchange"
            api = exchange / f"inference_{index:03d}"
            request = read_json(api / "request.json")
            response = read_json(api / "response.json")
            delivered = read_json(exchange / f"response_{index:03d}.json")
            handoff = read_json(exchange / f"request_{index:03d}.json")
            require(call == delivered and delivered["status"] == "ok"
                    and handoff["request_id"] == delivered["request_id"], "Response/report/handoff mismatch")
            require(not call.get("diagnostic_only"), "Diagnostic pixels cannot qualify as model inference")
            require(request["model"] == response["model"] == call["model"] == MODEL,
                    "The saved request/response did not use gpt-6-astra")
            require(response["id"] == call["response_id"] and response["id"] not in response_ids,
                    "Missing, mismatched or reused provider response ID")
            response_ids.append(response["id"])
            require(call["usage"] == response.get("usage", {}) and call["api_attempts"] >= 1,
                    "Response usage or attempt telemetry mismatch")
            with np.load(obs / "sensors.npz", allow_pickle=False) as sensors:
                require(set(sensors.files) == {"rgb", "joint_names", "joint_positions_rad", "joint_velocities_rad_s", "time_s"},
                        "Unexpected sensor fields in the model handoff")
                rgb = sensors["rgb"].copy()
                names = sensors["joint_names"].tolist()
                q, qd = sensors["joint_positions_rad"][0].tolist(), sensors["joint_velocities_rad_s"][0].tolist()
                timestamp = float(sensors["time_s"][0])
            require(rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, "Invalid recorded RGB")
            height, width = rgb.shape[:2]
            require((width, height) == tuple(report["camera"]["robot_camera_resolution"]), "Model RGB dimensions changed")
            require(call["image_width"] == width and call["image_height"] == height, "Response image dimensions mismatch")
            calibration = read_json(obs / "camera.json")
            tick = calibration["episode_physics_step"]
            require(abs(timestamp - tick * report["physics_dt"]) < 1e-7
                    and abs(call["simulation_time_s"] - timestamp) < 1e-7,
                    "Model request time does not match physical observation")
            require(close(dict(zip(names, q)), case["trace"][tick]["robot_joint_positions_rad"], 1e-6)
                    and close(dict(zip(names, qd)), case["trace"][tick]["robot_joint_velocities_rad_s"], 1e-6),
                    "Model proprioception is not the measured trace at that step")
            require(any({k: v for k, v in timing.items() if k != "camera"}
                        == {k: v for k, v in calibration.items() if k in timing and k != "camera"}
                        and timing["camera"] == "head" for timing in case["timings"]),
                    "RGB-D observation has no matching fresh camera capture")
            require(calibration["depth_type"] == "distance_to_image_plane"
                    and calibration["depth_units"] == "meters", "Unsupported depth calibration convention")
            require(len(request["input"]) == 2 and request["input"][0] == {
                "role": "system", "content": [{"type": "input_text", "text": SYSTEM_PROMPT}]},
                "Unexpected system prompt or extra model input messages")
            user = request["input"][1]
            require(user["role"] == "user" and len(user["content"]) == 2, "Unexpected model user content")
            text, image = user["content"]
            require(set(text) == {"type", "text"} and text["type"] == "input_text"
                    and set(image) == {"type", "image_url", "detail"} and image["type"] == "input_image"
                    and image["detail"] == "high", "Unexpected model content fields")
            public = json.loads(text["text"])
            if history:
                require(handoff.get("previous_skill_status") == "executed", "Previous skill status was not execution-only")
                history[-1]["status"] = "executed"
            expected_public = prepare_skill_input(report["instruction"], {
                "joint_names": names, "joint_positions_rad": q, "joint_velocities_rad_s": qd},
                image_width=width, image_height=height, time_s=timestamp, previous_skills=history)
            require(public == expected_public, "Model input contains unmeasured, privileged or unexpected fields")
            prefix_url = "data:image/png;base64,"
            require(image["image_url"].startswith(prefix_url), "Model image is not embedded PNG evidence")
            submitted = base64.b64decode(image["image_url"][len(prefix_url):], validate=True)
            require(submitted == (api / "robot_camera.png").read_bytes()
                    and hashlib.sha256(submitted).hexdigest() == call["image_sha256"], "Submitted RGB bytes/hash mismatch")
            with Image.open(io.BytesIO(submitted)) as loaded:
                require(loaded.mode == "RGB" and pixel_equal(rgb, np.asarray(loaded)), "API image differs from captured sensors")
            require(pixel_equal(rgb, image_array(obs / "robot_camera.png")), "Observation PNG differs from sensors")
            action = parse_skill_response(response, width, height)
            require(action == call["action"], "Executed decision differs from the actual provider output")
            history.append({**action, "status": "issued"})
            history = history[-3:]
            depth = np.load(obs / "depth_m.npy", allow_pickle=False)
            require(depth.shape == (height, width), "Depth and submitted RGB are not registered dimensions")
            decisions.append({"index": index, "action": action, "public": public, "rgb": rgb,
                              "depth": depth, "calibration": calibration, "time_s": timestamp,
                              "joints": dict(zip(names, q)), "response_id": response["id"]})
            self.check(prefix + ": exact_api_image_state_and_response_verified", True,
                       {"response_id": response["id"], "skill": action["skill"], "target_pixel": action["target_pixel"]})
        case["decisions"] = decisions
        self.check(label + ": model_finishes_after_physical_skill", decisions[-1]["action"]["skill"] == "finish"
                   and all(d["action"]["skill"] == "press_pixel" for d in decisions[:-1])
                   and len(decisions) >= 2 and report["model_reported_done"] is True)
        initial_rgb = image_array(directory / "initial_robot_camera.png")
        initial_depth = np.load(directory / "initial_depth_m.npy", allow_pickle=False)
        difference = rgb_difference(initial_rgb, decisions[0]["rgb"])
        self.check(label + ": initial_geometry_matches_first_model_observation",
                   difference <= 2. and np.array_equal(initial_depth, decisions[0]["depth"], equal_nan=True)
                   and close(decisions[0]["calibration"]["camera_world_opencv"], case["initial_calibration"]["camera_world_opencv"]),
                   {"mean_absolute_rgb_difference_0_to_255": difference,
                    "note": "Repeated RTX renders allow mean RGB noise <= 2/255; depth and camera geometry must agree."})

    def robot_model(self):
        if self.kinematics is None:
            from tasks.stamp_press_operation._support.kinematics import Joint, USDJointKinematics, transform
            # Isaac's plain Python wrapper has numpy/scipy but does not expose
            # pxr until Kit starts. Read USD through the existing CPU-only USD
            # launcher, then construct the same numerical FK model here. This
            # also works when the chosen USD interpreter has no numpy package.
            source = '''
import json, sys
from pxr import Usd, UsdGeom, UsdPhysics
stage = Usd.Stage.Open(sys.argv[1])
if stage is None or stage.GetCompositionErrors():
    raise ValueError("Cannot compose the native task scene")
def pose(joint, end):
    p = getattr(joint, "GetLocalPos%dAttr" % end)().Get()
    q = getattr(joint, "GetLocalRot%dAttr" % end)().Get()
    return {"position": list(p) if p is not None else [0., 0., 0.],
            "quaternion": [q.GetReal(), *q.GetImaginary()] if q is not None else [1., 0., 0., 0.]}
root = "/World/Robot/pelvis"
matrix = UsdGeom.Xformable(stage.GetPrimAtPath(root)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
out = {"root_path": root, "root_pose": [[matrix[j][i] for j in range(4)] for i in range(4)], "joints": []}
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
    movable = prim.IsA(UsdPhysics.RevoluteJoint)
    if not movable and not prim.IsA(UsdPhysics.FixedJoint):
        continue
    joint = UsdPhysics.Joint(prim)
    parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
    if not parents or not children:
        continue
    moving = UsdPhysics.RevoluteJoint(prim) if movable else None
    out["joints"].append({"name": prim.GetName(), "parent": str(parents[0]), "child": str(children[0]),
        "parent_frame": pose(joint, 0), "child_frame": pose(joint, 1), "movable": movable,
        "axis": str(moving.GetAxisAttr().Get()) if movable else "X",
        "lower_deg": moving.GetLowerLimitAttr().Get() if movable else 0.,
        "upper_deg": moving.GetUpperLimitAttr().Get() if movable else 0.})
print(json.dumps(out))
'''
            extracted = subprocess.run(["bash", str(ROOT / "scripts/usd_python.sh"), "-c", source,
                                        str(TASK / "scenes/painter_speaker_volume_g1.usda")],
                                       capture_output=True, text=True, timeout=60)
            require(extracted.returncode == 0, "CPU USD reader failed: " + extracted.stderr[-1000:])
            data = json.loads(extracted.stdout)
            model = USDJointKinematics.__new__(USDJointKinematics)
            model.root_path, model.root_pose = data["root_path"], np.asarray(data["root_pose"])
            model.by_child, model.by_name = {}, {}
            for record in data["joints"]:
                parent, child = record["parent_frame"], record["child_frame"]
                joint = Joint(name=record["name"], parent=record["parent"], child=record["child"],
                              frame_parent=transform(parent["position"], parent["quaternion"]),
                              frame_child_inverse=np.linalg.inv(transform(child["position"], child["quaternion"])),
                              axis=np.eye(3)["XYZ".index(record["axis"])], lower=math.radians(record["lower_deg"]),
                              upper=math.radians(record["upper_deg"]), movable=record["movable"])
                model.by_child[joint.child], model.by_name[joint.name] = joint, joint
            self.kinematics = model
        return self.kinematics

    def controller(self, case):
        report, label, trace = case["report"], case["label"], case["trace"]
        presses = [d for d in case["decisions"] if d["action"]["skill"] == "press_pixel"]
        require(len(presses) == len(report["skills"]) and presses, "Physical skill/model press count mismatch")
        commands = [None] * len(trace)
        phases = [None] * len(trace)
        model = self.robot_model()
        last_end = 0
        for decision, skill in zip(presses, report["skills"]):
            require(skill["decision_index"] == decision["index"] and skill["model_action"] == decision["action"]
                    and abs(skill["time_s"] - decision["time_s"]) < 1e-8, "Skill was not selected by matching model response")
            prefix = f"{label}: skill_{decision['index']:03d}"
            pixel, camera = decision["action"]["target_pixel"], decision["calibration"]
            surface = estimate_surface(decision["depth"], pixel["x"], pixel["y"], camera["intrinsics"],
                                       np.asarray(camera["camera_world_opencv"]), patch_radius=report["surface_radius"])
            require(close(surface, skill["surface"]), "Saved RGB-D surface does not reproduce from model-selected pixel")
            metadata = skill["controller"]
            point, normal = np.asarray(surface["point_world_m"]), np.asarray(surface["inward_normal_world"])
            require(close(metadata["surface_point_world_m"], point.tolist())
                    and close(metadata["inward_normal_world"], normal.tolist())
                    and close(metadata["palm_rotation_world"], press_rotation(normal).tolist()),
                    "Controller changed model-selected RGB-D geometry")
            require(close(metadata["initial_measured_joint_positions_rad"], decision["joints"], 1e-8),
                    "Controller was not initialized from actual measured model-observation joints")
            require(metadata["robot_link"] == "/World/Robot/right_hand/right_hand_palm_link"
                    and metadata["tcp_local_m"] == [.175, 0., 0.]
                    and metadata["press_depth_m"] == report["press_depth_m"], "Undisclosed controller geometry change")
            work = decision["joints"].copy()
            offsets = {"approach": -metadata["approach_distance_m"], "press": metadata["press_depth_m"],
                       "retract": -metadata["retract_distance_m"]}
            require([w["phase"] for w in metadata["ik_waypoints"]] == list(offsets), "Missing or reordered IK waypoints")
            targets = {}
            for waypoint in metadata["ik_waypoints"]:
                target_point = point + normal * offsets[waypoint["phase"]]
                require(close(waypoint["requested_tcp_world_m"], target_point.tolist()), "IK target is not declared surface offset")
                solved = waypoint["solved_joint_targets_rad"]
                require(set(solved) == {"right_" + name + "_joint" for name in
                        ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")},
                        "Unexpected controlled joints")
                work.update(solved)
                actual = model.fk(work, metadata["robot_link"], local_point=metadata["tcp_local_m"])
                pose = model.fk(work, metadata["robot_link"])
                rotation = np.asarray(metadata["palm_rotation_world"])
                angle = math.acos(float(np.clip((np.trace(rotation @ pose[:3, :3].T) - 1) / 2, -1, 1)))
                require(np.linalg.norm(actual - target_point) <= .002 and angle <= .15
                        and close(actual.tolist(), waypoint["ik_tcp_world_m"], 1e-7), "Native joint FK does not reach reported RGB-D waypoint")
                require(all(model.by_name[name].lower - 1e-6 <= value <= model.by_name[name].upper + 1e-6
                            for name, value in solved.items()), "IK waypoint exceeds native joint limits")
                targets[waypoint["phase"]] = solved
            self.check(prefix + ": pixel_depth_offsets_and_native_joint_fk_reproduce", True,
                       {"pixel": pixel, "surface_point_world_m": point.tolist()})
            segments = metadata["trajectory_segments"]
            require([s["phase"] for s in segments] == ["approach", "press", "hold", "retract", "settle"],
                    "Unexpected trajectory phase sequence")
            require(metadata["replay_protocol"]["interpolation"] == "quintic_10t3_minus15t4_plus6t5"
                    and metadata["replay_protocol"]["sample_order"] == "increment_elapsed_then_sample"
                    and metadata["replay_protocol"]["carry_segment_overshoot"] is False
                    and metadata["replay_protocol"]["done"] == "next_call_after_final_segment",
                    "Unsupported controller replay protocol")
            start_tick = round(skill["time_s"] / report["physics_dt"])
            require(start_tick >= last_end, "Physical skills overlap")
            last = decision["joints"].copy()
            tick, executed = start_tick, []
            for index, segment in enumerate(segments):
                phase = segment["phase"]
                target = targets[{"hold": "press", "settle": "retract"}.get(phase, phase)]
                require(segment["index"] == index and segment["joint_targets_rad"] == target, "Trajectory targets differ from IK waypoints")
                largest = max(abs(target[name] - last[name]) for name in target)
                duration = max(segment["requested_duration_s"], 1.875 * largest / metadata["max_joint_speed_rad_s"])
                require(abs(duration - segment["duration_s"]) < 1e-9 and segment["dwell_s"] == 0.
                        and segment["holds_previous_target"] == (largest < 1e-12),
                        f"Recorded rate-limited duration/hold is incorrect for {phase}")
                require(segment["requested_duration_s"] == metadata["minimum_phase_durations_s"][phase], "Phase duration mismatch")
                beginning, elapsed, count = last.copy(), 0., 0
                while elapsed < duration + segment["dwell_s"]:
                    elapsed += report["physics_dt"]
                    count += 1
                    tick += 1
                    require(tick < len(trace), "Recorded episode ends before physical skill finishes")
                    t = min(1., elapsed / duration)
                    blend = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
                    last.update({name: beginning[name] + blend * (value - beginning[name]) for name, value in target.items()})
                    commands[tick], phases[tick] = last.copy(), phase
                executed.append({"index": index, "phase": phase, "steps": count, "elapsed_s": elapsed, "completed": True})
            tick += 1  # Native scheduler reports done on the call after the last segment.
            require(tick < len(trace), "Missing final controller completion tick")
            commands[tick], phases[tick] = last.copy(), "complete"
            require(abs(skill["completed_time_s"] - tick * report["physics_dt"]) < 1e-7
                    and metadata["control_calls"] == tick - start_tick
                    and metadata["constant_step_dt"] is True and metadata["step_dt_s"] == report["physics_dt"]
                    and close(metadata["executed_segments"], executed), "Controller execution timing does not replay")
            last_end = tick
            self.check(prefix + ": every_controller_segment_replayed", True,
                       {"control_calls": tick - start_tick, "completed_time_s": skill["completed_time_s"]})
        last = trace[0]["robot_joint_positions_rad"].copy()
        mismatches, phase_mismatches = [], []
        for tick, row in enumerate(trace[1:], 1):
            if commands[tick] is not None:
                last = commands[tick]
                if phases[tick] != row["phase"]:
                    phase_mismatches.append(tick)
            if not close(last, row["joint_targets_rad"], 1e-9):
                mismatches.append(tick)
        self.check(label + ": every_dense_joint_drive_target_reproduces", not mismatches and not phase_mismatches,
                   {"target_mismatch_rows": mismatches[:10], "phase_mismatch_rows": phase_mismatches[:10],
                    "commands_checked": len(trace) - 1})
        with np.load(case["directory"] / "robot_motion.npz", allow_pickle=False) as motion:
            names, times = motion["joint_names"].tolist(), motion["time_s"]
            q, commanded = motion["joint_positions_rad"], motion["commanded_joint_targets_rad"]
            stride = round(1 / (report["physics_dt"] * report["video"]["fps"]))
            expected_ticks = list(range(stride, report["steps"] + 1, stride))
            require(len(times) == len(expected_ticks) and q.shape == commanded.shape == (len(times), len(names)),
                    "Frame-rate motion evidence is incomplete")
            require(all(abs(float(t) - tick * report["physics_dt"]) < 1e-7
                        and close(q[i].tolist(), [trace[tick]["robot_joint_positions_rad"][name] for name in names], 1e-7)
                        and close(commanded[i].tolist(), [trace[tick]["joint_targets_rad"][name] for name in names], 1e-9)
                        for i, (t, tick) in enumerate(zip(times, expected_ticks))), "Motion NPZ differs from dense native history")
        self.check(label + ": saved_motion_matches_dense_native_history", True)

    def video(self, case):
        report, label, directory = case["report"], case["label"], case["directory"]
        video = report["video"]
        path = directory / f"task87_astra_{report['persona']}.mp4"
        require(path.is_file(), "Video is missing; use --skip-video only for an explicitly partial audit")
        self.check(label + ": video_file_matches_recorded_hash", digest(path) == video["sha256"])
        executable = self.ffmpeg or shutil.which("ffmpeg")
        if not executable and (ROOT / ".runtime/video_tools.json").is_file():
            executable = read_json(ROOT / ".runtime/video_tools.json").get("ffmpeg")
        require(executable and Path(executable).is_file(), "CPU ffmpeg not found; provide --ffmpeg")
        decoded = subprocess.run([str(executable), "-v", "error", "-nostdin", "-hwaccel", "none",
                                  "-threads", "2", "-i", str(path), "-map", "0:v:0", "-f", "framemd5", "-"],
                                 capture_output=True, text=True, timeout=120)
        require(decoded.returncode == 0, "Video does not completely decode: " + decoded.stderr[-1000:])
        dimensions = re.search(r"#dimensions\s+0:\s*(\d+)x(\d+)", decoded.stdout)
        timebase = re.search(r"#tb\s+0:\s*(\d+/\d+)", decoded.stdout)
        require(dimensions and timebase, "Decoded video metadata is incomplete")
        rows = [line.split(",") for line in decoded.stdout.splitlines() if line and not line.startswith("#")]
        width, height = map(int, dimensions.groups())
        base = float(Fraction(timebase.group(1)))
        duration = sum(int(row[3]) for row in rows) * base
        self.check(label + ": all_video_frames_decode_at_recorded_rate_and_size",
                   [width, height] == video["resolution"] == [1920, 1080]
                   and len(rows) == video["frame_count"]
                   and all(abs(int(row[2]) * base - index / video["fps"]) < 1e-6 for index, row in enumerate(rows))
                   and abs(duration - video["duration_s"]) < 1e-6
                   and abs(duration - report["steps"] * report["physics_dt"]) < 1e-6,
                   {"decoded_frames": len(rows), "duration_s": duration, "resolution": [width, height]})

    def pair(self):
        require(len(self.cases) == 2, "An A/B comparison requires exactly two runs")
        by_persona = {case["report"]["persona"]: case for case in self.cases}
        require(set(by_persona) == {"A", "B"}, "Provide one run for A and one for B")
        a, b = by_persona["A"], by_persona["B"]
        ra, rb = a["report"], b["report"]
        self.check("A/B: identical_initial_physical_state", ra["initial_state"] == rb["initial_state"]
                   and ra["initial_state_sha256"] == rb["initial_state_sha256"])
        self.check("A/B: identical_scene_sources_raw_instruction_and_controller_settings",
                   all(ra[key] == rb[key] for key in ("scene_sha256", "source_sha256", "raw_instruction", "physics_dt",
                                                      "steps", "press_depth_m", "surface_radius")))
        camera_keys = ("intrinsics", "camera_world_opencv", "depth_type", "depth_units", "native_link")
        self.check("A/B: identical_camera_geometry", all(close(a["initial_calibration"][key], b["initial_calibration"][key])
                   for key in camera_keys) and all(close(ra["camera"][key], rb["camera"][key])
                   for key in ("head", "third_person_eye", "third_person_target", "robot_camera_resolution")))
        pa, pb = a["decisions"][0]["public"].copy(), b["decisions"][0]["public"].copy()
        ia, ib = pa.pop("personalized_instruction"), pb.pop("personalized_instruction")
        self.check("A/B: initial_model_text_differs_only_in_preference", pa == pb and ia != ib
                   and "30 percent" in ia and "70 percent" in ib)
        rgb_a, rgb_b = a["decisions"][0]["rgb"], b["decisions"][0]["rgb"]
        mae = rgb_difference(rgb_a, rgb_b)
        self.check("A/B: visually_same_initial_scene", mae <= 2.,
                   {"exact_rgb_equal": pixel_equal(rgb_a, rgb_b), "mean_absolute_rgb_difference_0_to_255": mae})
        self.check("A/B: identical_initial_depth", np.array_equal(a["decisions"][0]["depth"], b["decisions"][0]["depth"], equal_nan=True))
        ids_a = {d["response_id"] for d in a["decisions"]}
        ids_b = {d["response_id"] for d in b["decisions"]}
        self.check("A/B: independent_provider_responses", not ids_a & ids_b)
        self.check("A/B: different_selected_pixels_and_physical_outcomes",
                   a["decisions"][0]["action"]["target_pixel"] != b["decisions"][0]["action"]["target_pixel"]
                   and a["evaluation"]["metrics"]["final_volume_percent"] == 30
                   and b["evaluation"]["metrics"]["final_volume_percent"] == 70
                   and a["evaluation"]["success"] and b["evaluation"]["success"]
                   and not a["opposite"]["success"] and not b["opposite"]["success"])

    def run(self):
        for index, directory in enumerate(self.directories):
            case = {"directory": directory, "label": f"run_{index}:{directory.name}"}
            self.section(case["label"] + ": report", lambda: case.update(report=read_json(directory / "report.json")))
            if "report" not in case:
                continue
            self.cases.append(case)
            for name, function in (("sources", self.sources), ("physics", self.physics), ("cameras", self.cameras),
                                   ("model", self.model), ("controller", self.controller)):
                self.section(case["label"] + ": " + name, lambda fn=function: fn(case))
            if not self.skip_video:
                self.section(case["label"] + ": video", lambda: self.video(case))
        if len(self.directories) > 1:
            self.section("A/B", self.pair)
        failed = [check for check in self.checks if not check["passed"]]
        return {"schema_version": 1, "validator": str(Path(__file__).relative_to(ROOT)),
                "validator_sha256": digest(Path(__file__)), "passed": not failed,
                "complete_ab_demo": not failed and len(self.cases) == 2 and not self.skip_video,
                "scope": "partial_without_video" if self.skip_video else "A/B_demo" if len(self.directories) == 2 else "single_run",
                "runs": [str(p) for p in self.directories], "passed_checks": len(self.checks) - len(failed),
                "failed_checks": len(failed), "failures": failed, "checks": self.checks}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="One saved run, or the final A and B directories")
    parser.add_argument("--skip-video", action="store_true", help="Partial physics/API audit; cannot qualify a complete demo")
    parser.add_argument("--ffmpeg", type=Path, help="CPU ffmpeg executable for complete video decoding")
    args = parser.parse_args(argv)
    if not 1 <= len(args.runs) <= 2:
        parser.error("Provide one or two run directories")
    result = Audit(args.runs, skip_video=args.skip_video, ffmpeg=args.ffmpeg).run()
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

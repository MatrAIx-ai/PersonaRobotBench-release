"""Measured G1 -> REAL_G1 -> named joint targets, with explicit fixed-base scope.

Wrist inputs use native USD FK in pelvis coordinates, row-major first two
rotation rows (the upstream XYZ_ROT6D convention). Training-frame equivalence
is unverified and must remain a reported calibration limitation. The decoded
arm/hand/waist joint channels drive the robot; auxiliary EEF, height and
navigation outputs are archived but are not sent to a locomotion controller.
"""

from pathlib import Path
import os
import math
import time
import uuid
import numpy as np

from persona_bridge.gr00t import Gr00tObservationAdapter, Gr00tPolicyAdapter
from persona_robot_bench.kinematics import KinematicModel, solve_ik
from persona_robot_bench.gr00t_n17.wire import atomic_json, file_sha256, pack_arrays, request, unpack_arrays

ARM = {
    side: [
        f"{side}_{j}_joint"
        for j in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    ]
    for side in ("left", "right")
}
HAND = {
    side: [
        f"{side}_hand_{j}_joint"
        for j in (
            "index_0",
            "index_1",
            "middle_0",
            "middle_1",
            "thumb_0",
            "thumb_1",
            "thumb_2",
        )
    ]
    for side in ("left", "right")
}
JOINT_GROUPS = {
    **{f"{s}_arm": ARM[s] for s in ARM},
    **{f"{s}_hand": HAND[s] for s in HAND},
    "waist": ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
}
AUXILIARY = {
    "left_wrist_eef_9d",
    "right_wrist_eef_9d",
    "base_height_command",
    "navigate_command",
}


def measured_joints(observation):
    robot = observation["robot"]
    names, values = (
        robot["joint_names"],
        np.asarray(robot["joint_positions_rad"], dtype=np.float64),
    )
    if (
        values.shape != (len(names),)
        or len(set(names)) != len(names)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Malformed measured joint state")
    return dict(zip(names, values.tolist()))


def tool_y_transform(degrees):
    if not math.isfinite(degrees):
        raise ValueError("Tool rotation must be finite")
    a = math.radians(degrees)
    transform = np.eye(4)
    transform[:3, :3] = [
        [math.cos(a), 0, math.sin(a)],
        [0, 1, 0],
        [-math.sin(a), 0, math.cos(a)],
    ]
    return transform


def wrist_state(model, observation, side, tool_y_deg=0.0):
    q = measured_joints(observation)
    required = model.chain(f"{side}_wrist_yaw_link")
    missing = [
        n for n in required if model.joints[n]["type"] == "revolute" and n not in q
    ]
    if missing:
        raise ValueError(f"Missing FK joints: {missing}")
    transform = model.fk(q, f"{side}_wrist_yaw_link") @ tool_y_transform(tool_y_deg)
    return np.concatenate([transform[:3, 3], transform[:2, :3].reshape(-1)]).astype(
        np.float32
    )


class RemotePolicy:
    def __init__(self, url, out, seed):
        self.url, self.out, self.seed = url.rstrip("/"), Path(out), int(seed)
        self.out.mkdir(parents=True, exist_ok=True)
        self.metadata = request(self.url + "/metadata")
        if (
            self.metadata["model_id"] != "nvidia/GR00T-N1.7-3B"
            or self.metadata["embodiment"] != "real_g1_relative_eef_relative_joints"
        ):
            raise ValueError("Unexpected model server")
        self.calls = 0
        atomic_json(self.out / "model_receipt.json", self.metadata)

    def get_modality_config(self):
        return self.metadata["modalities"]

    def get_action(self, observation):
        index = self.calls
        identity = uuid.uuid4().hex
        arrays = {
            f"{g}.{k}": a for g in ("video", "state") for k, a in observation[g].items()
        }
        language_key = self.metadata["modalities"]["language"]["modality_keys"][0]
        instruction = observation["language"][language_key][0][0]
        inference_seed = (self.seed + index) % (2**31)
        payload = {
            "request_id": identity,
            "instruction": instruction,
            "inference_seed": inference_seed,
            "arrays": pack_arrays(arrays),
        }
        # Raw measured inputs are evidence, never scorer/reference states.
        np.savez_compressed(self.out / f"sensors_{index:05d}.npz", **arrays)
        started = time.monotonic()
        reply = request(self.url + "/infer", payload)
        if reply["request_id"] != identity or reply["inference_seed"] != inference_seed:
            raise ValueError("Inference response identity mismatch")
        if (
            reply["model_revision"] != self.metadata["model_revision"]
            or reply["code_revision"] != self.metadata["code_revision"]
        ):
            raise ValueError("Model changed during episode")
        actions = unpack_arrays(reply.pop("actions"))
        np.savez_compressed(self.out / f"actions_{index:05d}.npz", **actions)
        atomic_json(
            self.out / f"inference_{index:05d}.json",
            {
                **reply,
                "instruction": instruction,
                "client_wall_s": time.monotonic() - started,
                "sensors_file": f"sensors_{index:05d}.npz",
                "actions_file": f"actions_{index:05d}.npz",
                "sensors_sha256": file_sha256(self.out / f"sensors_{index:05d}.npz"),
                "actions_sha256": file_sha256(self.out / f"actions_{index:05d}.npz"),
            },
        )
        self.calls += 1
        return actions, {
            "inference_wall_s": reply["inference_wall_s"],
            "request_id": identity,
        }


class JointDecoder:
    def __init__(
        self, model, names, *, action_mode="joint", tool_y_deg=0.0, execute_steps=8
    ):
        if action_mode not in ("joint", "eef_ik_position", "eef_ik_pose"):
            raise ValueError("Unknown action mode")
        self.model = model
        self.pose_weight = float(os.environ.get("PRB_GR00T_POSE_WEIGHT", "1.0"))
        if not math.isfinite(self.pose_weight) or not 0 <= self.pose_weight <= 1:
            raise ValueError("Pose/joint blend weight must be finite in [0,1]")
        self.action_mode = action_mode
        self.tool_inverse = np.linalg.inv(tool_y_transform(tool_y_deg))
        self.execute_steps = execute_steps
        self.ik_diagnostics = []
        self.names = tuple(n for group in JOINT_GROUPS.values() for n in group)
        if set(self.names) - set(names):
            raise ValueError("Robot lacks required arm/hand/waist joints")
        self.low, self.high = model.limits(self.names)
        self.clipped = 0

    def __call__(self, actions, observation):
        if set(actions) != set(JOINT_GROUPS) | AUXILIARY:
            raise ValueError("Action groups differ from REAL_G1 checkpoint")
        horizon = None
        for key, values in actions.items():
            value = np.asarray(values)
            if value.ndim != 3 or value.shape[0] != 1 or not np.isfinite(value).all():
                raise ValueError("Invalid action array " + key)
            if horizon is None:
                horizon = value.shape[1]
            if value.shape[1] != horizon:
                raise ValueError("Action horizons differ")
            if key in JOINT_GROUPS and value.shape[2] != len(JOINT_GROUPS[key]):
                raise ValueError("Joint channel dimensions differ: " + key)
        result = []
        next_q = None
        for i in range(horizon):
            # Official processor.decode_action has already undone relative
            # training targets. Do not add measured joint state a second time.
            raw = np.concatenate([actions[k][0, i] for k in JOINT_GROUPS])
            bounded = np.clip(raw, self.low, self.high)
            self.clipped += int(np.count_nonzero(raw != bounded))
            targets = dict(zip(self.names, bounded.tolist()))
            if self.action_mode != "joint" and i < self.execute_steps:
                desired = {}
                for side in ("left", "right"):
                    value = actions[f"{side}_wrist_eef_9d"][0, i]
                    row1 = value[3:6].astype(float)
                    row2 = value[6:9].astype(float)
                    row1 /= max(np.linalg.norm(row1), 1e-9)
                    row2 -= np.dot(row1, row2) * row1
                    row2 /= max(np.linalg.norm(row2), 1e-9)
                    tool = np.eye(4)
                    tool[:3, 3] = value[:3]
                    tool[:3, :3] = np.stack([row1, row2, np.cross(row1, row2)])
                    wrist = tool @ self.tool_inverse
                    desired[f"{side}_wrist_yaw_link"] = {
                        "position": wrist[:3, 3],
                        "rotation": wrist[:3, :3]
                        if self.action_mode == "eef_ik_pose"
                        else None,
                    }
                active = ARM["left"] + ARM["right"] + JOINT_GROUPS["waist"]
                seed_q = measured_joints(observation) if next_q is None else next_q
                next_q, info = solve_ik(
                    self.model,
                    desired,
                    seed_q,
                    active,
                    posture=targets,
                    iterations=25,
                    posture_weight=0.01,
                )
                targets.update({name: (1-self.pose_weight)*targets[name] + self.pose_weight*float(next_q[name]) for name in active})
                self.ik_diagnostics.append({"action_index": i, "residuals": info})
            result.append(targets)
        return result


class SensorPolicy:
    def __init__(
        self,
        context,
        *,
        url,
        out,
        seed,
        model_path=None,
        execute_steps=8,
        target_rate_rad_s=2.0,
        tool_y_deg=0.0,
        action_mode="joint",
    ):
        if not math.isfinite(target_rate_rad_s) or target_rate_rad_s <= 0:
            raise ValueError("Target slew rate must be finite and positive")
        if type(execute_steps) is not int or not 1 <= execute_steps <= 40:
            raise ValueError("execute_steps must be an integer in [1, 40]")
        budget_text = os.environ.get("PRB_GR00T_INFERENCE_BUDGET", "0")
        self.inference_budget = int(budget_text)
        if str(self.inference_budget) != budget_text or self.inference_budget < 0:
            raise ValueError("Inference budget must be an integer >=0;0 means unlimited")
        self.hold_command = {}
        self.budget_exhausted_at_s = None
        self.target_rate_rad_s = float(target_rate_rad_s)
        tool_y_transform(tool_y_deg)
        self.out = Path(out)
        self.remote = RemotePolicy(url, self.out / "inferences", seed)
        self.model = (
            KinematicModel.load()
            if model_path is None
            else KinematicModel.load(model_path)
        )
        mapping = dict(JOINT_GROUPS)
        for side in ARM:
            mapping[f"{side}_wrist_eef_9d"] = lambda obs, s=side: wrist_state(
                self.model, obs, s, tool_y_deg
            )
        self.decoder = JointDecoder(
            self.model,
            context.joint_names,
            action_mode=action_mode,
            tool_y_deg=tool_y_deg,
            execute_steps=execute_steps,
        )
        adapter = Gr00tObservationAdapter(
            self.remote,
            camera_map={"ego_view": "head"},
            state_map=mapping,
            sample_dt_s=1 / 30,
            state_dims=self.remote.metadata["state_dims"],
        )
        self.executor = Gr00tPolicyAdapter(
            self.remote,
            adapter,
            action_decoder=self.decoder,
            control_dt_s=1 / 30,
            execute_steps=execute_steps,
        )
        self.executor.set_instruction(
            {
                "schema_version": "1.0",
                "status": "ready",
                "raw_instruction": context.instruction,
                "personalized_instruction": context.instruction,
            }
        )
        self.previous = None
        self.slew_limited = 0
        atomic_json(
            self.out / "adapter.json",
            {
                "scope": "zero-shot fixed-base arm/hand/waist joint policy",
                "sample_rate_hz": 30,
                "control_rate_hz": 30,
                "execute_steps": execute_steps,
                "video_delta_indices": [-20, 0],
                "history_padding": False,
                "wrist_source": "measured joints -> native USD kinematics -> wrist_yaw_link, pelvis frame",
                "rotation_convention": "first two rotation rows, XYZ_ROT6D",
                "joint_groups": JOINT_GROUPS,
                "position_target_slew_limit_rad_s": self.target_rate_rad_s,
                "decoded_absolute_joint_targets": True,
                "action_mode": action_mode,
                "pose_joint_blend_weight": self.decoder.pose_weight,
                "inference_budget_chunks": self.inference_budget,
                "budget_scope": "0=unlimited; after complete model chunks, retain last applied targets while original physics continues",
                "blend_scope": "Fixed convex combination of this model's decoded absolute joints and native-FK EEF IK targets for arms/waist. Hands unchanged. No authored goal trajectory or task/score feedback.",
                "wrist_tool_y_deg": tool_y_deg,
                "tool_frame_status": "Unverified exploratory hypothesis; not a calibrated training-frame transform",
                "auxiliary_outputs_archived_without_execution": sorted(AUXILIARY),
                "root_anchor": "retained",
                "legs": "held at native reset targets",
                "calibration_limitations": [
                    "training wrist reference-frame equivalence unverified",
                    "head camera uses approximate extrinsics, not training calibration",
                ],
                "task_native_scorer": "unchanged",
                "scripted_or_source_motion_fallback": False,
            },
        )

    def step(self, observation, dt):
        if (self.inference_budget and self.remote.calls >= self.inference_budget
                and not self.executor._queue
                and self.executor._time_s >= self.executor._next_action_s - self.executor.observations.tolerance_s):
            if self.budget_exhausted_at_s is None:
                self.budget_exhausted_at_s = self.executor._time_s
                atomic_json(self.out / "inference_budget.json", {
                    "budget_chunks": self.inference_budget,
                    "model_inferences": self.remote.calls,
                    "complete_chunks_exhausted_at_s": self.budget_exhausted_at_s,
                    "held_last_applied_targets_rad": dict(self.hold_command),
                    "scope": "Predeclared whole-model-chunk budget; hold last already applied target while full native physics/score recording continues. No score/contact feedback or authored retreat.",
                })
            return {"joint_targets_rad": dict(self.hold_command), "done": False}
        if self.previous is None:
            self.previous = measured_joints(observation)
        command = self.executor.step(observation, dt)
        result = {}
        for name, target in command.get("joint_targets_rad", {}).items():
            previous = self.previous[name]
            value = float(
                np.clip(
                    target,
                    previous - self.target_rate_rad_s * dt,
                    previous + self.target_rate_rad_s * dt,
                )
            )
            self.slew_limited += int(value != target)
            result[name] = value
            self.previous[name] = value
        self.hold_command = dict(result)
        return {"joint_targets_rad": result, "done": False}


def create_policy(context):
    return SensorPolicy(
        context,
        url=os.environ.get("PRB_GR00T_URL", "http://127.0.0.1:5578"),
        out=os.environ["PRB_GR00T_EPISODE_DIR"],
        seed=int(os.environ.get("PRB_GR00T_SEED", 100)),
    )

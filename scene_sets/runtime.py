"""One native task episode in a shared scene, using one physical G1.

Only the six audited rigid-object cafe tasks are supported. The host opens the
shared stage, selects the station and moves the fixed robot mount before physics
initialization. This adapter never relocates the robot during an episode.

The original evaluators see measured poses converted back to their authored
frame. They remain final-state evaluators; success does not certify a grasp,
human hand contact, navigation, or a complete restaurant service workflow.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
from numbers import Real
import re

from .transforms import StationFrame, station_prim_path


SUPPORTED_TASKS = {
    "coffee_station": 5,
    "tea_service": 79,
    "glass_organization": 2,
    "serving_tray_loading": 26,
    "mug_handover": 11,
    "dining_table": 9,
}


class NativeStation:
    """CPU-side task binding and coordinate conversion; no reference placements."""

    def __init__(self, station):
        self.station = copy.deepcopy(station)
        self.folder = station["folder"]
        self.task_id = station["task_id"]
        if type(self.task_id) is not int or SUPPORTED_TASKS.get(self.folder) != self.task_id:
            raise ValueError("Station must bind one of the six audited cafe task IDs and folders")
        self.station_id = station["id"]
        if not isinstance(self.station_id, str) or not self.station_id:
            raise ValueError("Station id must be nonempty")
        self.prim_path = station["prim_path"]
        station_prim_path("/World/Objects", self.prim_path)
        self.frame = StationFrame(tuple(station["translation_m"]), station.get("yaw_degrees", 0.))
        # Qualified imports allow several tasks in one process without replacing
        # the global bare task_logic module used by older standalone runners.
        self.logic = importlib.import_module(f"tasks.{self.folder}.task_logic")
        self.config = self.logic.CONFIG
        if self.config["task_id"] != self.task_id:
            raise ValueError("Station task ID differs from the source task configuration")
        if self.config.get("fixtures") or any(c.get("fold_joints") for c in self.config["objects"].values()):
            raise ValueError("This adapter does not implement articulated task fixtures")
        self.dt = float(self.config["physics_dt"])

    def object_prim_path(self, name):
        return station_prim_path(self.config["objects"][name]["prim_path"], self.prim_path)

    def initial_world_state(self):
        return self.frame.to_world_state(self.logic.initial_state())

    def evaluate_world_state(self, state, persona):
        """CPU diagnostic, also used by score after reading live PhysX poses."""
        return self.logic.evaluate(self.frame.to_local_state(state), persona)

    def compiled_instruction(self, persona, instruction_file=None):
        """Use the public bridge, or validate a caller's compiled MatrAIx input.

        The automatic option exports an authored benchmark persona baseline. It
        is labelled as such and is not claimed to be inferred from human sensors.
        """
        from persona_bridge.runtime import CompiledInstruction, load_compiled_instruction
        if instruction_file is not None:
            return load_compiled_instruction(
                instruction_file, task_id=self.task_id, folder=self.folder, persona=persona,
                config_instruction=self.config["instruction"],
            )
        from persona_bridge.catalog import export_case
        from persona_bridge.instructions import personalize_instruction
        payload = personalize_instruction(self.config["instruction"], export_case(self.task_id, persona), task=self.task_id)
        binding = payload.get("evaluation_binding", {})
        if (payload.get("status") != "ready" or binding.get("compatibility") != "matched_legacy_case"
                or binding.get("task_id") != self.task_id or binding.get("case_id") != persona):
            raise ValueError("Authored persona could not be compiled and bound to its native task")
        content = json.dumps(payload, sort_keys=True, allow_nan=False, ensure_ascii=False).encode("utf-8")
        return CompiledInstruction(payload, f"builtin:task-{self.task_id}/persona-{persona}",
                                   hashlib.sha256(content).hexdigest(), self.config["instruction"])


class SceneSetTask:
    """Isaac adapter; camera ownership and physics stepping remain with the host."""

    def __init__(self, station, persona="A", *, robot_prim="/World/Robot", compiled=None):
        self.native = NativeStation(station)
        self.config = self.native.config
        self.dt = self.native.dt
        self.persona = persona
        self.native.logic.make_observation(self.native.logic.initial_state(), persona)
        self._automatic_instruction = compiled is None
        self.compiled = compiled or self.native.compiled_instruction(persona)
        self._validate_instruction(persona)
        # Import only after SimulationApp has initialized Isaac extensions.
        import numpy as np
        from isaacsim.core.experimental.prims import Articulation, RigidPrim, XformPrim
        self._np = np
        self.robot = Articulation(robot_prim)
        self.objects = {
            name: (RigidPrim if cfg["movable"] else XformPrim)(
                self.native.object_prim_path(name), reset_xform_op_properties=True,
            )
            for name, cfg in self.config["objects"].items()
        }

    def _validate_instruction(self, persona):
        binding = self.compiled.payload.get("evaluation_binding", {})
        if (binding.get("compatibility") != "matched_legacy_case"
                or binding.get("task_id") != self.native.task_id or binding.get("case_id") != persona):
            raise ValueError("Compiled instruction must match the selected station and persona")

    def _array(self, value):
        return value.numpy() if hasattr(value, "numpy") else self._np.asarray(value)

    def object_state(self, world=False):
        state = {}
        for name, prim in self.objects.items():
            positions, orientations = prim.get_world_poses()
            state[name] = {"position": self._array(positions)[0].tolist(),
                           "orientation_wxyz": self._array(orientations)[0].tolist()}
        return state if world else self.native.frame.to_local_state(state)

    def reset(self, persona=None, reset_objects=True):
        selected = self.persona if persona is None else persona
        self.native.logic.make_observation(self.native.logic.initial_state(), selected)
        if selected != self.persona and self._automatic_instruction:
            self.compiled = self.native.compiled_instruction(selected)
        self._validate_instruction(selected)
        self.persona = selected
        if reset_objects:
            for name, pose in self.native.initial_world_state().items():
                prim = self.objects[name]
                prim.set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
                if self.config["objects"][name]["movable"]:
                    prim.set_velocities(linear_velocities=[[0., 0., 0.]], angular_velocities=[[0., 0., 0.]])
        home = self.native.logic.read_config("robot.json")["home_joint_positions_rad"]
        names = list(self.robot.dof_names)
        values = self._np.zeros((1, len(names)), dtype=self._np.float32)
        for index, name in enumerate(names):
            for pattern, target in home.items():
                if re.fullmatch(pattern, name):
                    values[0, index] = target
        self.robot.set_dof_positions(values)
        self.robot.set_dof_velocities(self._np.zeros_like(values))
        self.robot.set_dof_position_targets(values)

    def observations(self, cameras=None, camera_metadata=None, time_s=0.):
        """Host diagnostics include measured object poses; never pass to a policy."""
        result = self.native.logic.make_observation(self.object_state(), self.persona)
        result["robot"] = {
            "joint_names": list(self.robot.dof_names),
            "joint_positions_rad": self._array(self.robot.get_dof_positions())[0].tolist(),
            "joint_velocities_rad_s": self._array(self.robot.get_dof_velocities())[0].tolist(),
        }
        result["time_s"] = time_s
        if cameras is not None:
            result["cameras"] = cameras
            result["camera_metadata"] = camera_metadata or {}
        return result

    def public_observation(self, cameras, camera_metadata=None, time_s=0.):
        from persona_bridge.runtime import build_public_observation
        return build_public_observation(
            self.observations(cameras, camera_metadata, time_s), self.compiled,
            time_s=time_s, camera_names=tuple(cameras),
        )

    def public_context(self):
        from persona_bridge.runtime import PublicPolicyContext
        return PublicPolicyContext(self.native.task_id, self.native.folder,
                                   self.compiled.instruction, tuple(self.robot.dof_names), self.dt)

    def create_policy(self, factory_path):
        from persona_bridge.runtime import create_public_policy
        if not isinstance(factory_path, str) or factory_path.count(":") != 1 or not all(factory_path.split(":")):
            raise ValueError("Policy must use module:factory")
        module, factory = factory_path.split(":")
        return create_public_policy(getattr(importlib.import_module(module), factory), self.public_context())

    def apply_joint_targets(self, targets):
        if not isinstance(targets, dict) or any(not isinstance(name, str) for name in targets):
            raise ValueError("Joint targets must be a named mapping")
        names = list(self.robot.dof_names)
        unknown = set(targets) - set(names)
        if unknown:
            raise ValueError("Unknown robot joints: " + str(sorted(unknown)))
        if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
               for value in targets.values()):
            raise ValueError("Joint targets must be finite numbers")
        if targets:
            self.robot.set_dof_position_targets(
                [list(targets.values())], dof_indices=[names.index(name) for name in targets],
            )

    def score(self):
        state = self.object_state()
        result = self.native.logic.evaluate(state, self.persona)
        stationary = True
        speeds = {}
        for name, prim in self.objects.items():
            if not self.config["objects"][name]["movable"]:
                continue
            linear, angular = prim.get_velocities()
            speed = float(self._np.linalg.norm(self._array(linear)[0]))
            angular_speed = float(self._np.linalg.norm(self._array(angular)[0]))
            speeds[name] = {"linear_m_s": speed if math.isfinite(speed) else None,
                            "angular_rad_s": angular_speed if math.isfinite(angular_speed) else None}
            stationary &= math.isfinite(speed) and math.isfinite(angular_speed) and speed < .015 and angular_speed < .1
        result["checks"]["objects_stationary"] = stationary
        result["success"] = bool(result["success"] and stationary)
        result["final_object_state"] = state
        result["measured_object_speeds"] = speeds
        if "evaluation_scope" in result:
            result["native_evaluation_scope"] = result["evaluation_scope"]
        result["evaluation_scope"] = "native_final_state_and_stationarity"
        result["scene_set"] = {
            "station_id": self.native.station_id, "task_id": self.native.task_id,
            "folder": self.native.folder, "score_frame": "original task coordinates",
            "translation_m": list(self.native.frame.translation_m), "yaw_degrees": self.native.frame.yaw_degrees,
            "evaluation_scope": "Native final-state evaluator plus measured object stationarity; no grasp or navigation proof.",
        }
        return result

    def close(self):
        """Release this episode's views before the host reopens or closes the stage."""
        self.objects.clear()
        self.robot = None

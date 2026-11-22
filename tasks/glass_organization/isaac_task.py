"""Isaac Sim adapter for exact-state observations, joint actions, reset, and scoring."""
import math
import re
import numpy as np
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from task_logic import CONFIG, initial_state, make_observation, evaluate, read_config


def as_numpy(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


class PersonalizedTask:
    def __init__(self, persona="A"):
        make_observation(initial_state(), persona)
        self.persona = persona
        self.robot = Articulation("/World/Robot")
        self.objects = {
            name: RigidPrim(cfg["prim_path"], reset_xform_op_properties=True)
            for name, cfg in CONFIG["objects"].items()
        }

    def object_state(self):
        state = {}
        for name, prim in self.objects.items():
            position, orientation = prim.get_world_poses()
            state[name] = {
                "position": as_numpy(position)[0].tolist(),
                "orientation_wxyz": as_numpy(orientation)[0].tolist(),
            }
        return state

    def observations(self):
        obs = make_observation(self.object_state(), self.persona)
        obs["robot"] = {
            "joint_names": list(self.robot.dof_names),
            "joint_positions_rad": as_numpy(self.robot.get_dof_positions())[0].tolist(),
            "joint_velocities_rad_s": as_numpy(self.robot.get_dof_velocities())[0].tolist(),
        }
        return obs

    def reset(self, persona=None, reset_objects=True):
        if persona is not None:
            make_observation(initial_state(), persona)
            self.persona = persona
        if reset_objects:
            for name, pose in initial_state().items():
                prim = self.objects[name]
                prim.set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
                prim.set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
        home = read_config("robot.json")["home_joint_positions_rad"]
        values = np.zeros((1, len(self.robot.dof_names)), dtype=np.float32)
        for i, name in enumerate(self.robot.dof_names):
            for pattern, target in home.items():
                if re.fullmatch(pattern, name):
                    values[0, i] = target
        self.robot.set_dof_positions(values)
        self.robot.set_dof_velocities(np.zeros_like(values))
        self.robot.set_dof_position_targets(values)

    def apply_joint_targets(self, targets):
        names = list(self.robot.dof_names)
        unknown = set(targets) - set(names)
        if unknown:
            raise ValueError("Unknown robot joints: " + str(sorted(unknown)))
        if not all(math.isfinite(float(value)) for value in targets.values()):
            raise ValueError("Joint targets must be finite")
        if targets:
            self.robot.set_dof_position_targets(
                [list(targets.values())], dof_indices=[names.index(name) for name in targets]
            )

    def score(self):
        state = self.object_state()
        result = evaluate(state, self.persona)
        stationary = True
        for prim in self.objects.values():
            linear, angular = prim.get_velocities()
            stationary &= bool(
                np.linalg.norm(as_numpy(linear)[0]) < 0.015
                and np.linalg.norm(as_numpy(angular)[0]) < 0.1
            )
        result["checks"]["objects_stationary"] = stationary
        result["success"] &= stationary
        result["final_object_state"] = state
        return result

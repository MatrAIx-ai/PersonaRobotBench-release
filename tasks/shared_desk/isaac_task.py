"""Task adapter for Isaac Sim 6.0 Core Experimental API.

Import after SimulationApp starts. Policy observations contain persona preferences,
not reference goal poses. This adapter does not implement a grasping policy.
"""
import math
import re
import numpy as np
from isaacsim.core.experimental.prims import Articulation, RigidPrim, XformPrim
from task_logic import CONFIG, initial_state, make_observation, evaluate, read_config

def as_numpy(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)

class SharedDeskTask:
    def __init__(self, persona="A", robot_path="/World/Robot"):
        self.persona = persona
        make_observation(initial_state(), persona)  # Validate persona immediately.
        self.objects = {name: (RigidPrim if cfg["movable"] else XformPrim)(cfg["prim_path"], reset_xform_op_properties=True)
                        for name, cfg in CONFIG["objects"].items()}
        self.robot = Articulation(robot_path)

    def object_state(self):
        state = {}
        for name, prim in self.objects.items():
            p, q = prim.get_world_poses()
            state[name] = {"position": as_numpy(p)[0].tolist(), "orientation_wxyz": as_numpy(q)[0].tolist()}
        return state

    def observations(self):
        obs = make_observation(self.object_state(), self.persona)
        obs["robot"] = {"joint_names": list(self.robot.dof_names),
                        "joint_positions_rad": as_numpy(self.robot.get_dof_positions())[0].tolist()}
        return obs

    def reset(self, persona=None):
        """Same poses, velocities and robot home for either persona."""
        if persona is not None:
            make_observation(initial_state(), persona)
            self.persona = persona
        for name, pose in initial_state().items():
            self.objects[name].set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
            if CONFIG["objects"][name]["movable"]:
                self.objects[name].set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
        home = read_config("robot.json")["home_joint_positions_rad"]
        positions = np.zeros((1, len(self.robot.dof_names)), dtype=np.float32)
        for i, name in enumerate(self.robot.dof_names):
            for pattern, target in home.items():
                if re.fullmatch(pattern, name):
                    positions[0, i] = target
        self.robot.set_dof_positions(positions)
        self.robot.set_dof_velocities(np.zeros_like(positions))
        self.robot.set_dof_position_targets(positions)

    def apply_joint_targets(self, targets):
        """Name-indexed position targets in radians; PhysX drives perform the motion."""
        names = list(self.robot.dof_names)
        unknown = set(targets)-set(names)
        if unknown:
            raise ValueError(f"Unknown robot joints: {sorted(unknown)}")
        if not all(math.isfinite(float(v)) for v in targets.values()):
            raise ValueError("Joint targets must be finite")
        if targets:
            indices = [names.index(name) for name in targets]
            self.robot.set_dof_position_targets([list(targets.values())], dof_indices=indices)

    def score(self):
        result = evaluate(self.object_state(), self.persona)
        stationary = True
        for name in ("mouse", "notebook", "mug"):
            linear, angular = self.objects[name].get_velocities()
            stationary &= bool(np.linalg.norm(as_numpy(linear)[0]) < 0.015
                               and np.linalg.norm(as_numpy(angular)[0]) < 0.1)
        result["checks"]["objects_stationary"] = stationary
        result["success"] &= stationary
        return result

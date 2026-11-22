"""Isaac Sim recorder for tasks 88-92: actual simulator state each physics step, no injected evidence.

The runner calls ``record_step(dt)`` after every physics step. Samples (at the task's
``trajectory.record_hz``) hold every object pose, every fixture joint value, the pelvis pose
and both palm poses, read from the simulator. ``score()`` evaluates the final state together
with this trajectory (``scripts/process_task_logic.py``).
"""
import copy
import math
from isaacsim.core.experimental.prims import RigidPrim
from scripts.task_kit_isaac import PersonalizedTask, read_pose

PALMS = {side: f"/World/Robot/{side}_hand/{side}_hand_palm_link" for side in ("left", "right")}


class ProcessTask(PersonalizedTask):
    def __init__(self, root, persona="A", logic=None):
        super().__init__(root, persona)
        if logic is not None:
            self.logic = logic
        self.base = RigidPrim("/World/Robot/pelvis")
        self.palms = {side: RigidPrim(path) for side, path in PALMS.items()}
        self.period = 1.0/float(self.logic.limits["record_hz"])
        self.trace, self.elapsed = [], 0.0

    def reset(self, persona=None, reset_objects=True):
        super().reset(persona, reset_objects)
        self.trace, self.elapsed = [], 0.0

    def record_step(self, dt):
        dt = float(dt)
        if not math.isfinite(dt) or dt < 0 or (dt == 0 and self.trace):
            raise ValueError("Invalid elapsed simulation time")
        self.elapsed += dt
        if self.trace and self.elapsed-self.trace[-1]["time_s"] < self.period-1e-9:
            return
        state = PersonalizedTask.object_state(self)
        base_p, base_q = read_pose(self.base)
        palms = {side: dict(zip(("position", "orientation_wxyz"), read_pose(prim))) for side, prim in self.palms.items()}
        self.trace.append({"time_s": self.elapsed,
                           "objects": {n: {"position": state[n]["position"], "orientation_wxyz": state[n]["orientation_wxyz"]}
                                       for n in self.config["objects"]},
                           "fixtures": {n: state[n]["joint_position"] for n in self.config.get("fixtures", {})},
                           "base": {"position": base_p, "orientation_wxyz": base_q}, "palms": palms})

    def object_state(self):
        state = PersonalizedTask.object_state(self)
        state["_trajectory"] = copy.deepcopy(self.trace)
        return state

    def observations(self):
        result = super().observations()
        result["objects"] = {k: v for k, v in result["objects"].items() if not k.startswith("_")}
        result["trajectory_samples"] = len(self.trace)
        return result

    def score(self):
        result = super().score()
        result["final_object_state"] = {k: v for k, v in result["final_object_state"].items() if not k.startswith("_")}
        result["trajectory_samples"] = len(self.trace)
        result["trajectory"] = copy.deepcopy(self.trace)
        return result

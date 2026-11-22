"""A reference G1 policy that presses one preference-selected speaker button.

Only robot joint-position drive targets leave this controller. Button travel,
speaker poses, contact and volume are never set by the policy. Native fingertips
provide the contact surface; CONTACT_POINT is only a point in the IK model.
"""
import numpy as np

from stamp_press_operation._support.kinematics import USDJointKinematics
from stamp_press_operation._support.motion import arm_joint_names, read_joint_positions

CONTACT_POINT = (.175, 0., 0.)
CONTACT_ROTATION = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


class SpeakerPolicy:
    def __init__(self, task, wrong_button=False):
        self.task = task
        profile = task.personas[task.persona]
        initial_volume = task.config["initial_volume_percent"]
        desired_volume = profile["target_volume_percent"]
        if abs(desired_volume - initial_volume) != task.config["step_percent"]:
            raise ValueError("This baseline expects a one-button-step volume preference")
        selected = "volume_down" if desired_volume < initial_volume else "volume_up"
        if wrong_button:
            selected = "volume_up" if selected == "volume_down" else "volume_down"
        self.control = next(c for c in task.config["controls"] if c["name"] == selected)
        self.selection = {"initial_volume_percent": initial_volume,
                          "preferred_volume_percent": desired_volume,
                          "selected_button": selected, "negative_control": wrong_button}
        self.kinematics = USDJointKinematics(task.stage)
        self.targets = read_joint_positions(task.robot)
        self.side = "left" if self.control["position"][0] < -.04 else "right"
        self.link = f"/World/Robot/{self.side}_hand/{self.side}_hand_palm_link"
        self.ik_reports, self.phase_history = [], []
        self.elapsed, self.done, self.time_s = 0., False, 0.
        self._move("approach", -.025, 1.5)

    def _phase(self, name):
        self.phase, self.elapsed = name, 0.
        self.phase_history.append({"phase": name, "time_s": self.time_s,
                                   "button": self.control["name"]})

    def _move(self, phase, advance, duration):
        point = np.array(self.control["position"], dtype=float)
        point[1] += advance - self.control["cap_depth"] / 2
        target, metadata = self.kinematics.solve(
            self.link, point, self.targets, arm_joint_names(self.side),
            local_point=CONTACT_POINT, target_rotation=CONTACT_ROTATION,
            position_tolerance=.002,
            joint_bounds={f"{self.side}_shoulder_roll_joint": (-2.2, -.20) if self.side == "right" else (.20, 2.2),
                          f"{self.side}_wrist_yaw_joint": (-1.50, 1.50)})
        maximum_delta = max(abs(target[n] - self.targets[n]) for n in target)
        self.motion = {"start": {n: self.targets[n] for n in target}, "target": target,
                       "duration": max(duration, 1.875 * maximum_delta / 1.2)}
        self.ik_reports.append({"phase": phase, "button": self.control["name"],
                                "target_point_m": point.tolist(), **metadata})
        self._phase(phase)

    def step(self, observation, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        self.time_s = observation["time_s"]
        if self.done:
            return {"joint_targets_rad": dict(self.targets), "done": True, "phase": "complete"}
        self.elapsed += dt
        phase = self.phase
        if phase in ("approach", "press", "retract"):
            motion = self.motion
            fraction = min(1., self.elapsed / motion["duration"])
            blend = 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5
            self.targets.update({name: motion["start"][name] + blend * (value - motion["start"][name])
                                 for name, value in motion["target"].items()})
            if fraction >= 1.:
                if phase == "approach":
                    self._move("press", .0145, .45)
                elif phase == "press":
                    self._phase("hold")
                else:
                    self._phase("settle")
        elif phase == "hold" and self.elapsed >= .15:
            self._move("retract", -.040, .5)
        elif phase == "settle" and self.elapsed >= .6:
            self.done = True
            self._phase("complete")
        return {"joint_targets_rad": dict(self.targets), "phase": phase, "done": self.done}


def create_policy(task):
    return SpeakerPolicy(task)


def create_wrong_button_policy(task):
    """Negative control: perform the other user's physical action."""
    return SpeakerPolicy(task, wrong_button=True)

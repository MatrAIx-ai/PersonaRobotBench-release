"""Reference G1 controller for the three contributed physical push tasks.

The controller only returns joint drive targets. All fixture state and readiness
are observations. Its contact point is a numerical point between the native
index/middle fingertips; there is no proxy collision geometry or attachment.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation

from .motion import arm_joint_names, read_joint_positions

CONTACT_POINT = (.175, 0., 0.)
CONTACT_ROTATION = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


class PushController:
    @classmethod
    def build(cls, robot, kinematics, config, persona):
        return cls(robot, kinematics, config, persona)

    def __init__(self, robot, kinematics, config, persona):
        if persona not in ("A", "B"):
            raise ValueError("persona must be A or B")
        self.robot, self.kinematics, self.config, self.persona = robot, kinematics, config, persona
        self.task = config["scene_name"]
        self.controls = list(config["controls"])
        if self.task == "guided_tile_assistance" and persona == "A":
            self.controls = self.controls[:1]
        self.targets = read_joint_positions(robot)
        self.phase = "initialize"
        self.control_index = 0
        self.elapsed = 0.
        self.band_time = 0.
        self.ik_reports = []
        self.phase_history = []
        self._motion = None
        self.last_observation = None
        self.done = False
        self._start_control()

    @property
    def control(self):
        return self.controls[self.control_index]

    def _point(self, advance):
        control = self.control
        x, y, z = control["position"]
        depth = control.get("cap_depth", control.get("cap_size", [0., .018, 0.])[1])
        return np.array([x, y - depth / 2 + advance, z], dtype=float)

    def _change_phase(self, phase):
        self.phase = phase
        self.elapsed = 0.
        self.phase_history.append({"phase": phase, "control": self.control["name"],
                                   "time_s": None if self.last_observation is None else self.last_observation.get("time_s")})

    def _start_motion(self, phase, advance, duration, point_override=None):
        side = "left" if self.control["position"][0] < -.04 else "right"
        link = f"/World/Robot/{side}_hand/{side}_hand_palm_link"
        point = self._point(advance) if point_override is None else np.asarray(point_override, dtype=float)
        names = arm_joint_names(side)
        bounds = None
        rotation = CONTACT_ROTATION
        if self.task == "guided_tile_assistance":
            # Keep the upper arm outside the torso and avoid the native wrist
            # collision at the yaw end stop. An inward 15-degree hand angle
            # makes the leftmost reach feasible without that end-stop posture.
            bounds = {f"{side}_shoulder_roll_joint": (-2.2, -.20) if side == "right" else (.20, 2.2),
                      f"{side}_wrist_yaw_joint": (-1.50, 1.50)}
            if self.control["position"][0] < .1 and phase not in ("clearance", "elevate"):
                rotation = Rotation.from_euler("z", 105., degrees=True).as_matrix()
            start_pose = self.kinematics.fk(self.targets, link)
            start_point = (start_pose @ np.r_[CONTACT_POINT, 1.])[:3]
            relative_rotation = Rotation.from_matrix(rotation @ start_pose[:3, :3].T).as_rotvec()
            count = max(1, int(math.ceil(np.linalg.norm(point-start_point) / .008)),
                        int(math.ceil(np.linalg.norm(relative_rotation) / .035)))
            q_knots = [{name: self.targets[name] for name in names}]
            work = dict(self.targets)
            knot_reports = []
            for fraction in np.linspace(0., 1., count + 1)[1:]:
                knot_point = start_point + fraction * (point-start_point)
                knot_rotation = Rotation.from_rotvec(fraction * relative_rotation).as_matrix() @ start_pose[:3, :3]
                target, metadata = self.kinematics.solve(
                    link, knot_point, work, names, local_point=CONTACT_POINT,
                    target_rotation=knot_rotation, position_tolerance=.002, joint_bounds=bounds)
                work.update(target)
                q_knots.append(target)
                knot_reports.append(metadata)
            # Weight the path by maximum joint travel in each small interval.
            # This bounds all commanded joint speeds even on a curved IK path.
            weights = [max(abs(q_knots[i+1][name]-q_knots[i][name]) for name in names)
                       for i in range(len(q_knots)-1)]
            weights = np.maximum(weights, 1e-9)
            path_length = float(np.sum(weights))
            progress = np.r_[0., np.cumsum(weights) / path_length]
            duration = max(float(duration), 1.875 * path_length / 1.2)
            self._motion = {"q_knots": q_knots, "progress": progress, "duration": duration}
            metadata = {"position_error_m": max(m["position_error_m"] for m in knot_reports),
                        "orientation_error_rad": max(m["orientation_error_rad"] for m in knot_reports),
                        "optimizer_success": all(m["optimizer_success"] for m in knot_reports),
                        "cartesian_knots": len(q_knots), "maximum_knot_spacing_m": .008,
                        "joint_bounds": bounds}
        else:
            target, metadata = self.kinematics.solve(
                link, point, self.targets, names, local_point=CONTACT_POINT,
                target_rotation=rotation, position_tolerance=.002)
            delta = max(abs(target[name] - self.targets[name]) for name in target)
            duration = max(float(duration), 1.875 * delta / 1.2)
            self._motion = {"start": {name: self.targets[name] for name in target},
                            "target": target, "duration": duration}
        self.ik_reports.append({"phase": phase, "control": self.control["name"], "side": side,
                                "target_point_m": point.tolist(), "duration_s": duration, **metadata})
        self._change_phase(phase)

    def _start_control(self):
        self.band_time = 0.
        if self.task == "guided_tile_assistance":
            if self.control_index == 0:
                # Move backward while below the rail tops before raising and
                # translating across the board; the direct joint-space arc
                # from the neutral hand otherwise clips another tile guide.
                self._start_motion("clearance", 0., 1.5, point_override=(.18, -.365, .88))
            else:
                self._start_overhead("transfer", 1.2)
        else:
            self._start_motion("approach", -.025, 1.5)

    def _start_overhead(self, phase, duration):
        point = self._point(-.025)
        point[2] += .14
        self._start_motion(phase, -.025, duration, point_override=point)

    def _start_press(self):
        if self.task == "guided_tile_assistance":
            self.target_stroke, duration = .080, 1.25
        elif self.task == "stamp_press_operation":
            self.target_stroke = .027 if self.persona == "A" else .055
            duration = .45 if self.persona == "A" else .8
        elif self.task == "portrait_shutter_timing":
            self.target_stroke, duration = .015, .45
        else:
            raise ValueError("Unknown contribution task " + self.task)
        # The native convex-tip/rest-contact offset is about 0.5 mm. This is a
        # target calibration only, and never edits observed or scored travel.
        self._start_motion("press", self.target_stroke - .0005, duration)

    def _start_retract(self):
        duration = .4 if self.task != "guided_tile_assistance" else 1.
        if self.task == "stamp_press_operation" and self.persona == "B":
            duration = .6
        self._start_motion("retract", -.025 if self.task == "guided_tile_assistance" else -.040, duration)

    def _finish_control(self):
        self.control_index += 1
        if self.control_index < len(self.controls):
            self._start_control()
        else:
            self.control_index -= 1
            self.done = True
            self._change_phase("complete")

    def step(self, observation, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        self.last_observation = observation
        if self.done:
            return {"joint_targets_rad": dict(self.targets), "phase": "complete", "done": True}
        stroke = float(observation["positions_m"][self.control["name"]])
        if not math.isfinite(stroke):
            raise ValueError("Controller received nonfinite fixture travel")
        if self.task == "stamp_press_operation":
            lo, hi = ((.020, .035) if self.persona == "A" else (.045, .065))
            self.band_time = self.band_time + dt if lo <= stroke <= hi else 0.
        self.elapsed += dt
        current_phase = self.phase
        if current_phase in ("clearance", "elevate", "transfer", "approach", "press", "retract", "raise"):
            motion = self._motion
            t = min(1., self.elapsed / motion["duration"])
            blend = 10*t**3 - 15*t**4 + 6*t**5
            if "q_knots" in motion:
                progress = motion["progress"]
                index = min(len(progress)-2, max(0, int(np.searchsorted(progress, blend, side="right"))-1))
                local = (blend-progress[index]) / (progress[index+1]-progress[index])
                start, end = motion["q_knots"][index:index+2]
                self.targets.update({name: start[name] + local*(end[name]-start[name]) for name in start})
            else:
                self.targets.update({name: motion["start"][name] + blend * (value-motion["start"][name])
                                     for name, value in motion["target"].items()})
            if t >= 1.:
                if current_phase == "clearance":
                    self._start_motion("elevate", 0., 1.2,
                                       point_override=(.18, -.36, self.control["position"][2] + .14))
                elif current_phase == "elevate":
                    self._start_overhead("transfer", 1.2)
                elif current_phase == "transfer":
                    self._start_motion("approach", -.025, .8)
                elif current_phase == "approach":
                    if self.task == "portrait_shutter_timing" and self.persona == "B" and not observation.get("readiness", False):
                        self._change_phase("wait_for_readiness")
                    else:
                        self._start_press()
                elif current_phase == "press":
                    self._change_phase("hold")
                elif current_phase == "retract" and self.task == "guided_tile_assistance":
                    self._start_overhead("raise", 1.0)
                else:
                    self._change_phase("settle")
        elif current_phase == "wait_for_readiness":
            if observation.get("readiness", False):
                self._start_press()
            elif observation["time_s"] >= self.config.get("episode_duration_s", 20.) - 1.:
                # Withdrawal without an exposure when the subject never signals.
                self._start_retract()
        elif current_phase == "hold":
            if self.task == "stamp_press_operation":
                required = .35 if self.persona == "A" else 1.25
                if self.band_time >= required:
                    self._start_retract()
                elif self.elapsed > 3.:
                    raise RuntimeError("Stamp did not reach/hold the observed persona depth band")
            elif self.task == "guided_tile_assistance":
                if self.elapsed >= .20:
                    if stroke < .071:
                        raise RuntimeError(f"Tile did not reach its goal: observed stroke {stroke:.6f}m")
                    self._start_retract()
            elif self.elapsed >= .12:
                self._start_retract()
        elif current_phase == "settle":
            if self.elapsed >= .50:
                self._finish_control()
        # Report the phase that produced this step's command. This avoids
        # attributing the final sample of a motion to its successor phase.
        return {"joint_targets_rad": dict(self.targets), "phase": current_phase, "done": self.done}


def build(robot, kinematics, config, persona):
    return PushController.build(robot, kinematics, config, persona)

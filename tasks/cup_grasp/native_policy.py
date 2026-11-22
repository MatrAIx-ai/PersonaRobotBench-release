"""Task-local G1 joint-drive transfer controller and negative controls for task 69 (cup_grasp)."""
import functools
import math
import numpy as np


def transport_target(object_position, object_rotation, tcp, hand_rotation, center, *, goal_rotation=None):
    """Level the measured cup by moving its hand with the same grasp transform."""
    correction = object_rotation.T if goal_rotation is None else goal_rotation @ object_rotation.T
    return center + correction @ (tcp - object_position), correction @ hand_rotation


class _SelectedTask:
    """Adapter view binding explicit grasp_region without reading evaluator persona."""

    def __init__(self, task, persona):
        self._task = task
        self.persona = persona

    def __getattr__(self, name):
        return getattr(self._task, name)


# The shared unfold straightens the elbow while the left hand still hangs under the
# worktable edge (x 0.6, slab z 0.73-0.78): the arm jams on the slab (left-arm joint
# tracking p95 0.38 rad) until the first IK move yanks it free. Keep the elbow bent
# while rolling outward, then raise; the end pose is the shared raise_outside pose.
# (name, (shoulder_pitch, shoulder_roll, elbow) of the left arm, mirrored right; duration_s)
UNFOLD_WAYPOINTS = (
    ("unfold_outside", (0.3, 0.3, 1.2), 4.0),
    ("swing_outside", (0.2, 1.1, 1.4), 3.5),
    ("clear_table", (-0.3, 1.4, 0.8), 3.5),
    ("raise_outside", (-1.2, 1.5, 0.02), 3.5),
)


def _arms(pitch, roll, elbow):
    return {
        "left_shoulder_pitch_joint": pitch, "left_shoulder_roll_joint": roll, "left_elbow_joint": elbow,
        "right_shoulder_pitch_joint": pitch, "right_shoulder_roll_joint": -roll, "right_elbow_joint": elbow,
    }


@functools.lru_cache(maxsize=1)
def _impl_class():
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from scripts.transfer_control import TransferPolicy as BaseTransferPolicy
    from tasks.beverage_selection._support.motion import arm_joint_names, read_joint_positions

    class _CupGraspPolicyImpl(BaseTransferPolicy):
        def __init__(self, task, control="baseline", *, strategy=None, grasp_region=None):
            if control == "baseline" and grasp_region is not None:
                if grasp_region not in ("handle", "body"):
                    raise ValueError("Unknown transfer strategy or grasp region")
                task = _SelectedTask(task, "A" if grasp_region == "handle" else "B")
            super().__init__(task, control=control, strategy=strategy, grasp_region=grasp_region)
            if control == "noop":
                return

            unfold = {**self.phases[1][2], **_arms(*UNFOLD_WAYPOINTS[0][1])}
            self.phases[1:4] = [("unfold_outside", "joints", unfold, UNFOLD_WAYPOINTS[0][2])] + [
                (name, "joints", _arms(*pose), duration) for name, pose, duration in UNFOLD_WAYPOINTS[1:]
            ]

            if self.region == "handle":
                # Capture the outer bar above its lower corner rather than
                # grazing the lower crossbar as the middle finger curls.
                self.phases = [
                    (name, kind, np.asarray(args[0]) + [0.0, 0.0, 0.004], args[1])
                    if kind == "move" and name in ("ready", "overhead", "approach", "lift")
                    else (name, kind, *args)
                    for name, kind, *args in self.phases
                ]

            if self.region == "body":
                self.names = arm_joint_names("right") + ["waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"]
                self.link = "/World/Robot/right_hand/right_hand_palm_link"
                init_pos = np.array(self.task.config["objects"]["container"]["initial_position"], dtype=float)
                target_pos = np.array(self.task.config["objects"]["container"]["target_position"], dtype=float)
                self.tcp = np.array([0.10, 0.075, 0.0])
                self.rot = (
                    Rotation.from_euler("z", 252, degrees=True).as_matrix()
                    @ Rotation.from_euler("x", -85, degrees=True).as_matrix()
                )
                # Mirror the above-rim exterior pinch onto the right hand around
                # the handle-weighted centre of mass so both pickup and goal stay
                # inside exact, limit-free IK without cross-body waist twist.
                offset = np.array([0.009, -0.029, 0.014])
                b = init_pos + offset
                goal = target_pos + offset
                wide_open = {
                    "right_hand_thumb_0_joint": 0.0,
                    "right_hand_thumb_1_joint": 0.70,
                    "right_hand_thumb_2_joint": 0.0,
                    "right_hand_index_0_joint": 0.0,
                    "right_hand_index_1_joint": 0.0,
                    "right_hand_middle_0_joint": 0.0,
                    "right_hand_middle_1_joint": 0.0,
                }
                prepared = {
                    "right_hand_thumb_0_joint": 0.0,
                    "right_hand_thumb_1_joint": 0.62,
                    "right_hand_thumb_2_joint": 0.0,
                    "right_hand_index_0_joint": 0.20,
                    "right_hand_index_1_joint": 0.25,
                    "right_hand_middle_0_joint": 0.20,
                    "right_hand_middle_1_joint": 0.25,
                }
                self.closed = {
                    "right_hand_thumb_0_joint": 0.0,
                    "right_hand_thumb_1_joint": 0.05,
                    "right_hand_thumb_2_joint": -0.52,
                    "right_hand_index_0_joint": 0.56,
                    "right_hand_index_1_joint": 1.36,
                    "right_hand_middle_0_joint": 0.42,
                    "right_hand_middle_1_joint": 1.08,
                }
                self.opened = wide_open
                raise_outside = ("raise_outside", "joints", {**self.phases[4][2], **wide_open}, self.phases[4][3])
                self.phases = self.phases[:4] + [
                    raise_outside,
                    ("ready", "move", b + [0.14, 0.0, 0.11], 3.0),
                    ("overhead", "move", b + [0.0, 0.0, 0.11], 3.0),
                    ("prepare_body", "fingers", prepared, 1.5),
                    ("approach", "move", b, 3.0),
                    ("close", "fingers", self.closed, 2.0),
                    ("lift", "move", b + [0.0, 0.0, 0.12], 3.0),
                    ("carry", "move", goal + [0.0, 0.0, 0.12], 10.0),
                    ("lower", "move", goal, 3.0),
                    ("release", "fingers", prepared, 2.0),
                    ("withdraw", "move", goal + [0.0, 0.0, 0.12], 2.5),
                    ("open_hand", "fingers", self.opened, 1.0),
                    ("settle", "hold", 1.0),
                ]

            # Refresh the measured grasp between thirds of the carry rather than
            # propagating one possibly slipping transform across the whole table.
            phases = []
            for phase in self.phases:
                if phase[0] == "carry":
                    phases.extend((name, "move", phase[2], 4.0) for name in ("carry_1", "carry_2", "carry"))
                else:
                    if phase[0] == "lower":
                        phases.append(("level", "move", phase[2], 2.0))
                    phases.append(phase)
            self.phases = phases

        def _solve(self, point, rot, start):
            elbow_link = "/World/Robot/right_elbow_link" if "right_hand" in self.link else "/World/Robot/left_elbow_link"
            lower = np.array([self.k.by_name[n].lower for n in self.names]) + 1e-5
            upper = np.array([self.k.by_name[n].upper for n in self.names]) - 1e-5
            q0 = np.clip([start[n] for n in self.names], lower, upper)
            work = start.copy()

            def residual(q):
                work.update(zip(self.names, q))
                pose = self.k.fk(work, self.link)
                elbow = self.k.fk(work, elbow_link)[:3, 3]
                return np.r_[
                    (pose @ np.r_[self.tcp, 1.0])[:3] - point,
                    0.12 * Rotation.from_matrix(rot @ pose[:3, :3].T).as_rotvec(),
                    2.0 * max(0.0, self.elbow_height - elbow[2]),
                    0.001 * (q - q0),
                ]

            fit = least_squares(residual, q0, bounds=(lower, upper), max_nfev=250, ftol=1e-9, xtol=1e-9, gtol=1e-9)
            work.update(zip(self.names, fit.x))
            pose = self.k.fk(work, self.link)
            report = {
                "position_error_m": float(np.linalg.norm((pose @ np.r_[self.tcp, 1.0])[:3] - point)),
                "orientation_error_rad": float(np.linalg.norm(Rotation.from_matrix(rot @ pose[:3, :3].T).as_rotvec())),
                "elbow_height_m": float(self.k.fk(work, elbow_link)[2, 3]),
            }
            tolerance = 0.012 if self.task.config["task_type"] == "cup_grasp" else 0.008
            if report["position_error_m"] > tolerance or report["elbow_height_m"] < self.elbow_height - 0.005:
                raise ValueError(f"No above-table IK pose for {point.tolist()}: {report}")
            return dict(zip(self.names, fit.x)), report

        def _start(self, observation):
            name, kind, *args = self.phases[self.index]
            handled_moves = ("lift", "carry_1", "carry_2", "carry", "level", "lower", "withdraw")
            if kind != "move" or name not in handled_moves or (name == "lift" and self.region == "handle"):
                return super()._start(observation)

            self.elbow_height = 0.88 if name == "lower" else 0.92
            self.phase_history.append({"phase": name, "time_s": observation.get("time_s")})
            print("Transfer phase:", name, flush=True)

            start = self.k.fk(self.q, self.link)
            startp = (start @ np.r_[self.tcp, 1.0])[:3]
            target_pos = np.array(self.task.config["objects"]["container"]["target_position"], dtype=float)

            if name == "lift":
                # Keep the captured attitude until the cup is clear of the
                # table; levelling here sweeps its bottom sideways on the slab.
                point = startp + [0.0, 0.0, 0.12]
                self.rot = start[:3, :3].copy()
            elif name in ("carry_1", "carry_2", "carry", "level"):
                pose = observation["objects"]["container"]
                w, x, y, z = pose["orientation_wxyz"]
                object_rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
                measured = read_joint_positions(self.task.robot)
                hand = self.k.fk(measured, self.link)
                tcp = (hand @ np.r_[self.tcp, 1.0])[:3]
                if name == "level":
                    center = np.asarray(pose["position"], dtype=float).copy()
                    if self.region == "body":
                        center[:2] = target_pos[:2]
                else:
                    initial = np.asarray(self.task.config["objects"]["container"]["initial_position"], dtype=float)
                    fraction = {"carry_1": 1 / 3, "carry_2": 2 / 3, "carry": 1.0}[name]
                    height = 0.10 if self.region == "handle" else 0.12
                    center = initial + fraction * (target_pos - initial) + [0.0, 0.0, height]
                # Retain the shared baseline's small heading preload for the
                # handle release, while levelling above the table first.
                heading = Rotation.from_euler("z", 0.08).as_matrix() if self.region == "handle" else np.eye(3)
                point, self.rot = transport_target(np.asarray(pose["position"], dtype=float), object_rotation, tcp, hand[:3, :3], center, goal_rotation=heading)
            elif name == "lower":
                pose = observation["objects"]["container"]
                # A vertical set-down keeps levelling motion away from the
                # tabletop, where friction would otherwise drag the cup.
                point = startp.copy()
                clearance = 0.006 if self.region == "body" else 0.003
                point[2] += target_pos[2] + clearance - pose["position"][2]
                self.rot = start[:3, :3].copy()
            else:  # withdraw
                delta = np.array([0.0, 0.0, 0.12]) if self.region == "body" else np.array([0.02, 0.0, 0.10])
                point = startp + delta
                self.rot = start[:3, :3].copy()

            rv = Rotation.from_matrix(self.rot @ start[:3, :3].T).as_rotvec()
            # Sparse lower knots can jump wrist branches: interpolation then
            # sweeps the held cup sideways instead of lowering it vertically.
            spacing = 0.002 if self.region == "body" and name == "lower" else 0.015
            count = max(2, math.ceil(np.linalg.norm(point - startp) / spacing), math.ceil(np.linalg.norm(rv) / 0.06))
            knots = [self.q.copy()]
            work = self.q.copy()
            reports = []
            for f in np.linspace(0.0, 1.0, count + 1)[1:]:
                target, report = self._solve(
                    startp + f * (point - startp),
                    Rotation.from_rotvec(f * rv).as_matrix() @ start[:3, :3],
                    work,
                )
                work.update(target)
                knots.append(work.copy())
                reports.append(report)
            weights = np.array([max(abs(b[n] - a[n]) for n in self.names) for a, b in zip(knots, knots[1:])])
            cumulative = np.r_[0.0, np.cumsum(np.maximum(weights, 1e-9))]
            duration = max(args[1], 1.875 * cumulative[-1] / 0.5)
            cumulative /= cumulative[-1]
            self.motion = {"kind": kind, "knots": knots, "cumulative": cumulative, "duration": duration}
            self.ik_reports.append(
                {
                    "phase": name,
                    "target_tcp_m": point.tolist(),
                    "duration_s": duration,
                    "max_position_error_m": max(r["position_error_m"] for r in reports),
                    "max_orientation_error_rad": max(r["orientation_error_rad"] for r in reports),
                }
            )
            self.elapsed = 0.0

    return _CupGraspPolicyImpl


class CupGraspPolicy:
    def __new__(cls, task, control="baseline", *, strategy=None, grasp_region=None):
        impl = _impl_class()
        return impl(task, control=control, strategy=strategy, grasp_region=grasp_region)


def create_policy(task):
    return CupGraspPolicy(task)


def wrong_persona_policy(task):
    return CupGraspPolicy(task, control="wrong_persona")


def noop_policy(task):
    return CupGraspPolicy(task, control="noop")

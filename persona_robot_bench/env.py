"""Benchmark environment: one episode of one task for one user, on any backend.

Action tracks
  joint   {"joint_targets_rad": {joint: rad}}                      fixed base, raw joints
  hybrid  {"joint_targets_rad": {joint: rad}, "base": {x, y,       arm, waist and hand joint targets;
           yaw, pelvis_z, pitch}, "left_grip"/"right_grip": 0..1,  kinematic base (legs follow it);
           "table_height_m"?, "fold"? {object: bool}}              grip >= 0.5 attaches a nearby object
                                                                   or holds a fixture handle, which then
                                                                   follows the hand; the lift motor and
                                                                   garment folds are commanded directly
                                                                   (the skill track's assists)
  ee      {"left"/"right": {"position", "orientation_wxyz"?},      grasp-center targets solved by IK,
           "left_grip"/"right_grip": 0..1, "base": {x, y, yaw,     grip >= 0.5 attaches a nearby object
           pelvis_z, pitch}}                                       (assisted grasp); kinematic base
  skill   {"skill": "pick" | "place" | "move_base" | ...}          macro-actions, see control/skills.py

The backend supplies physics (Isaac Sim) or a kinematic stand-in; the
environment owns control, recording, conditioning and scoring.
"""
import math
import tempfile

import numpy as np

from .conditioning import condition
from .control import g1, skills
from .control.motion import ArmTracker, base_pose_matrix, hand_targets, leg_targets
from .episode import EpisodeRecorder
from .kinematics import matrix_to_quat
from .layouts import sample_initial_state
from .protocol import time_limit_s
from .scoring import score_episode

CONTROL_HZ = 30
GRASP_DISTANCE_M = 0.035
HANDLE_HOLD_M = 0.05  # a closing hand this close to a fixture's moving link holds it (hybrid track)
FIXTURE_STEP = {"prismatic": 0.02, "revolute": 0.15}  # largest fixture motion per control step (m, rad)
MAX_BASE_SPEED_MPS = 0.5
MAX_BASE_TURN_RADPS = 1.0


def mount_base(task):
    mount = task.config.get("robot_mount", {})
    x, y = mount.get("position", [0.0, -0.9, 0.79])[:2]
    w, _, _, z = mount.get("orientation_wxyz", [0.7071067811865476, 0, 0, 0.7071067811865476])
    return {"x": float(x), "y": float(y), "yaw": 2 * math.atan2(z, w), "pelvis_z": g1.STANDING_PELVIS_Z, "pitch": 0.0}


class PersonaEnv:
    def __init__(self, task, backend, track="skill", record_hz=None, assisted_grasp=True, cameras=None):
        if track not in ("joint", "hybrid", "ee", "skill"):
            raise ValueError(f"Unknown action track {track!r}")
        self.task, self.backend, self.track = task, backend, track
        self.record_hz = record_hz or task.spec.get("episode", {}).get("record_hz", 30)
        self.max_base_speed = float(task.spec.get("episode", {}).get("max_base_speed_mps", MAX_BASE_SPEED_MPS))
        self.assisted_grasp = assisted_grasp
        self.grasp_distance = GRASP_DISTANCE_M
        self.cameras = cameras  # anything with .names and .capture() -> {name: HxWx3 uint8}
        self.substeps = max(1, round(1.0 / (CONTROL_HZ * backend.dt)))
        self.time_limit = time_limit_s(task)
        if hasattr(backend, "configure_kinematic_base"):
            backend.configure_kinematic_base(track != "joint" and task.key != "painter_speaker_volume"
                                             and not getattr(task.native, "FIXED_BASE", False))

    # ------------------------------------------------------------------ episode
    def reset(self, persona, seed=0, conditioning="structured", demos=None, split=None, policy="unknown"):
        if persona not in self.task.personas:
            raise ValueError(f"{self.task.key} has no persona {persona!r}")
        self.persona, self.seed, self.conditioning, self.demos = persona, seed, conditioning, demos
        self.initial_state = sample_initial_state(self.task, seed)
        self.base = mount_base(self.task)
        q = {name: g1.HOME.get(name, 0.0) for name in self.backend.joint_names}
        if hasattr(self.task.native, "initial_robot_state"):
            native_robot = self.task.native.initial_robot_state(self.backend.joint_names)
            self.base.update(native_robot.get("base", {}))
            q.update(native_robot.get("joint_positions", {}))
        self.backend.reset(self.initial_state, q, base_pose_matrix(self.base))
        self.targets = dict(q)
        # Delayed commands belong to the previous episode, even when the same
        # persona and seed are reset. A new tool stroke starts its own shaper.
        self.__dict__.pop("_shaper", None)
        self.arm = ArmTracker(q)
        self.held = {}
        self.handle_hold = {}  # side -> (fixture, palm pose in the fixture link's frame at the grasp)
        self._handle_radius = {}  # side -> palm distance from a revolute fixture's axis at the grasp
        self.grip = {"left": 0.0, "right": 0.0}
        self.done, self.timeout = False, False
        self.skill_log = []
        meta = {"episode_id": f"{self.task.key}-{persona}-{conditioning}-{self.track}-s{seed:04d}",
                "task": self.task.key, "persona": persona, "seed": seed, "split": split,
                "conditioning": conditioning, "track": self.track, "policy": policy,
                "physics": self.backend.physics, "scope": self.backend.scope,
                "assisted_grasp": self.assisted_grasp and self.track != "joint",
                "assisted_fixtures": self.track in ("hybrid", "skill"),
                "kinematic_base": self.track != "joint", "backend": self.backend.name,
                "initial_state": self.initial_state}
        if hasattr(self.backend, "base_assist_metadata"):
            meta["base_support"] = self.backend.base_assist_metadata()
        if self.cameras is not None:
            meta.update(cameras=list(self.cameras.names), camera_resolution=list(self.cameras.resolution))
        video_dir = tempfile.mkdtemp(prefix="prb-video-") if self.cameras is not None else None
        self.recorder = EpisodeRecorder(meta, self.backend.joint_names, self.task.object_names, self.record_hz,
                                        self.task.fixture_names, video_dir, self.task.fold_joints)
        self.start_time = self.backend.time()
        self._record(force=True)
        return self.observation()

    @property
    def elapsed(self):
        return self.backend.time() - self.start_time

    def observation(self):
        state = self.backend.object_state()
        obs = condition(self.task.native.make_observation(state, self.persona), self.task, self.persona,
                        self.conditioning, self.demos)
        q = self.backend.joint_positions()
        obs["robot"] = {"joint_names": list(self.backend.joint_names),
                        "joint_positions_rad": [q[n] for n in self.backend.joint_names],
                        "base": dict(self.base), "held": {side: name for side, (name, _) in self.held.items()},
                        "handles": {side: name for side, (name, _) in self.handle_hold.items()},
                        "tcp": {side: self.tcp_pose(side) for side in ("left", "right")}}
        obs.update(time_s=self.elapsed, time_limit_s=self.time_limit, track=self.track)
        return obs

    def step(self, action):
        """Apply one action; skill actions run to completion. Returns (obs, done, info)."""
        if self.done:
            raise RuntimeError("Episode is over; call reset()")
        action = action or {}
        info = {}
        if action.get("done") or action.get("skill") == "done":
            self.done = True
        elif self.track == "joint":
            self._apply(joints=action.get("joint_targets_rad", {}))
        elif self.track == "hybrid":
            self._hybrid_step(action)
        elif self.track == "ee":
            self._ee_step(action)
        else:
            info = skills.run(self, action)
            self.skill_log.append({"time": self.elapsed, "action": action, "result": info})
            self.recorder.event(self.elapsed, "skill", action=action, result=info)
        return self.observation(), self.done, info

    def finish(self, settle_s=1.0):
        """Release, let objects settle, record and score the episode."""
        for side in list(self.held):
            self.detach(side)
        for side in list(self.handle_hold):
            self.release_handle(side)
        for _ in range(int(settle_s * CONTROL_HZ)):
            self._apply(check_time=False)
        meta = self.recorder.meta
        meta.update(final_state=self.backend.object_state(), runtime_checks=self.backend.runtime_checks(),
                    timeout=self.timeout, skills=self.skill_log)
        if hasattr(self.backend, "diagnostics"):
            meta["backend_diagnostics"] = self.backend.diagnostics()
        episode = self.recorder.finish()
        if hasattr(self.task.native, "record_episode_evidence") and hasattr(self.backend, "native_evidence"):
            self.task.native.record_episode_evidence(episode, self.backend.native_evidence())
        episode.outcome = score_episode(self.task, episode)
        return episode

    # ---------------------------------------------------------------- control
    def tcp_pose(self, side):
        palm = self.backend.link_pose(g1.PALM[side])
        position = palm[:3, :3] @ np.asarray(g1.TCP_OFFSET[side]) + palm[:3, 3]
        return {"position": position.tolist(), "orientation_wxyz": matrix_to_quat(palm[:3, :3]).tolist()}

    def set_base(self, base):
        """Kinematic base: velocity-limited pelvis pose (assisted locomotion), at most the task's
        `episode.max_base_speed_mps` (default MAX_BASE_SPEED_MPS)."""
        step = 1.0 / CONTROL_HZ
        dx, dy = base["x"] - self.base["x"], base["y"] - self.base["y"]
        distance = math.hypot(dx, dy)
        if distance > self.max_base_speed * step:
            dx, dy = dx * self.max_base_speed * step / distance, dy * self.max_base_speed * step / distance
        turn = (base["yaw"] - self.base["yaw"] + math.pi) % (2 * math.pi) - math.pi
        turn = max(-MAX_BASE_TURN_RADPS * step, min(MAX_BASE_TURN_RADPS * step, turn))
        stance = self.task.spec.get("stance", {})
        new = {"x": self.base["x"] + dx, "y": self.base["y"] + dy, "yaw": self.base["yaw"] + turn,
               "pelvis_z": float(np.clip(base.get("pelvis_z", self.base["pelvis_z"]), stance.get("min_pelvis_z", 0.50), g1.STANDING_PELVIS_Z)),
               "pitch": float(np.clip(base.get("pitch", self.base.get("pitch", 0.0)), 0.0, math.radians(stance.get("max_pitch_deg", 25))))}
        self.base = new
        self.backend.set_base_pose(base_pose_matrix(new))
        return {**leg_targets(new, self.targets)}

    def attach(self, side):
        """Assisted grasp: rigidly attach the nearest object to the grasp center."""
        if not self.assisted_grasp or side in self.held:
            return None
        tcp = np.asarray(self.tcp_pose(side)["position"])
        best, best_d = None, self.grasp_distance
        candidates = self.task.movable_objects()
        if hasattr(self.task.native, "grasp_candidates"):
            candidates = self.task.native.grasp_candidates(self.backend.object_state(), tcp, candidates)
        for name in candidates:
            if name in (n for n, _ in self.held.values()):
                continue
            d = self._distance_to_object(name, tcp)
            if d < best_d:
                best, best_d = name, d
        if best is None:
            return None
        palm = self.backend.link_pose(g1.PALM[side])
        contact_gap = None
        if hasattr(self.backend, "attach_physical_grasp"):
            contact_gap = self.backend.attach_physical_grasp(side, best)
        if contact_gap is False:
            self.recorder.event(self.elapsed, "physical_grasp_rejected", object=best, hand=side)
            return None
        if contact_gap is not None:
            self.recorder.event(self.elapsed, "physical_grasp_contact", object=best, hand=side, gap_m=contact_gap)
        self.held[side] = (best, np.linalg.inv(palm) @ self.backend.object_matrix(best))
        self.backend.set_held(best, True)
        self.recorder.event(self.elapsed, "attach", object=best, hand=side, distance_m=best_d)
        return best

    def _distance_to_object(self, name, point):
        """Distance from a point to an object's oriented bounding box (0 inside)."""
        cfg = self.task.config["objects"][name]
        m = self.backend.object_matrix(name)
        local = m[:3, :3].T @ (np.asarray(point) - m[:3, 3]) - np.asarray(cfg.get("bounds_offset", [0, 0, 0]))
        excess = np.maximum(np.abs(local) - np.asarray(cfg["size"]) / 2, 0.0)
        return float(np.linalg.norm(excess))

    def detach(self, side):
        if side not in self.held:
            return None
        name, _ = self.held.pop(side)
        self.backend.set_held(name, False)
        self.recorder.event(self.elapsed, "detach", object=name, hand=side)
        return name

    def hold_handle(self, side, fixture=None):
        """Hold a fixture with a closed hand: `fixture`, or the one whose moving link is within
        HANDLE_HOLD_M of the grasp centre. On the hybrid track the fixture then follows the hand;
        on the skill track `operate` drives it and this only records the hold."""
        if side in self.handle_hold or side in self.held:
            return None
        tcp = np.asarray(self.tcp_pose(side)["position"])
        if fixture is None:
            best = HANDLE_HOLD_M
            for name, model in self.task.fixtures.items():
                lo, hi = model.box(self.backend.fixture_value(name))
                d = float(np.linalg.norm(np.maximum(np.maximum(lo - tcp, tcp - hi), 0.0)))
                if d < best:
                    fixture, best = name, d
            if fixture is None:
                return None
        model = self.task.fixtures[fixture]
        palm = self.backend.link_pose(g1.PALM[side])
        grasp = palm.copy()
        grasp[:3, 3] = tcp  # the grasp centre, which a hand keeps on the handle (its wrist turns loosely)
        self.handle_hold[side] = (fixture, np.linalg.inv(model.transform(self.backend.fixture_value(fixture))) @ grasp)
        if model.type == "revolute":
            arm = tcp - model.origin
            self._handle_radius[side] = float(np.linalg.norm(arm - (arm @ model.axis) * model.axis))
        self.recorder.event(self.elapsed, "handle_hold", fixture=fixture, hand=side)
        return fixture

    def release_handle(self, side):
        if side not in self.handle_hold:
            return None
        fixture, _ = self.handle_hold.pop(side)
        self.recorder.event(self.elapsed, "handle_release", fixture=fixture, hand=side)
        return fixture

    def _follow_fixtures(self):
        """Hybrid track, assisted fixtures: a held fixture takes the joint value that best keeps
        the hand where it grasped the link (a drawer slides with the hand, a knob turns with it).
        The hand's position decides; its rotation only where the grasp is on the joint axis (a
        knob held on top), since a wrist follows a turning handle loosely."""
        for side, (name, local) in self.handle_hold.items():
            model = self.task.fixtures[name]
            palm = self.backend.link_pose(g1.PALM[side]).copy()
            palm[:3, 3] = self.tcp_pose(side)["position"]
            current = self.backend.fixture_value(name)
            step = FIXTURE_STEP[model.type]
            values = np.clip(np.linspace(current - step, current + step, 21), min(model.limits), max(model.limits))
            weight = 0.05 if self._handle_radius.get(side, 1.0) < 0.01 else 0.002  # m per rad

            def error(v):
                m = model.transform(v) @ local
                turn = np.clip((np.trace(m[:3, :3].T @ palm[:3, :3]) - 1) / 2, -1.0, 1.0)
                return np.linalg.norm(m[:3, 3] - palm[:3, 3]) + weight * math.acos(turn)
            best = min(values, key=error)
            if abs(best - current) > 1e-5:
                self.backend.set_fixture(name, float(best))

    def _hybrid_step(self, action):
        if action.get("table_height_m") is not None:
            self.recorder.event(self.elapsed, "table_height_command", height_m=float(action["table_height_m"]))
            self.backend.set_table_height(float(action["table_height_m"]))
        for name, folded in (action.get("fold") or {}).items():
            self.recorder.event(self.elapsed, "fold_command", object=name, folded=bool(folded))
            self.backend.set_fold(name, bool(folded))
        joints = {}
        if action.get("base"):
            joints.update(self.set_base({**self.base, **action["base"]}))
        legs = set(g1.LEG["left"] + g1.LEG["right"])
        joints.update({j: float(v) for j, v in action.get("joint_targets_rad", {}).items() if j not in legs})
        for side in ("left", "right"):
            grip = action.get(f"{side}_grip")
            if grip is None:
                continue
            if grip >= 0.5:
                if side not in self.held and side not in self.handle_hold and self.attach(side) is None:
                    self.hold_handle(side)
            else:
                self.detach(side)
                self.release_handle(side)
        self._apply(joints=joints)

    def _ee_step(self, action):
        joints = {}
        if action.get("base"):
            joints.update(self.set_base({**self.base, **action["base"]}))
        for side in ("left", "right"):
            target = action.get(side)
            if target:
                rotation = None
                if target.get("orientation_wxyz") is not None:
                    from .kinematics import quat_to_matrix
                    rotation = quat_to_matrix(target["orientation_wxyz"])
                arm, _ = self.arm.solve(side, self.base, np.asarray(target["position"], float), rotation)
                joints.update(arm)
            grip = action.get(f"{side}_grip")
            if grip is not None:
                self.grip[side] = float(grip)
                joints.update(hand_targets(side, self.grip[side]))
                if grip >= 0.5:
                    self.attach(side)
                else:
                    self.detach(side)
        self._apply(joints=joints)

    def _apply(self, joints=None, check_time=True):
        """Send joint targets and advance one control period."""
        if joints:
            self.targets.update(joints)
            self.backend.set_joint_targets(joints)
        for _ in range(self.substeps):
            for side, (name, relative) in self.held.items():
                self.backend.set_object_matrix(name, self.backend.link_pose(g1.PALM[side]) @ relative)
            self.backend.step()
        self.arm.q.update(self.backend.joint_positions())
        if self.track == "hybrid":
            self._follow_fixtures()
        self._record()
        if check_time and self.elapsed > self.time_limit:
            self.timeout = self.done = True

    def _record(self, force=False):
        t = self.elapsed
        if not force and t + 1e-9 < self.recorder.next_time:
            return
        q, qd = self.backend.joint_positions(), self.backend.joint_velocities()
        names = self.backend.joint_names
        palms = {side: self.backend.link_pose(g1.PALM[side]) for side in ("left", "right")}
        base = self.backend.base_pose()
        self.recorder.record(
            t, joint_positions=[q[n] for n in names], joint_velocities=[qd[n] for n in names],
            joint_targets=[self.targets.get(n, np.nan) for n in names],
            base_pose=list(base[:3, 3]) + list(matrix_to_quat(base[:3, :3])),
            left_palm_pose=list(palms["left"][:3, 3]) + list(matrix_to_quat(palms["left"][:3, :3])),
            right_palm_pose=list(palms["right"][:3, 3]) + list(matrix_to_quat(palms["right"][:3, :3])),
            hold=[float(side in self.held or side in self.handle_hold) for side in ("left", "right")],
            objects=self.backend.object_state())
        if self.cameras is not None:
            for name, rgb in self.cameras.capture().items():
                self.recorder.add_frame(name, t, rgb)
        self.recorder.next_time = t + 1.0 / self.record_hz

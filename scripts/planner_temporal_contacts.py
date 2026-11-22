"""Physical contact instrumentation for four unchanged temporal evaluators.

The expert remains the existing generic object-goal planner. This module adds
measurements, not drawing, retrieval, sweeping or melody policies. All derived
events are reproducible from saved per-physics-step actor-pair observations.
"""
import copy
import importlib
import json
import math
import re
import sys

import numpy as np

from scripts.planner_contact_recording import ActorContactLedger, matching_path

SUPPORTED = ("xylophone_performance", "tree_drawing", "part_retrieval", "workstation_cleanup")


def tool_speed_cap(config):
    """Per-task tool-speed ceiling; default keeps the historical .5 m/s budget."""
    return float(config.get("skill_limits", {}).get("tool_speed_cap_mps", .5))


def move_tool(env, object, waypoints, speed_mps=.08, orientation_wxyz=None, hold_s=0.):
    """Drive an already-held tool through model-selected world-space points.

    No melody, stroke, deposit or tool-contact event is asserted here. The
    independent native contact recorder derives those events from PhysX.
    """
    import numpy as np
    from persona_robot_bench.control import skills
    from persona_robot_bench.kinematics import matrix_to_quat
    if not isinstance(waypoints, list) or not 1 <= len(waypoints) <= 32:
        raise skills.SkillFailed("move_tool requires 1..32 waypoints")
    points = np.asarray(waypoints, float)
    if points.shape != (len(waypoints), 3) or not np.isfinite(points).all() or np.max(np.abs(points)) > 5:
        raise skills.SkillFailed("Invalid world-space tool waypoints")
    limits = env.task.config.get("skill_limits", {})
    cap = tool_speed_cap(env.task.config)
    if not math.isfinite(speed_mps) or not 0 < speed_mps <= cap or not math.isfinite(hold_s) or not 0 <= hold_s <= 10:
        raise skills.SkillFailed(f"Tool speed must be (0,{cap:g}] m/s and hold [0,10] s")
    side = next((s for s, (name, _) in env.held.items() if name == object), None)
    if side is None:
        raise skills.SkillFailed("move_tool requires the named object to be grasped first")
    pose = env.backend.object_matrix(object)
    orientation = np.asarray(orientation_wxyz if orientation_wxyz is not None else matrix_to_quat(pose[:3, :3]), float)
    if orientation.shape != (4,) or not np.isfinite(orientation).all() or np.linalg.norm(orientation) < 1e-8:
        raise skills.SkillFailed("Invalid tool quaternion")
    orientation /= np.linalg.norm(orientation)
    points = [pose[:3, 3].tolist(), *points.tolist()]
    # Opt-in per task (skill_limits.tool_shape_steps): shape the arm and waist targets and stream the
    # IK from the commanded posture, the existing remedy for the lightly damped ~6.4 Hz torso mode
    # (skills._Shaper), and turn the tool to the requested orientation along the move instead of
    # in its first control step. Fast tool strokes excite the mode otherwise: the measured
    # xylophone tip rang +-2 cm at ~6 Hz across its key's front edge.
    shape_steps = int(limits.get("tool_shape_steps", 0))
    turn = lambda progress: orientation.tolist()
    if shape_steps:
        skills._start_shaping(env, side, shape_steps)
        from persona_robot_bench.control import motion
        start = np.asarray(matrix_to_quat(pose[:3, :3]), float)
        # Only a real re-orientation is spread along the move: starting every stroke from the
        # measured (ringing) orientation would feed the swing back into the command.
        if abs(float(start @ orientation)) < math.cos(0.1):
            turn = lambda progress: [float(v) for v in motion.slerp(start, orientation, progress)]
    skills._carry(env, side, points, speed_mps, turn, tolerance=.02, commanded_seed=bool(shape_steps))
    for _ in range(int(math.ceil(hold_s * 30))):
        skills._tick(env)
    env.recorder.event(env.elapsed, "model_tool_motion", object=object, waypoints=waypoints,
                       speed_mps=speed_mps, hold_s=hold_s)


def set_tool_joint(env, object, value, duration_s=.6):
    """Command the authored single sliding-tool drive; never write a jaw pose."""
    import numpy as np
    from persona_robot_bench.control import skills
    setting = env.task.config.get("sliding_tools", {}).get(object)
    if setting is None or not math.isfinite(value) or not setting["limits_m"][0] <= value <= setting["limits_m"][1]:
        raise skills.SkillFailed("Tool joint target is outside its authored limits")
    if not math.isfinite(duration_s) or not 0 < duration_s <= 5:
        raise skills.SkillFailed("Tool drive duration must be (0,5] seconds")
    articulation = env.backend.adapter.sliding_articulations[object]
    if len(articulation.dof_names) != 1:
        raise RuntimeError("Sliding-tool articulation does not have its authored single joint")
    articulation.set_dof_position_targets(np.asarray([[value]], dtype=np.float32))
    for _ in range(int(math.ceil(duration_s * 30))):
        skills._tick(env)
    env.recorder.event(env.elapsed, "model_tool_drive", object=object, value=value, duration_s=duration_s)


def paired(row, first, second):
    return ((matching_path(row["actor0"], first) and matching_path(row["actor1"], second))
            or (matching_path(row["actor1"], first) and matching_path(row["actor0"], second)))


def hand_actor(path):
    return path.startswith("/World/Robot/") and any(x in path.lower() for x in ("hand", "finger", "thumb", "index", "middle"))


class SlidingJawView:
    """Read the actual jaw link; reset its DOF instead of writing a non-root pose."""
    def __init__(self, measured, root_body, articulation, setting):
        self.measured, self.root_body, self.articulation, self.setting = measured, root_body, articulation, setting

    def get_world_poses(self):
        return self.measured.get_world_poses()

    def get_velocities(self):
        return self.measured.get_velocities()

    def _single_dof(self):
        if len(self.articulation.dof_names) != 1:
            raise ValueError("Tong reset expects the authored single prismatic DOF")

    def set_world_poses(self, positions, orientations):
        import numpy as np
        from scripts.task_kit import rotation
        self._single_dof()
        p, q = self.root_body.get_world_poses()
        p = np.asarray(p.numpy() if hasattr(p, "numpy") else p)[0]
        q = np.asarray(q.numpy() if hasattr(q, "numpy") else q)[0]
        requested_q = np.asarray(orientations)[0]
        if not (np.allclose(q, requested_q, atol=1e-5, rtol=0) or np.allclose(q, -requested_q, atol=1e-5, rtol=0)):
            raise ValueError("Requested tong-jaw rotation is not representable by its prismatic joint")
        local = np.asarray(rotation(q.tolist())).T @ (np.asarray(positions)[0] - p)
        offset = self.setting["initial_offset"]
        if not np.allclose(local[1:], offset[1:], atol=1e-5, rtol=0):
            raise ValueError("Requested tong-jaw translation leaves its authored prismatic axis")
        value = float(local[0] - offset[0])
        low, high = self.setting["limits_m"]
        if not low - 1e-6 <= value <= high + 1e-6:
            raise ValueError("Requested tong-jaw reset exceeds its authored joint limits")
        self.articulation.set_dof_positions(np.asarray([[value]], dtype=np.float32))

    def set_velocities(self, linear_velocities, angular_velocities):
        import numpy as np
        self._single_dof()
        if not (np.allclose(linear_velocities, 0) and np.allclose(angular_velocities, 0)):
            raise ValueError("Only the zero-velocity jaw reset is supported")
        self.articulation.set_dof_velocities(np.zeros((1, 1), dtype=np.float32))


class ContactEvents:
    """Pure deterministic event reducer; never reads reference goals/templates."""
    # Contact reports may skip a physics step while a pen is sliding. A deliberate
    # lift takes about 0.5 s. Bridge shorter gaps and retain measured contact points.
    STROKE_BRIDGE_S = 0.08

    def __init__(self, folder, config):
        self.folder, self.config = folder, config
        self.dt = float(config["physics_dt"])
        self.paths = {name: body["prim_path"] for name, body in config["objects"].items()}
        self.events, self.strikes, self.strike_provenance = [], [], []
        self._event_keys, self._deposited = set(), set()
        self._stroke = None
        self._released, self._last_strike = True, -math.inf
        self.steps = -1

    def _append(self, event):
        key = json.dumps(event, sort_keys=True, allow_nan=False)
        if key not in self._event_keys:
            self._event_keys.add(key)
            self.events.append(event)

    def _close_stroke(self):
        if self._stroke and len(self._stroke["points"]) >= 2:
            stroke = self._stroke
            self._append({"type": "stroke", "time": stroke["time"], "end_time": stroke["last_time"],
                          "points": stroke["points"], "force_n": max(stroke["forces"])})
        self._stroke = None

    def observe(self, frame):
        step, time = frame["step"], frame["time_s"]
        if type(step) is not int or step != self.steps + 1 or not math.isfinite(time) or abs(time - step * self.dt) > 1e-8:
            raise ValueError("Contact trace must cover consecutive physics ticks from zero")
        self.steps = step
        state, contacts = frame["sample"]["objects"], frame["contacts"]
        if abs(frame["sample"]["time"] - time) > 1e-8:
            raise ValueError("Pose/contact sample clocks disagree")
        if not isinstance(contacts, list):
            raise ValueError("Measured contact list is missing")
        for row in contacts:
            if row["step"] != step or abs(row["time_s"] - time) > 1e-8:
                raise ValueError("Contact/sample physics clocks disagree")
            if any(not isinstance(row[key], str) or not row[key].startswith("/") for key in ("actor0", "actor1")):
                raise ValueError("Contact actor paths are missing")
            for key in ("position", "normal", "impulse_ns"):
                if len(row[key]) != 3 or not all(math.isfinite(float(v)) for v in row[key]):
                    raise ValueError("Malformed measured contact vector")
            if not math.isfinite(row["force_n"]) or row["force_n"] < 0:
                raise ValueError("Malformed measured contact force")
            measured_force = math.sqrt(sum(value * value for value in row["impulse_ns"])) / self.dt
            if not math.isclose(row["force_n"], measured_force, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError("Contact force does not match measured impulse/dt")
            projected = abs(sum(a * b for a, b in zip(row["impulse_ns"], row["normal"]))) / self.dt
            if not math.isfinite(row["normal_force_n"]) or not math.isclose(row["normal_force_n"], projected,
                                                                          rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError("Contact normal force does not match projected native impulse/dt")
            if abs(math.sqrt(sum(v * v for v in row["normal"])) - 1) > .01:
                raise ValueError("Measured contact normal is not a unit vector")
        if self.folder == "tree_drawing":
            pen = [row for row in contacts if paired(row, self.paths["pen"], "/World/Paper") and row["normal_force_n"] > 0]
            if pen:
                weight = sum(row["normal_force_n"] for row in pen)
                point = [sum(row["position"][i] * row["normal_force_n"] for row in pen) / weight for i in range(3)]
                if self._stroke is None:
                    self._stroke = {"time": time, "last_time": time, "points": [], "forces": []}
                self._stroke["last_time"] = time
                self._stroke["points"].append(point)
                self._stroke["forces"].append(weight)
            elif self._stroke is not None and time - self._stroke["last_time"] <= self.STROKE_BRIDGE_S + 1e-9:
                pass  # contact-report flicker inside a stroke; keep the open stroke alive
            else:
                self._close_stroke()
        elif self.folder == "part_retrieval":
            for row in contacts:
                if row["force_n"] <= 0:
                    continue
                for body, tool in (("tongs", "tongs"), ("tongs_jaw", "tongs"), ("scoop", "scoop")):
                    if paired(row, self.paths[body], self.paths["part"]):
                        self._append({"type": "tool_contact", "time": time, "tool": tool, "object": "part",
                                      "force_n": row["force_n"], "normal": ActorContactLedger.normal_towards(row, state["part"]["position"]),
                                      "position": list(row["position"])})
                if paired(row, self.paths["part"], "/World/ReceivingTray"):
                    self._append({"type": "support_contact", "time": time, "body": "part", "other": "receiving_tray",
                                  "force_n": row["force_n"], "position": list(row["position"])})
        elif self.folder == "workstation_cleanup":
            items = self.config["behavior"]["screws"] + self.config["behavior"]["chips"]
            for row in contacts:
                if row["force_n"] <= 0:
                    continue
                for name in items:
                    path = self.paths[name]
                    if paired(row, path, self.paths["brush"]):
                        tool = "brush"
                    elif ((matching_path(row["actor0"], path) and hand_actor(row["actor1"]))
                          or (matching_path(row["actor1"], path) and hand_actor(row["actor0"]))):
                        tool = "gripper"
                    else:
                        tool = None
                    if tool:
                        self._append({"type": "tool_contact", "time": time, "tool": tool, "object": name,
                                      "force_n": row["force_n"], "normal": ActorContactLedger.normal_towards(row, state[name]["position"]),
                                      "position": list(row["position"])})
                    for destination in ("storage", "trash", "recycle"):
                        region = self.config["regions"][destination]
                        position = state[name]["position"]
                        key = (name, destination)
                        inside = all(region["min_xy"][i] <= position[i] <= region["max_xy"][i] for i in (0, 1))
                        if key not in self._deposited and inside and paired(row, path, "/World/Bins/" + destination):
                            self._deposited.add(key)
                            self._append({"type": "deposit", "time": time, "object": name,
                                          "destination": destination, "position": list(position)})
        elif self.folder == "xylophone_performance":
            mallet = self.paths["mallet"]
            active, forces = set(), {}
            fingers = {"left": set(), "right": set()}
            for row in contacts:
                for note in self.config["notes"]:
                    if paired(row, mallet, "/World/Xylophone/Key_" + note):
                        active.add(note)
                        normal_force = row["normal_force_n"]
                        forces[note] = forces.get(note, 0.) + normal_force
                for actor, other in ((row["actor0"], row["actor1"]), (row["actor1"], row["actor0"])):
                    if matching_path(other, mallet) and hand_actor(actor) and row["normal_force_n"] > 0:
                        for side in fingers:
                            fingers[side].update(finger for finger in ("thumb", "index", "middle")
                                                 if f"{side}_hand_{finger}_" in actor)
            if not active:
                self._released = True
            native_grasp = any("thumb" in group and bool(group & {"index", "middle"}) for group in fingers.values())
            assisted = "mallet" in frame.get("assisted_grasps", [])
            if native_grasp or assisted:
                cfg = self.config["evaluation"]
                if self._released and time - self._last_strike >= cfg["debounce_s"]:
                    # Simultaneous different keys are all retained, making the
                    # unchanged melody evaluator reject an ambiguous chord.
                    accepted = [(note, forces[note]) for note in sorted(active) if forces[note] >= cfg["min_force_n"]]
                    for note, force in accepted:
                        self.strikes.append({"time_s": time, "note": note, "normal_force_n": force,
                                             "contact": True, "mallet_grasped": True,
                                             "released_since_previous": True})
                        self.strike_provenance.append({"step": step, "note": note,
                                                      "grasp_kind": "native_bilateral_contacts" if native_grasp else "explicit_backend_assisted_grasp"})
                    if accepted:
                        self._released, self._last_strike = False, time

    def result(self):
        # Include the actually observed part of a stroke still touching paper
        # at episode end; no unobserved endpoint or future release is invented.
        current = copy.deepcopy(self)
        current._close_stroke()
        return {"events": sorted(current.events, key=lambda event: event["time"]),
                "strikes": current.strikes, "strike_provenance": current.strike_provenance}


def _smoothstep(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


def _temporal_stroke_span(points, speed, key_top, zc, lift, press):
    """(strike tick, finish tick) of a stroke polyline on the 30 Hz skill clock: the walk
    replicates motion.segment_durations' 0.15 s per-leg floor streamed through
    motion.interpolate's smoothstep, as skills._carry drives it. The strike is the first
    tick the mallet bottom passes below the key top after having been more than 5 mm above
    it (a release); the finish is the first tick past the polyline's total duration."""
    durations = [max(0.15, float(np.linalg.norm(np.subtract(b, a))) / speed)
                 for a, b in zip(points, points[1:])]
    total = sum(durations)
    bottoms = [p[2] + zc for p in points]
    strike = finish = None
    above = bottoms[0] > key_top + 0.005
    t = 0.0
    for tick in range(1, 97):
        t += 1.0 / 30
        if finish is None and t > total:
            finish = tick
        walked = t
        for d, a, b in zip(durations, bottoms, bottoms[1:]):
            if walked <= d:
                bottom = a + (b - a) * _smoothstep(walked / d)
                break
            walked -= d
        else:
            bottom = bottoms[-1]  # past the end: interpolate holds the last point
        if bottom > key_top + 0.005:
            above = True
        elif above and strike is None:
            strike = tick
        if strike is not None and finish is not None:
            break
    return strike, finish


def adapter_namespace(folder):
    if folder not in SUPPORTED:
        raise ValueError("Unsupported temporal contact task")
    import numpy as np
    native = importlib.import_module(f"tasks.{folder}.task_logic")
    config, dt = native.CONFIG, float(native.CONFIG["physics_dt"])
    is_music = folder == "xylophone_performance"
    array = f"native/{folder}/contacts_json"

    def initial_robot_state(joint_names):
        patterns = native.read_config("robot.json")["home_joint_positions_rad"]
        joints = {name: next((float(v) for pattern, v in reversed(list(patterns.items())) if re.fullmatch(pattern, name)), 0.)
                  for name in joint_names}
        x, y, z = config["robot_mount"]["position"]
        w, _, _, qz = config["robot_mount"]["orientation_wxyz"]
        return {"joint_positions": joints, "base": {"x": x, "y": y, "pelvis_z": z, "yaw": 2 * math.atan2(qz, w), "pitch": 0.}}

    def reference_state(persona):
        state = copy.deepcopy(native.reference_state(persona))
        if is_music:
            state["_strikes"] = copy.deepcopy(native.read_config("strike_fixtures.json")[persona])
        else:
            fixture = native.read_config("synthetic_evidence.json")["states"][persona]
            state["_evidence"] = copy.deepcopy(fixture["_evidence"])
        state["_synthetic_fixture"] = True
        return state

    def evaluate(state, persona, require_contacts=True):
        if require_contacts and (state.get("_synthetic_fixture") or state.get("_evidence", {}).get("origin") == "synthetic_fixture"):
            raise ValueError("Synthetic fixture cannot enter runtime temporal scoring")
        return native.evaluate(state, persona, require_contacts=require_contacts)

    def expert_plan(persona):
        """Native contact strokes per task.
        xylophone_performance: pick the mallet, then strike each scored note once. The mallet
        is held as a seesaw — along +Y with the wide face down (Ry(90deg)) and the far end
        dipped 20 deg (Rx(-tilt)) — so the pressed end rests on a key while the hand stays
        over the table front, within the anchored G1's reach for every key the two melodies
        need (probe: position error <= 3 mm at the press and hover poses, C..A, B 4.7 cm —
        unused by either persona). Each note is a tap: the end enters its key over the
        key's own front edge, sinks a few mm into the top and retreats at once in front of
        the key fronts, where it also travels between keys; the release before each strike
        is that retreat. Each stroke's hold pads its strike-to-strike interval into the
        scored window under the 0.15 s per-leg floor (motion.segment_durations),
        modelled by _temporal_stroke_span."""
        if folder == "xylophone_performance":
            from persona_robot_bench.kinematics import matrix_to_quat
            prefs = native.PERSONAS[persona]["preferences"]
            notes = list(prefs["notes"])
            durations = [float(d) for d in prefs["durations_beats"]]
            beat = float(prefs["beat_s"])
            half_y = float(config["objects"]["mallet"]["size"][1]) / 2
            half_z = float(config["objects"]["mallet"]["size"][2]) / 2
            tilt = math.radians(20.0)
            ca, sa = math.cos(tilt), math.sin(tilt)
            rm = np.array([[1., 0., 0.], [0., ca, sa], [0., -sa, ca]]) @ \
                np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
            orientation = [float(v) for v in matrix_to_quat(rm)]
            # Key_<note> cube translates: x -0.24..0.24 step 0.08, top z 0.85, centred at
            # y 0.16 with stepped +Y front edges 0.040 (C) .. 0.076 (B) — the keys shorten
            # toward B like a real xylophone, so each key's playable top starts at its own
            # front edge (tasks/xylophone_performance/scenes/xylophone_performance.usda).
            key_x = {note: -0.24 + 0.08 * i for i, note in enumerate(config["notes"])}
            front_y = {note: 0.040 + 0.006 * i for i, note in enumerate(config["notes"])}
            speed = tool_speed_cap(config)
            key_top, lift, press, inset = 0.85, 0.02, 0.003, 0.02
            tip_y = float((rm @ np.array([0., half_y, 0.]))[1])
            zc = float((rm @ np.array([0., half_y, -half_z]))[2])
            # Every stroke aims the 25 mm end face at its key's centre line (17.5 mm of key
            # top on each side). The earlier gap-biased aims put 12 mm of the face over the
            # 20 mm inter-key gap; the measured native run (n-r3-xylo-b) shows the dipped end
            # wedging into that gap and reporting two keys in one physics frame at ~10^3 N.
            # Each stroke is a tap: the end enters its key over the key's own front edge,
            # sinks 3 mm into the top and at once retreats over the same front edge, raised,
            # where it waits out the beat. The modelled contact (0.07 s) is shorter than
            # debounce_s, so a contact flicker cannot score twice, and a resting press no
            # longer fights the assisted grasp (pressed holds measured held_drift p95
            # 11-14 mm against the 10 mm faithfulness limit, native1/native2). Travel
            # between keys runs in front of the stepped key fronts. The one long skip
            # (Twinkle's C->G, 0.32 m inside a one-beat window) cuts its landing corner
            # 5 cm at twice the lift so its legs still fit the beat; its take-off is a
            # plain retreat, since a retreat that also travelled sideways re-struck its
            # key (native, A seed 102). A deeper, wider-cut landing is slower, not faster:
            # the sagging end bumps the key's front face and climbs on 0.08 s late.
            clear = 0.02

            def sub_beat_repeat(i):
                return 0 < i < len(notes) and notes[i - 1] == notes[i] and durations[i - 1] < 1

            def long_skip(i):
                return 0 < i < len(notes) and abs(key_x[notes[i]] - key_x[notes[i - 1]]) > 0.09

            def stroke(i):
                """Waypoints of stroke i from the previous stroke's retreat point. A sub-beat
                same-key repeat (Ode to Joy's D->D, window 0.1875-0.3125 s) is tick-tight:
                it follows the tap before it without a hold and sinks 12 mm, so its strike
                falls earlier in its press leg. (A lower retreat before the repeat is slower,
                not faster: measured natively, native3, the sagging end bumps the key's
                front face on the way back in and the repeat lands 0.33-0.41 s late.)"""
                note, x = notes[i], key_x[notes[i]]
                front = front_y[note] - clear - tip_y
                depth = 0.012 if sub_beat_repeat(i) else press
                points = []
                if i and notes[i - 1] != note:
                    side = math.copysign(1.0, x - key_x[notes[i - 1]])
                    cut, rise = (0.05, 2 * lift) if long_skip(i) else (0.0, lift)
                    points.append([x - side * cut, min(front, front_y[notes[i - 1]] - clear - tip_y),
                                   key_top + rise - zc])
                points.append([x, front_y[note] + inset - tip_y, key_top - depth - zc])
                points.append([x, front, key_top + lift - zc])
                return points

            start = [key_x[notes[0]], front_y[notes[0]] - clear - tip_y, key_top + lift - zc]
            strokes, spans = [], []
            for i in range(len(notes)):
                strokes.append(stroke(i))
                previous = strokes[i - 1][-1] if i else start
                spans.append(_temporal_stroke_span([previous] + strokes[i], speed, key_top, zc, lift, press))
            # The mallet is carried slowly to the first key's front and rests there before the
            # first note: the turn from the pickup pose into the playing pose otherwise rings
            # through the first strokes (native1 A s101: C struck four times for two notes).
            actions = [{"skill": "pick", "object": "mallet", "fixed_base": True, "speed_mps": 0.3,
                        "side": "left"},
                       {"skill": "move_tool", "object": "mallet", "waypoints": [start],
                        "speed_mps": 0.15, "orientation_wxyz": orientation, "hold_s": 1.0}]
            for i, waypoints in enumerate(strokes):
                ticks = int(beat * durations[i] * 30 + 0.5)
                hold = 0.0 if i + 1 == len(notes) or sub_beat_repeat(i + 1) else max(
                    0, ticks - (spans[i][1] - spans[i][0]) - spans[i + 1][0]) / 30.0
                actions.append({"skill": "move_tool", "object": "mallet", "waypoints": waypoints,
                                "speed_mps": speed, "orientation_wxyz": orientation, "hold_s": hold})
            # After the last note the mallet goes back to where it was picked up and is laid
            # down there: released on a key it tips off the key front and is still sliding
            # when the episode is scored (objects_stationary, measured in n-r3-xylo).
            home = native.initial_state()["mallet"]
            hx, hy, hz = (float(v) for v in home["position"])
            actions.append({"skill": "move_tool", "object": "mallet",
                            "waypoints": [[hx, hy, hz + 0.05], [hx, hy, hz + 0.004]], "speed_mps": 0.15,
                            "orientation_wxyz": [float(v) for v in home["orientation_wxyz"]], "hold_s": 0.3})
            return actions
        if folder != "tree_drawing":
            raise ValueError(f"no expert plan for {folder}")
        raise ValueError(f"no expert plan for {folder}")

    def replay(payload):
        if not isinstance(payload, dict) or payload.get("origin") != "native_physx_actor_pair":
            raise ValueError("Native actor-pair measurement provenance is missing")
        status = payload.get("sensor_status", {})
        if (status.get("source") != "native_physx_actor_pair_contact_report"
                or status.get("subscription_attached") is not True or status.get("decoding_error") is not None):
            raise ValueError("Native contact sensor was not healthy")
        if payload.get("observed_paths") != observed:
            raise ValueError("Native contact actor coverage does not match this task")
        if abs(status.get("physics_dt", -1) - dt) > 1e-9:
            raise ValueError("Native sensor clock mismatch")
        frames = payload.get("frames")
        if not isinstance(frames, list) or len(frames) < 2:
            raise ValueError("Complete native contact/pose history is required")
        reducer = ContactEvents(folder, config)
        held = set()
        changes = [row for row in payload.get("mutations", []) if row.get("kind") == "assisted_grasp"]
        cursor = 0
        for frame in frames:
            while cursor < len(changes) and changes[cursor]["step"] < frame["step"]:
                change = changes[cursor]
                (held.add if change.get("held") else held.discard)(change["object"])
                cursor += 1
            if frame.get("assisted_grasps", []) != sorted(held):
                raise ValueError("Assisted grasp claim is not backed by recorded backend operations")
            reducer.observe(frame)
        derived = reducer.result()
        if payload.get("derived") != derived:
            raise ValueError("Stored events do not match the saved raw native contact stream")
        if not is_music:
            evidence = {"schema_version": 1, "origin": "simulator", "events": derived["events"],
                        "samples": [frame["sample"] for frame in frames]}
            native._logic.validate_evidence(evidence)
        else:
            evidence = derived["strikes"]
            for frame in frames:
                native._logic.validate_state(frame["sample"]["objects"])
        return evidence

    def record_episode_evidence(episode, payload, *, synthetic=False):
        if (synthetic or episode.meta.get("evaluation_fixture") or episode.meta.get("synthetic_fixture")
                or episode.meta.get("physics") is not True or episode.meta.get("scope") != "runtime"):
            raise ValueError("Only measured physics episodes may save temporal contact evidence")
        replay(payload)
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        episode.arrays[array] = np.frombuffer(encoded, dtype=np.uint8).copy()
        episode.meta["native_evidence"] = {"array": array, "source": "native_physx_actor_pair_contact_report",
                                          "sample_hz": 1 / dt, "synthetic_fixture": False,
                                          "controller": "unchanged_generic_privileged_object_goal_expert",
                                          "grasp_provenance": "native contacts or explicitly logged backend assisted grasp; no inferred grasp from proximity",
                                          "stroke_reduction": "normal-force-weighted native contact positions; force is the peak per-step sum of projected normal impulse/dt"}

    def decode(episode):
        if (episode.meta.get("evaluation_fixture") or episode.meta.get("synthetic_fixture")
                or episode.meta.get("physics") is not True or episode.meta.get("scope") != "runtime"):
            raise ValueError("Measured runtime evidence is required")
        values = episode.arrays.get(array)
        if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype != np.uint8:
            raise ValueError("Native temporal contact array is missing")
        return json.loads(values.tobytes().decode())

    def with_evidence(state, episode):
        payload = decode(episode)
        evidence = replay(payload)
        final = payload["frames"][-1]["sample"]["objects"]
        for name in config["objects"]:
            for field in ("position", "orientation_wxyz"):
                actual, expected = state[name][field], final[name][field]
                error = max((abs(a - b) for a, b in zip(actual, expected)), default=math.inf)
                if field == "orientation_wxyz":
                    error = min(error, max((abs(a + b) for a, b in zip(actual, expected)), default=math.inf))
                if len(actual) != len(expected) or error > 1e-6:
                    raise ValueError("Native contact trace does not end at the scored object state")
        result = copy.deepcopy(state)
        result["_strikes" if is_music else "_evidence"] = evidence
        return result

    def execution_audit(episode):
        payload = decode(episode)
        replay(payload)
        frames = payload["frames"]
        end = float(episode.time[-1]) if len(episode.time) else math.inf
        return {"checks": {"dense_measured_native_trace": True,
                           "native_trace_covers_episode": frames[-1]["time_s"] >= end - 1.5 * dt,
                           "native_contact_sensor_healthy": True},
                "metrics": {"frames": len(frames), "raw_contacts": sum(len(frame["contacts"]) for frame in frames),
                            "assisted_grasp_disclosed": any(frame.get("assisted_grasps") for frame in frames),
                            "mutations": payload.get("mutations", [])}}

    extras = (["/World/Xylophone/Key_" + note for note in config["notes"]] if is_music else
              {"tree_drawing": ["/World/Paper"], "part_retrieval": ["/World/ReceivingTray"],
               "workstation_cleanup": ["/World/Bins/" + name for name in ("storage", "trash", "recycle")]}[folder])
    observed = [body["prim_path"] for body in config["objects"].values()] + extras

    def before_physics_setup(stage):
        from pxr import Usd, UsdPhysics
        for path in observed:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                raise ValueError(f"Missing contact instrumentation geometry: {path}")
            if not any(child.HasAPI(UsdPhysics.CollisionAPI) for child in Usd.PrimRange(prim)):
                raise ValueError(f"No physical collider in required actor subtree: {path}")

    def isaac_adapter(persona="A"):
        previous = sys.modules.get("task_logic")
        sys.modules["task_logic"] = native
        try:
            module = importlib.import_module(f"tasks.{folder}.isaac_task")
        finally:
            if previous is None:
                sys.modules.pop("task_logic", None)
            else:
                sys.modules["task_logic"] = previous
        from scripts.task_kit_isaac import PersonalizedTask as LightState, read_pose, as_numpy

        class MeasuredContactsTask(module.PersonalizedTask):
            def __init__(self, persona):
                super().__init__(persona)
                import omni.usd
                self.stage = omni.usd.get_context().get_stage()
                self.ledger = ActorContactLedger(self.stage, observed, dt)
                self.frames, self.mutations, self.assisted_grasps = [], [], set()
                self._audit_active, self.step_index = False, 0
                self.reducer = ContactEvents(folder, config)
                if is_music:
                    from isaacsim.core.experimental.prims import RigidPrim
                    self.base = RigidPrim("/World/Robot/pelvis")
                if folder == "part_retrieval":
                    self.articulated.update(self.sliding_articulations)
                    for name, setting in config["sliding_tools"].items():
                        jaw = setting["jaw"]
                        self.objects[jaw] = SlidingJawView(self.objects[jaw], self.objects[name],
                                                          self.sliding_articulations[name], setting)

            def object_state(self):
                if folder == "part_retrieval":
                    # This articulation has a sliding jaw, not fold_joints.
                    return {name: {"position": read_pose(prim)[0], "orientation_wxyz": read_pose(prim)[1]}
                            for name, prim in self.objects.items()}
                return super().object_state() if is_music else LightState.object_state(self)

            def begin_benchmark_reset(self):
                self.frames, self.mutations, self.assisted_grasps = [], [], set()
                self._audit_active, self.step_index = False, 0
                self.reducer = ContactEvents(folder, config)

            def start_benchmark_audit(self):
                self._audit_active = True

            def benchmark_mutation(self, kind, **details):
                if self._audit_active:
                    self.mutations.append({"step": self.step_index, "kind": kind, **details})
                    if kind == "assisted_grasp":
                        operation = self.assisted_grasps.add if details.get("held") else self.assisted_grasps.discard
                        operation(details["object"])

            def before_step(self, physics_dt):
                if abs(physics_dt - dt) > 1e-9:
                    raise ValueError("Native contact timestep changed")
                self.ledger.begin_step(self.step_index + 1)

            def record_step(self, physics_dt, phase="policy", targets=None):
                if physics_dt == 0:
                    self.frames, self.step_index = [], 0
                    self.reducer = ContactEvents(folder, config)
                    self.ledger.begin_step(0)
                elif abs(physics_dt - dt) <= 1e-9:
                    self.step_index += 1
                else:
                    raise ValueError("Native contact timestep changed")
                sample = {"time": self.step_index * dt, "objects": self.object_state(),
                          "joints": dict(zip(self.robot.dof_names, as_numpy(self.robot.get_dof_positions())[0].tolist())),
                          "robot_position": read_pose(self.base)[0]}
                frame = {"step": self.step_index, "time_s": self.step_index * dt, "sample": sample,
                         "contacts": self.ledger.observations(), "assisted_grasps": sorted(self.assisted_grasps)}
                self.reducer.observe(frame)
                self.frames.append(copy.deepcopy(frame))

            def benchmark_evidence(self):
                return {"origin": "native_physx_actor_pair", "frames": copy.deepcopy(self.frames),
                        "derived": self.reducer.result(), "sensor_status": self.ledger.status(),
                        "observed_paths": list(observed),
                        "mutations": copy.deepcopy(self.mutations)}

        return MeasuredContactsTask(persona)

    from persona_robot_bench.native_action_schema import action_schema, choice, POSITIVE
    vector = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    schemas = [action_schema("move_tool", {"object": choice(*config["objects"]),
                "waypoints": {"type": "array", "items": vector, "minItems": 1, "maxItems": 32}},
                {"speed_mps": POSITIVE,
                 "orientation_wxyz": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                 "hold_s": {"type": "number", "minimum": 0}})]
    handlers = {"move_tool": move_tool}
    if config.get("sliding_tools"):
        schemas.append(action_schema("set_tool_joint", {"object": choice(*config["sliding_tools"]),
                        "value": {"type": "number"}}, {"duration_s": POSITIVE}))
        handlers["set_tool_joint"] = set_tool_joint

    return {"CONFIG": config, "PERSONAS": native.PERSONAS, "ROOT": native.ROOT,
            "read_config": native.read_config, "initial_state": native.initial_state,
            "seeded_initial_state": lambda seed: copy.deepcopy(native.initial_state()),
            **({"expert_plan": expert_plan} if folder == "xylophone_performance" else {}),
            "reference_state": reference_state, "initial_robot_state": initial_robot_state,
            "make_observation": native.make_observation, "evaluate": evaluate,
            "FIXED_BASE": True, "BENCHMARK_SETTLE_STEPS": 30,
            "before_physics_setup": before_physics_setup, "isaac_adapter": isaac_adapter,
            "record_episode_evidence": record_episode_evidence, "with_evidence": with_evidence,
            "execution_audit": execution_audit, "skill_handlers": handlers,
            "external_action_schemas": schemas}

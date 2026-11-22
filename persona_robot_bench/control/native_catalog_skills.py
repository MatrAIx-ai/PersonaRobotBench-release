"""Task-native contact skills that command robot drives through the shared recorder."""
import importlib
import math

import numpy as np

from ..kinematics import pose_matrix


def press_button(env, button, max_duration_s=20.0):
    """Physically press a model-selected speaker cap, then retract.

    The primitive only commands robot joints. The native contact ledger and cap
    displacement sensors are sampled by IsaacBackend at every physics step.
    """
    from .skills import SkillFailed
    if env.task.key != "painter_speaker_volume":
        raise SkillFailed("press_button is only supported for painter_speaker_volume")
    if not env.backend.physics:
        raise SkillFailed("native button contacts require the Isaac physics backend")
    if button not in ("volume_down", "volume_up"):
        raise SkillFailed("unknown speaker button")
    if not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 60:
        raise SkillFailed("max_duration_s must be in (0, 60]")
    from painter_speaker_volume.controller import SpeakerPolicy
    policy = SpeakerPolicy(env.backend.adapter, button=button)
    start = env.elapsed
    while not policy.done and env.elapsed - start < max_duration_s:
        if env.done:
            raise TimeoutError
        command = policy.step(env.backend.adapter.observations(), 1.0 / 30)
        env._apply(joints=command["joint_targets_rad"])
    env.recorder.event(env.elapsed, "native_button_motion", button=button,
                       selection=policy.selection, ik_reports=policy.ik_reports,
                       phases=policy.phase_history)
    if not policy.done:
        raise SkillFailed("button motion exceeded its action time budget")


def _push(env, task, calibration, controls, max_duration_s, **record):
    """Run a contributed package's own push controller (Tasks 109-111) until it completes.

    It returns joint targets only; the caps move by native contact, and the package
    adapter samples cap travel and PhysX contacts at every physics step. The controller
    names its calibrated stroke profiles by user; `calibration` selects one.
    """
    from .skills import SkillFailed
    if env.task.config.get("scene_name") != task:
        raise SkillFailed(f"this push skill is only supported for {task}")
    if not env.backend.physics:
        raise SkillFailed("native push contacts require the Isaac physics backend")
    if not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 60:
        raise SkillFailed("max_duration_s must be in (0, 60]")
    adapter = env.backend.adapter
    package = env.task.entry.folder
    kinematics = importlib.import_module(f"{package}._support.kinematics").USDJointKinematics(adapter.stage)
    controller_class = importlib.import_module(f"{package}._support.push_controller").PushController
    config = dict(env.task.config, controls=[c for c in env.task.config["controls"] if c["name"] in controls])
    controller = controller_class(adapter.robot, kinematics, config, calibration)
    start, failure = env.elapsed, None
    while not controller.done and env.elapsed - start < max_duration_s:
        if env.done:
            raise TimeoutError
        try:
            command = controller.step(adapter.observations(), 1.0 / 30)
        except RuntimeError as exc:  # the controller's own checks on the observed travel
            failure = str(exc)
            break
        env._apply(joints=command["joint_targets_rad"])
    env.recorder.event(env.elapsed, "native_push_motion", controls=list(controls), **record,
                       ik_reports=controller.ik_reports, phases=controller.phase_history)
    if failure:
        raise SkillFailed(failure)
    if not controller.done:
        raise SkillFailed("push motion exceeded its action time budget")


def push_tiles(env, tiles, max_duration_s=30.0):
    """Slide the named tiles, in board order, to the end of their guides (Task 109)."""
    from .skills import SkillFailed
    names = [c["name"] for c in env.task.config.get("controls", [])]
    if not tiles or len(set(tiles)) != len(tiles) or not set(tiles) <= set(names):
        raise SkillFailed(f"tiles must be distinct names from {names}")
    _push(env, "guided_tile_assistance", "B", tiles, max_duration_s)


def press_stamp(env, style, max_duration_s=20.0):
    """One press-hold-release cycle of the stamp platen: light_brief or firm_sustained (Task 110)."""
    from .skills import SkillFailed
    from ..native_push import STAMP_STYLES
    if style not in STAMP_STYLES:
        raise SkillFailed(f"style must be one of {sorted(STAMP_STYLES)}")
    _push(env, "stamp_press_operation", STAMP_STYLES[style], ["press"], max_duration_s, style=style)


def press_shutter(env, wait_for_readiness=False, max_duration_s=30.0):
    """Press and release the shutter once: now, or once the subject's readiness lamp is on (Task 111).
    Waiting withdraws without a press if no signal comes before the episode's last second."""
    _push(env, "portrait_shutter_timing", "B" if wait_for_readiness else "A", ["shutter"], max_duration_s,
          wait_for_readiness=bool(wait_for_readiness))


def greet(env, style, hold_s=0.6, max_duration_s=40.0):
    """Perform the greeting task's gesture: the right arm moves through the package's joint-space
    phases for `style` (wave, salute or heart) and holds each, then returns to neutral (Task 32).

    The primitive only commands robot joints at the control rate; the package adapter samples the
    measured joint positions at every physics step, and its evaluator scores that history.
    """
    from .skills import SkillFailed
    if env.task.config.get("task_type") != "greeting":
        raise SkillFailed("greet is only supported for the greeting task")
    if not env.backend.physics:
        raise SkillFailed("measured joint motion requires the Isaac physics backend")
    behavior = env.task.config["behavior"]
    styles = {cfg["preferences"]["style"]: p for p, cfg in env.task.personas.items() if "style" in cfg["preferences"]}
    if style not in styles:
        raise SkillFailed(f"style must be one of {sorted(styles)}")
    if not math.isfinite(hold_s) or not behavior["minimum_hold_s"] < hold_s <= 5.0:
        raise SkillFailed(f"hold_s must be in ({behavior['minimum_hold_s']}, 5]")
    if not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 60:
        raise SkillFailed("max_duration_s must be in (0, 60]")
    phases = behavior["gesture_phases"][styles[style]]
    rate, move_s = 30.0, 1.0
    start = env.elapsed
    measured = dict(env.backend.joint_positions())

    def tick(targets):
        if env.done or env.elapsed - start > max_duration_s:
            raise SkillFailed("gesture exceeded its action time budget")
        env._apply(joints=targets)

    for target in phases:
        begin = {j: float(measured.get(j, 0.0)) for j in target}
        steps = max(1, int(round(move_s * rate)))
        for k in range(1, steps + 1):
            s = k / steps
            s = s * s * (3 - 2 * s)  # smoothstep: the drives track without overshoot
            tick({j: begin[j] + (float(target[j]) - begin[j]) * s for j in target})
        for _ in range(int(math.ceil(hold_s * rate))):
            tick({j: float(v) for j, v in target.items()})
        measured.update(env.backend.joint_positions())
    env.recorder.event(env.elapsed, "native_gesture", style=style, phases=len(phases), hold_s=hold_s)


FORMATION_CATCH_UP_MPS = 1.2  # closing in on the formation while the person still stands (the package allows 1.6 m/s)
FORMATION_LEAD_MPS = 0.15     # how much faster than the person's pace the robot may move to hold its place beside them
HUMAN_MOVING_MPS = 0.05       # the package counts formation and pace over samples where the person moves this fast
DESTINATION_HOLD_S = 0.5      # the person has arrived once still this long past the meeting room threshold
PERSON_CLEARANCE_M = 0.55     # the base keeps this far from the person's centre (the package requires 0.35 m)


def formation_step(base_xy, target_xy, max_step_m, person_xy=None, clearance_m=PERSON_CLEARANCE_M):
    """The base's next position toward `target_xy`, at most `max_step_m` away from `base_xy`. With
    `person_xy`, a step that would come within `clearance_m` of the person slides round them instead,
    along the circle at that distance, the way that leads toward the target (to walk ahead of a person,
    the base goes round them, not through them)."""
    base, target = np.asarray(base_xy, float), np.asarray(target_xy, float)
    gap = target - base
    distance = float(np.linalg.norm(gap))
    nxt = target.copy() if distance <= max_step_m or distance < 1e-9 else base + gap * (max_step_m / distance)
    if person_xy is None:
        return nxt
    person = np.asarray(person_xy, float)
    if float(np.linalg.norm(nxt - person)) >= clearance_m:
        return nxt
    out = base - person
    radius = float(np.linalg.norm(out))
    out = out / radius if radius > 1e-9 else np.array([1.0, 0.0])
    tangent = np.array([-out[1], out[0]])
    if tangent @ gap < 0:
        tangent = -tangent
    nxt = person + out * max(clearance_m, radius) + tangent * max_step_m
    reach = float(np.linalg.norm(nxt - person))
    return person + (nxt - person) * (clearance_m / reach) if reach < clearance_m else nxt


def accompany(env, style, max_duration_s=40.0):
    """Walk with the person the way the walking_companion task's user asked: beside, ahead of or behind
    them (Task 23). Each control tick the base moves toward the user's offset from the person's measured
    position, keeping PERSON_CLEARANCE_M from them (going round them to walk ahead): at the person's
    pace (plus FORMATION_LEAD_MPS to hold its place) while they walk, faster to take its place before
    they set off (the package starts them 3 s into the episode), and it stops once both are past the
    meeting room threshold and the person stands still. The arms stay as the episode starts them: the
    corridor has nothing to clear, and folding them first would cost the two seconds the robot needs to
    get ahead of the person. The package walks the person and scores the sampled history.

    The assisted base moves at most the task's `episode.max_base_speed_mps` (1.0 m/s for this task;
    0.5 m/s by default, slower than the 0.65 and 0.85 m/s two of the users walk at).
    """
    from .skills import SkillFailed, _tick
    if env.task.config.get("task_type") != "walking_companion":
        raise SkillFailed("accompany is only supported for the walking_companion task")
    if not env.backend.physics:
        raise SkillFailed("the person only walks under the Isaac physics backend")
    behavior = env.task.config["behavior"]
    styles = {cfg["preferences"]["style"]: p for p, cfg in env.task.personas.items() if "style" in cfg["preferences"]}
    if style not in styles:
        raise SkillFailed(f"style must be one of {sorted(styles)}")
    if not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 60:
        raise SkillFailed("max_duration_s must be in (0, 60]")
    persona = styles[style]
    offset = np.asarray(behavior["offsets"][persona], float)
    pace, destination_y = float(behavior["pace_m_s"][persona]), float(behavior["destination_y"])
    dt = 1.0 / 30
    limit = float(getattr(env, "max_base_speed", FORMATION_CATCH_UP_MPS))
    start = env.elapsed
    previous = env.backend.object_matrix("human")[:2, 3].copy()
    stopped_since, moving_ticks, in_place = None, 0, 0
    while True:
        if env.done or env.elapsed - start > max_duration_s:
            raise SkillFailed("the walk exceeded its action time budget")
        human = env.backend.object_matrix("human")[:2, 3].copy()
        speed = float(np.linalg.norm(human - previous)) / dt
        previous = human
        target = human + offset
        walking = speed > HUMAN_MOVING_MPS
        step = min(pace + FORMATION_LEAD_MPS if walking else FORMATION_CATCH_UP_MPS, limit) * dt
        here = np.array([env.base["x"], env.base["y"]])
        nxt = formation_step(here, target, step, person_xy=human)
        _tick(env, env.set_base({"x": float(nxt[0]), "y": float(nxt[1]), "yaw": math.pi / 2,
                                 "pelvis_z": env.base["pelvis_z"], "pitch": 0.0}))
        if walking:
            moving_ticks += 1
            in_place += float(np.linalg.norm(target - np.array([env.base["x"], env.base["y"]]))) <= behavior["spacing_tolerance_m"]
        arrived = human[1] >= destination_y and env.base["y"] >= destination_y + offset[1] - 0.1
        if arrived and not walking:
            stopped_since = env.elapsed if stopped_since is None else stopped_since
            if env.elapsed - stopped_since >= DESTINATION_HOLD_S:
                break
        else:
            stopped_since = None
    env.recorder.event(env.elapsed, "accompanied", style=style, pace_mps=pace, offset=offset.tolist(),
                       walking_ticks=moving_ticks, in_formation=in_place)


LOOK_HOLD_S = 1.0        # the camera stays on a search location this long (the instrument needs 0.6 s of fixation)
LOOK_STANDOFF_M = (0.24, 0.28, 0.32)  # the stance's distance from the bench's edge it faces
LOOK_LEANS_DEG = (0.0, 10.0, 15.0)


def look(env, location, max_duration_s=20.0):
    """Point the head camera at one of the object search's locations (the shelf's top, the drawer's floor, the box's
    floor) and hold it there (Task 31): the robot stands in front of the bench, facing it, with the lean and waist
    pitch that bring the location's centre closest to the camera's optical axis, and holds LOOK_HOLD_S. The package
    adapter's instrument decides from the measured camera pose and the scene what was seen."""
    from .skills import SkillFailed, _tick, move_base
    from ..native_behavior_catalog import head_camera, search_locations
    from . import g1, motion, stations
    if env.task.config.get("task_type") != "object_search":
        raise SkillFailed("look is only supported for the object_search task")
    values = {name: env.backend.fixture_value(name) for name in env.task.fixture_names}
    locations = search_locations(values, env.task.config["fixtures"])
    if location not in locations:
        raise SkillFailed(f"location must be one of {sorted(locations)}")
    if not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 60:
        raise SkillFailed("max_duration_s must be in (0, 60]")
    import json
    from pathlib import Path
    mount = json.loads((Path(__file__).resolve().parents[1] / "data" / "cameras.json").read_text())["head_mount"]
    centre = locations[location][0]
    bench = env.task.config["regions"]["worktable"]
    (x0, y0), (x1, y1) = bench["min_xy"], bench["max_xy"]
    # In front of the bench facing +y, or at its left or right end facing along x: whichever centres the camera best.
    sides = [lambda d: (float(centre[0]), y0 - d, math.pi / 2),
             lambda d: (x0 - d, float(centre[1]), 0.0), lambda d: (x1 + d, float(centre[1]), math.pi)]
    model, best = g1.model(), None
    for side in sides:
      for standoff in LOOK_STANDOFF_M:
        x, y, yaw = side(standoff)
        if not stations.footprint_clear(env.task.key, x, y, g1.STANDING_PELVIS_Z):
            continue
        for lean in LOOK_LEANS_DEG:
            base = {"x": x, "y": y, "yaw": yaw, "pelvis_z": g1.STANDING_PELVIS_Z, "pitch": math.radians(lean)}
            matrix = motion.base_pose_matrix(base)
            for pitch in np.linspace(-0.2, 0.5, 15):
                q = {**env.arm.q, "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": float(pitch)}
                camera = head_camera(model.fk(q, "torso_link", matrix), mount)
                v = centre - camera[:3, 3]
                angle = math.acos(max(-1.0, min(1.0, float(v @ camera[:3, 0]) / float(np.linalg.norm(v)))))
                cost = angle + 0.002 * lean + 0.05 * abs(float(pitch))
                if best is None or cost < best[0]:
                    best = (cost, base, float(pitch), math.degrees(angle))
    if best is None:
        raise SkillFailed(f"no clear stance in front of the {location}")
    _, base, pitch, angle = best
    start = env.elapsed
    move_base(env, base["x"], base["y"], base["yaw"], base["pelvis_z"], base["pitch"])
    begin = float(env.backend.joint_positions().get("waist_pitch_joint", 0.0))
    for k in range(1, 16):  # half a second to the waist pitch
        f = k / 15
        _tick(env, {"waist_pitch_joint": begin + (pitch - begin) * f * f * (3 - 2 * f)})
    for _ in range(int(math.ceil(LOOK_HOLD_S * 30))):
        if env.done or env.elapsed - start > max_duration_s:
            raise SkillFailed("the look exceeded its action time budget")
        _tick(env, {"waist_pitch_joint": pitch})
    for k in range(1, 16):  # and upright again, for the skills that follow
        f = k / 15
        _tick(env, {"waist_pitch_joint": pitch * (1 - f * f * (3 - 2 * f))})
    env.recorder.event(env.elapsed, "looked", location=location, waist_pitch=pitch, lean_deg=math.degrees(base["pitch"]),
                       off_axis_deg=angle)


PASSAGE_HOLD_S = 0.3  # the person counts as past once beyond the line this long


def await_passage(env, object="human", beyond_y=0.8, timeout_s=30.0):
    """Hold still until `object` (the door_assistance task's person, whom the package walks through the
    door once it stands open) has passed `beyond_y` along +y and stayed there PASSAGE_HOLD_S (Task 35).
    Fails after `timeout_s`, or at once without physics, where the person never moves."""
    from .skills import SkillFailed, _tick
    if env.task.config.get("task_type") != "door_assistance":
        raise SkillFailed("await_passage is only supported for the door_assistance task")
    if object not in env.task.config["objects"]:
        raise SkillFailed(f"unknown object {object!r}")
    if not env.backend.physics:
        raise SkillFailed("the person only walks under the Isaac physics backend")
    if not math.isfinite(timeout_s) or not 0 < timeout_s <= 60:
        raise SkillFailed("timeout_s must be in (0, 60]")
    start, beyond_since = env.elapsed, None
    while True:
        if env.done or env.elapsed - start > timeout_s:
            raise SkillFailed(f"{object} did not pass y = {beyond_y:.2f} within {timeout_s:.0f} s")
        _tick(env)
        y = float(env.backend.object_matrix(object)[1, 3])
        if y >= beyond_y:
            beyond_since = env.elapsed if beyond_since is None else beyond_since
            if env.elapsed - beyond_since >= PASSAGE_HOLD_S:
                break
        else:
            beyond_since = None
    env.recorder.event(env.elapsed, "passage_awaited", object=object, beyond_y=beyond_y, waited_s=env.elapsed - start)


BRISK_HANDOVER_MPS = 0.25  # the pace the servo's joint-rate caps (HOLD_JOINT_RATE, DESCENT_JOINT_RATE) were set for
PRESENT_AT_M = 0.118  # the tool's centre ends this far from the receiver's hand: the package accepts handover_tolerance_m + 5 mm
                      # (0.125 m), and the handle's tip then stops 10.5 mm short of the receiver's palm (closer, a tool
                      # lowered a few millimetres long lands on the palm's top edge instead of between the fingers)
DESCENT_MPS = 0.15    # the tool is brought straight down into the receiver's fingers at this pace (the arm lags a little).
                      # The package's fingers start closing once the tool's centre is within 0.16 m of the hand, which
                      # from beside the person no stance can wait outside of with the palm heading right (the arm is at
                      # its reach); the adapter keeps them clear of the handle's width until the handle is between them,
                      # so the descent need not race their closing
CLEAR_ABOVE_M = 0.06  # the tool is carried to this high above the pose: the handle's underside 3.3 cm above the open
                      # fingers' top edge, within the arm's reach beside the person
FIRM_GRIP_N = 10.0       # the receiver holds the tool firmly once both fingers press it this hard (closed, about 21 N)
FIRM_GRIP_TICKS = 3      # ... for this many control ticks in a row
FIRM_GRIP_WAIT_S = 1.0   # or this long after the measured grasp, if they press less (they have closed as far as they will)
HOLD_JOINT_RATE = 0.7    # rad/s while the tool is brought above the pose and settled there (the carry's hand-off): at
                         # the full servo rate the drives' lag makes the loop hunt a centimetre either way at a few
                         # hertz, and the hand-off whips the tool
DESCENT_JOINT_RATE = 1.0  # rad/s for the descent itself: enough to keep up with DESCENT_MPS without lagging the solution


FINGER_CLEARANCE_M = 0.015  # the presenting arm stays this far from the receiver's fingers (the arm sags 1-2 cm in physics)
EDGE_AWAY_CONE_R11 = -0.99  # the presentation sweep streams orientations this deep inside the task's edge_away cone
                            # (the check wants the tool's R[1][1] < -0.85 while it is past y 0.15): the transit wanders
                            # below the commanded orientation (measured 0.1202 R[1][1] in native r3 at the _present rise
                            # t 56.17-56.67, command held -0.9600 -> measured -0.8398), so the command keeps a margin
                            # the wander cannot eat; -0.99 covers the measured wander + some tracking lag


def _receiver_fingers_box(config):
    """(lo, hi) of the box both receiver's fingers occupy, open, as the task places them."""
    boxes = []
    for name in ("receiver_left_finger", "receiver_right_finger"):
        finger = config["objects"][name]
        centre, half = np.asarray(finger["initial_position"], float), np.asarray(finger["size"], float) / 2
        boxes.append((centre - half, centre + half))
    return np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)


def _box_gap(points, box):
    """The smallest distance (m) from any of `points` to the axis-aligned `box` (0 inside it)."""
    lo, hi = box
    points = np.asarray(points, float)
    return float(np.min(np.linalg.norm(np.maximum(np.maximum(lo - points, 0.0), points - hi), axis=1)))


def _same_hemisphere(quat_wxyz, reference_wxyz):
    """`quat_wxyz`, negated if needed so that it is within a half-turn of `reference_wxyz` in quaternion space (q and
    -q are the same rotation; interpolating between a pair with a negative dot product goes the long way round)."""
    q = np.asarray(quat_wxyz, float)
    return (-q if float(np.dot(q, np.asarray(reference_wxyz, float))) < 0.0 else q).tolist()


def _r11(quat_wxyz):
    """R[1][1] of an orientation: how squarely the tool's local +Y axis (its edge) points away from the receiver,
    the quantity the task's edge_away check reads (< -0.85 while the tool is past y 0.15)."""
    _, x, _, z = (float(v) for v in quat_wxyz)
    return 1.0 - 2.0 * (x * x + z * z)


def _cone_hold(carry_q, goal_q, margin=EDGE_AWAY_CONE_R11, samples=33):
    """`carry_q` moved the least way along its slerp toward `goal_q` that keeps the whole presentation sweep inside
    the edge-away cone: sweeping from a blended orientation is sweeping the tail of the same geodesic, so blending
    monotonically shrinks the swept arc (binary-searched). Returned unchanged when the sweep already holds the cone;
    `goal_q` (the presentation orientation, R[1][1] -1.0) always holds it. The blend's joint step is paid for
    smoothly, not as one jump: the carry's step cap (`_carry_step_setting`, `_carry`'s `max_step_rad` medicine)
    spreads it over several control periods."""
    from . import motion

    def holds(q):
        return all(_r11(motion.slerp(q, goal_q, s)) < margin for s in np.linspace(0.0, 1.0, samples))

    if not holds(carry_q):
        lo, hi = 0.0, 1.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            if holds(motion.slerp(carry_q, goal_q, mid)):
                hi = mid
            else:
                lo = mid
        carry_q = motion.slerp(carry_q, goal_q, hi)
    return carry_q


def _presentation(behavior):
    """(position, orientation) of the tool's centre when presented: the handle (the tool's `handle_local_axis`)
    points at the receiver's hand, which lies toward +Y from the robot's side of the bench, and the centre stops
    `PRESENT_AT_M` short of the hand."""
    hand = np.asarray(behavior["receiver_hand"], float)
    axis = np.asarray(behavior["handle_local_axis"], float)
    goal_yaw = math.atan2(1.0, 0.0) - math.atan2(axis[1], axis[0])
    goal_q = [math.cos(goal_yaw / 2), 0.0, 0.0, math.sin(goal_yaw / 2)]
    return hand - [0.0, PRESENT_AT_M, 0.0], goal_q, goal_yaw


def _biased(env, object, desired, bias, active=True, gain=0.15, limit=0.03):
    """The pose to aim at so that the tool actually arrives at `desired`: `bias` (updated in place) accumulates the
    measured error while `active`. Under load the drives settle a few degrees short of their targets, which leaves
    a tool at the arm's reach centimetres off although the solver's pose is right; the bias takes that out. It must
    only accumulate once the joints have been commanded all the way to the solution (the caller passes `active`
    from _aim's rate limit): integrated during the transit it winds up to its limit and throws the tool past the
    pose."""
    if active:
        error = np.asarray(desired, float) - env.backend.object_matrix(object)[:3, 3]
        bias[:] = np.clip(bias + gain * error, -limit, limit)
    return np.asarray(desired, float) + bias


def _aim(env, side, tool_pose, relative, joint_rate):
    """One control tick toward the palm pose that puts the held tool at `tool_pose` (`relative`: the tool in the palm's
    frame). The pose is solved fully from several seeds and heading weights, and the solution whose resulting TOOL
    pose (palm solution composed with `relative`) is nearest is taken (tracking the current posture first, see
    below): the tool's centre sits off the grasp, so a solution that reaches the hand's point by turning the palm
    leaves the tool centimetres off. The joints move
    toward the solution at most `joint_rate` rad/s. Returns the tool's remaining error in metres (yaw weighed by the
    handle's 0.135 m lever) and whether the step was rate-limited (the joints are still in transit)."""
    from . import g1, motion, skills
    palm_target = tool_pose @ np.linalg.inv(relative)
    target, heading = (palm_target @ np.append(g1.TCP_OFFSET[side], 1.0))[:3], palm_target[:3, :3]
    base = motion.base_pose_matrix(env.base)
    want_yaw = math.atan2(tool_pose[1, 0], tool_pose[0, 0])
    candidates = []
    # Tracking first: the current posture, a few iterations, the usual heading weight. That solution stays near the
    # current posture (a jump to another posture, even rate-limited, swings the tool through the postures between:
    # metres of arm for centimetres of target). Only when it cannot get within 2 cm are other heading weights and
    # the home-seeded postures tried. Among solutions within 2 cm the posture change counts CONTINUITY_M_PER_RAD per
    # radian summed over the joints; when none is, the nearest solution is taken whatever the change (staying put in
    # a posture that cannot reach would leave the tool centimetres off for good).
    # With the task's `pick.ik_seed: commanded` the servo tracks from the joint targets, not the measured joints: the
    # lagging, ringing arm otherwise restarts each step from another posture and flips the held tool 3-7 mm per
    # sample (measured natively above the receiver's fingers, 0.25 m/s against the careful user's 0.22 m/s cap).
    current = skills._commanded(env) if skills._pick_setting(env, "ik_seed") == "commanded" else env.arm.q
    for seed, weights, iterations in ((current, (0.8,), 30), (current, (0.4, 0.1), 60),
                                      ({**current, **g1.HOME}, (0.8, 0.4, 0.1), 150)):
        for weight in weights:
            joints, _ = motion.ArmTracker(dict(seed)).solve(side, env.base, target, heading, weight,
                                                            iterations=iterations, waist=False)
            tool_fk = g1.model().fk({**current, **joints}, g1.PALM[side], base) @ relative
            yaw_error = (math.atan2(tool_fk[1, 0], tool_fk[0, 0]) - want_yaw + math.pi) % (2 * math.pi) - math.pi
            score = float(np.linalg.norm(tool_fk[:3, 3] - tool_pose[:3, 3])) + 0.135 * abs(yaw_error)
            change = sum(abs(joints[j] - current.get(j, 0.0)) for j in joints)
            candidates.append((joints, score, change))
        if min(c[1] for c in candidates) < 0.02:
            break
    close = [c for c in candidates if c[1] < 0.02]
    best = min(close, key=lambda c: c[1] + CONTINUITY_M_PER_RAD * c[2]) if close else min(candidates, key=lambda c: c[1])
    aim = best[0]
    now = {j: current.get(j, 0.0) for j in aim}
    limited = any(abs(aim[j] - now[j]) > joint_rate / 30 for j in aim)
    skills._tick(env, {j: now[j] + max(-joint_rate / 30, min(joint_rate / 30, aim[j] - now[j])) for j in aim})
    return best[1], limited


def _present(env, object, speed_mps, walk_mps=None):
    """Carry the held `object` to CLEAR_ABOVE_M above the handover pose (Task 36).

    The presentation stance the planner finds is beside the person, facing the receiver's hand, so the body
    ends up turned well away from its heading at the pick. The tool's edge must point away from the receiver
    from the moment it crosses the bench, so the tool is first turned in the hand, on the robot's side of the
    bench, by the angle the body is about to turn; the body then turns on the robot's side (slowly: the held
    tool swings with it) and walks round the bench without turning. `speed_mps` paces the arm; the walk round
    the bench may be up to 1.8 times faster (the kinematic base moves the tool cleanly) and at most 0.5 m/s.
    Returns the stance, the pose (`goal`, `goal_q`, `goal_yaw`) and the height the carry ended at (`above`).
    """
    from . import g1, motion, skills, stations
    from .skills import SkillFailed
    behavior = env.task.config["behavior"]
    goal_p, goal_q, goal_yaw = _presentation(behavior)
    # The tool is lowered the last CLEAR_ABOVE_M into the receiver's fingers at the user's pace, at most DESCENT_MPS.
    side = next((s for s, (n, _) in env.held.items() if n == object), None)
    if side is None:
        raise SkillFailed(f"{object} is not held")
    _, relative = env.held[side]
    pre_goal = goal_p + [0.0, 0.0, skills.RELEASE_HEIGHT_M]
    palm_goal = pose_matrix(pre_goal, goal_q) @ np.linalg.inv(relative)
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    tcp_goal = (palm_goal @ tcp_local)[:3]
    # The stance is planned for the point the carry ends at, CLEAR_ABOVE_M above the pose (the harder reach, at the
    # hand's height), and must also reach the pose itself with the same palm heading, the arm clear of the scene.
    tcp_above = (pose_matrix(pre_goal + [0.0, 0.0, CLEAR_ABOVE_M], goal_q) @ np.linalg.inv(relative) @ tcp_local)[:3]

    vetted = []

    fingers_box = _receiver_fingers_box(env.task.config)

    def accept(st):
        # The planner's own heading tolerance (20 degrees) is far looser than the handover's: the tool's yaw follows
        # the palm's, and a few degrees swing the handle's tip a centimetre. Both points, heading within 3 degrees,
        # and the arm clear of the scene and FINGER_CLEARANCE_M clear of the receiver's fingers (they are not in the
        # scene's static colliders; an arm that comes down on them pushes them aside before they close).
        base = stations.base_matrix(st["x"], st["y"], st["yaw"], st["pelvis_z"], st["pitch"])
        checks = [stations.reach(point, base, side, palm_goal[:3, :3]) for point in (tcp_above, tcp_goal)]
        clear = all(bool(stations.arm_clear(env.task.key, q, base, side)) for q, _, _ in checks)
        gaps = [_box_gap(g1.collision_points(q, base, (side,))[side], fingers_box) for q, _, _ in checks]
        vetted.append([round(float(st["x"]), 2), round(float(st["y"]), 2), round(math.degrees(st["yaw"])),
                       [round(float(e), 4) for _, e, _ in checks], [round(float(r), 3) for _, _, r in checks], clear,
                       [round(float(g), 3) for g in gaps]])
        return (all(error < 0.01 and rot_error < 0.05 for _, error, rot_error in checks) and clear
                and min(gaps) >= FINGER_CLEARANCE_M)

    # The stances beside the person mirror each other; the one on the holding hand's far side carries the tool in
    # without the forearm crossing the receiver's arm, so the search is biased there (through the waypoint it walks
    # to).
    waypoint_x = -1.3 if side == "right" else 1.3

    def plan():
        station = stations.plan_station(env.task.key, tcp_above, sides=(side,), rotation=palm_goal[:3, :3],
                                        prefer_xy=(waypoint_x, -0.8), accept=accept, accept_limit=30)
        if station is None:
            # No stance passes the vetting (which is stricter than the planner's own): take the planner's best; the
            # event below records what was vetted.
            station = stations.plan_station(env.task.key, tcp_above, sides=(side,), rotation=palm_goal[:3, :3],
                                            prefer_xy=(waypoint_x, -0.8))
        env.recorder.event(env.elapsed, "handover_plan", side=side,
                           tool_in_palm=[round(float(v), 3) for v in relative[:3, 3]],
                           tcp_above=[round(float(v), 3) for v in tcp_above], vetted=list(vetted),
                           station=None if station is None else [round(float(station["x"]), 3), round(float(station["y"]), 3),
                                                                 round(math.degrees(station["yaw"]), 1),
                                                                 round(float(station["pelvis_z"]), 2),
                                                                 round(float(station.get("error_m", 0.0)), 4)])
        return station

    def turn_in_hand(station):
        """Turn the tool in the hand so that, once the body faces the stance heading, its handle points at the
        receiver. The tool's centre is off the grasp centre, so it sweeps an arc: paced by that arc at `speed_mps`."""
        tool_now = motion.matrix_pose(env.backend.object_matrix(object))["orientation_wxyz"]
        turn = (goal_yaw - (station["yaw"] - env.base["yaw"]) - skills._yaw(tool_now) + math.pi) % (2 * math.pi) - math.pi
        palm = env.backend.link_pose(g1.PALM[side])
        tcp = np.asarray(env.tcp_pose(side)["position"])
        lever = max(0.05, float(np.linalg.norm(env.backend.object_matrix(object)[:3, 3] - tcp)))
        # Paced by the arc at `speed_mps`, and never faster than 0.25 rad/s: the arm reconfigures more than the
        # tool moves, and the drives overshoot a quick turn.
        steps = max(2, int(math.ceil(max(abs(turn) * lever / speed_mps, abs(turn) / 0.25) * 30)))
        for k in range(1, steps + 1):
            a = turn * k / steps
            about_z = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
            joints, _ = skills._solve(env, side, tcp, about_z @ palm[:3, :3])
            skills._tick(env, joints)

    station = plan()
    if station is None:
        raise SkillFailed("no stance presents the tool at the receiver's hand")
    turn_in_hand(station)
    # The carry-in check depends on how the tool sits in the hand: confirm the stance with the tool turned.
    confirmed = plan()
    if confirmed is None:
        raise SkillFailed("no stance presents the tool at the receiver's hand once it is turned in the hand")
    if abs((confirmed["yaw"] - station["yaw"] + math.pi) % (2 * math.pi) - math.pi) > 0.05:
        turn_in_hand(confirmed)
    station = confirmed
    # Turn the body on the robot's side of the bench while walking to a waypoint on the stance's side; the turn is
    # spread over that walk, which keeps the swinging tool slow. Then walk round the bench facing the stance heading.
    walk_cap = walk_mps if walk_mps is not None else math.inf
    # (A pace above the brisk one walks this leg at 0.75 of it: at 0.2 m/s the leg took 7 of a brisk handover's
    # 20 s of motion and, with the slow turn in the hand, held the tool's mean speed at 0.276 m/s, under the brisk
    # user's 0.28 m/s floor.)
    skills.move_base(env, waypoint_x, -0.8, station["yaw"], station["pelvis_z"], station["pitch"],
                     speed_mps=min(max(0.2, 0.75 * speed_mps), speed_mps, walk_cap))
    skills.move_base(env, station["x"], station["y"], station["yaw"], station["pelvis_z"], station["pitch"],
                     speed_mps=min(0.5, 1.8 * speed_mps, walk_cap))
    # The carry: rise, cross above the receiver's forearm to CLEAR_ABOVE_M above the pose, over the open fingers. The
    # crossing is streamed through the plain solver (the staged servo's rate-limited steps toward a far solution swing
    # the tool through the postures between), and the staged servo takes over there. (`place`'s own path would end
    # with a one-shot convergence that reads as a snap.)
    # The carry starts from the tool's pose as the hand holds it, a little tilted after the walk, and levels it on the
    # way: starting from a levelled copy would jolt the arm into un-tilting the tool in one tick. That pose is the
    # palm's with the grasp's offset (`relative`), not the tool's measured one: the tool turns a degree or two in the
    # hand over the walk, and a palm target taken from its measured pose would turn the arm by as much in one tick (a
    # jolt that shakes the tool at a quarter metre a second). The orientation is taken in the goal's hemisphere: read
    # from the scene, a yaw of -179 degrees comes as the negated quaternion of the goal's +180, and interpolated as
    # read it would spin the tool the long way round, a full turn.
    current = env.backend.link_pose(g1.PALM[side]) @ relative
    start = current[:3, 3]
    carry_q = _same_hemisphere(motion.matrix_pose(current)["orientation_wxyz"], goal_q)
    # Hold the edge-away cone through the sweep: the walked-in orientation sits a tilt away from the presentation's
    # dead centre (measured R[1][1] -0.935, ~20 degrees) and swept as measured the transit dips past the check's
    # -0.85 boundary (measured floor -0.80 natively). The blend toward the presentation orientation is bounded by
    # the carry's step cap, so it cannot whip the tool.
    carry_q = _cone_hold(carry_q, goal_q)
    above = max(start[2], pre_goal[2] + CLEAR_ABOVE_M, skills._crossing_height(env, object, carry_q, start, pre_goal),
                skills._crossing_height(env, object, goal_q, pre_goal, pre_goal))
    points = [start, np.array([start[0], start[1], above]), np.array([pre_goal[0], pre_goal[1], above])]
    speeds, orientation = skills._timed_orientation(points, [speed_mps, speed_mps], 2, carry_q, goal_q)
    inverse, tcp_local = np.linalg.inv(relative), np.append(g1.TCP_OFFSET[side], 1.0)
    durations = motion.segment_durations(points, speeds)
    total, t = sum(durations), 0.0
    step = skills._carry_step_setting(env)  # the task's opt-in carry step cap (_carry's max_step_rad medicine)
    # The stance already supplies a torso posture that reaches the presentation. Interpolate to it while the
    # arm tracks the tool: unconstrained streamed IK drifts onto both waist limits and the loaded torso catches up
    # abruptly. The arm-only servo below then keeps this planned torso posture during the descent.
    waist_start = {j: env.targets.get(j, env.arm.q.get(j, 0.0)) for j in g1.WAIST}
    while True:
        t += 1.0 / 30
        point, finished = motion.interpolate(points, durations, t)
        palm_target = pose_matrix(point, orientation(min(t / total, 1.0))) @ inverse
        progress = motion.smoothstep(min(t / total, 1.0))
        waist = {j: q + progress * (station["q"].get(j, 0.0) - q) for j, q in waist_start.items()}
        env.arm.q.update(skills._commanded(env))
        env.arm.q.update(waist)
        joints, _ = env.arm.solve(side, env.base, (palm_target @ tcp_local)[:3], palm_target[:3, :3],
                                  rotation_weight=0.8, waist=False, tolerance=skills.STREAM_TOLERANCE)
        joints.update(waist)
        if step is not None:
            skills._spread(env, joints, step)
        skills._tick(env, joints)
        if finished:
            break
    # Aligning above the pose and coming down into the fingers are the caller's: it watches the receiver's fingers.
    return {"station": station, "goal": pre_goal, "goal_q": goal_q, "goal_yaw": goal_yaw, "above": above}


CALM_TICKS = 6  # the drives have settled on a command this many ticks after the joints were last rate-limited
YAW_BIAS_LIMIT_RAD = math.radians(10.0)
CONTINUITY_M_PER_RAD = 0.03  # _aim: a candidate posture's distance from the current one counts this much per radian


def _approach(env, object, side, relative, stages, goal_q, goal_yaw, stop, timeout_s, timeout_reason, log=None,
              stage_limit_s=4.0):
    """Servo the held `object` through `stages`, each (name, target position, tolerance_m, yaw_tolerance_deg, planar,
    ramp_mps, joint_rate): a stage ends when the tool is within its tolerance (in the plane only, if `planar`) and
    its yaw within the yaw tolerance of `goal_yaw`, or after `stage_limit_s`, by when it must be within 2 cm in the
    plane (else SkillFailed: the tool is not brought down among the receiver's fingers misaligned). The last stage is
    held until `stop()` is true; after `timeout_s` SkillFailed(`timeout_reason`). Each stage's target is approached
    along a straight ramp at its `ramp_mps` (a target that jumps centimetres makes the solver choose another posture,
    which swings the tool), the joints at most `joint_rate` rad/s. The bias (_biased) accumulates only once the
    joints have been commanded all the way to the solution for CALM_TICKS (the drives lag the command by a few ticks;
    integrated earlier it winds up)."""
    from . import skills
    from .skills import SkillFailed
    start = env.elapsed
    tick, stage, stage_tick, bias, yaw_bias, calm = 0, 0, 0, np.zeros(3), 0.0, 0
    ramp_from = env.backend.object_matrix(object)[:3, 3].copy()
    while True:
        if stop():
            return
        if env.elapsed - start > timeout_s:
            raise SkillFailed(timeout_reason)
        tool = env.backend.object_matrix(object)
        name, target, tolerance, yaw_tolerance, planar, ramp_mps, joint_rate = stages[stage]
        yaw_error = (math.atan2(tool[1, 0], tool[0, 0]) - goal_yaw + math.pi) % (2 * math.pi) - math.pi
        if calm >= CALM_TICKS:  # the drives' steady yaw error, taken out like the position bias
            yaw_bias = max(-YAW_BIAS_LIMIT_RAD, min(YAW_BIAS_LIMIT_RAD, yaw_bias - 0.1 * yaw_error))
        aimed_yaw = goal_yaw + yaw_bias
        aimed_q = [math.cos(aimed_yaw / 2), 0.0, 0.0, math.sin(aimed_yaw / 2)]
        off = target - tool[:3, 3]
        if stage < len(stages) - 1 and ((np.linalg.norm(off[:2] if planar else off) < tolerance
                                         and abs(yaw_error) < math.radians(yaw_tolerance))
                                        or tick - stage_tick >= stage_limit_s * 30):
            if np.linalg.norm(off[:2]) > 0.02:
                raise SkillFailed(f"{object} could not be aligned {name} (off by {np.round(off, 3).tolist()} m)")
            stage, stage_tick, ramp_from = stage + 1, tick, tool[:3, 3].copy()
            name, target, tolerance, yaw_tolerance, planar, ramp_mps, joint_rate = stages[stage]
            off = target - tool[:3, 3]
        span = float(np.linalg.norm(target - ramp_from))
        progress = min(1.0, (tick - stage_tick + 1) * ramp_mps / 30 / span) if span > 1e-6 else 1.0
        aimed = _biased(env, object, ramp_from + progress * (target - ramp_from), bias, active=calm >= CALM_TICKS,
                        gain=0.05)
        unreached, limited = _aim(env, side, pose_matrix(aimed, aimed_q), relative, joint_rate)
        calm = 0 if limited else calm + 1
        if log is not None and tick % 5 == 0:
            log(stage, off, unreached)
        if unreached > 0.01 and off[2] < -0.01 and progress >= 1.0 and env.base["pelvis_z"] > 0.5 and tick % 10 == 9:
            # The arm cannot bring the tool down from this height: the assisted base crouches by the shortfall
            # (slowly; the held tool comes down with it) and the pose is solved again.
            lower = max(0.5, env.base["pelvis_z"] + float(off[2]))
            skills.move_base(env, env.base["x"], env.base["y"], env.base["yaw"], lower, env.base.get("pitch", 0.0),
                             speed_mps=min(0.2, ramp_mps))
            env.recorder.event(env.elapsed, "handover_crouch", pelvis_z=round(float(lower), 3))
        tick += 1


def handover(env, object="tool", wait_s=0.0, speed_mps=0.15, max_wait_s=8.0, walk_mps=None):
    """Hand the held `object` to the receiver (Task 36): carry it to the presentation pose in front of the
    receiver's hand (the handle toward the hand, the far end toward the robot), hold it there while the receiver's
    fingers close, until the package's contact extractor has measured their grasp (both fingers pressing with at
    least `minimum_grasp_force_n`), they hold it firmly, and `wait_s` has passed since the measured grasp; then let
    the tool go, open the hand and withdraw it upward. `speed_mps` paces the arm; the walks are derived from it.

    The primitive commands joints and the benchmark's documented assists (the kinematic walk, the assisted carry);
    the receiver's grasp and the robot's release are the package's measured events (its contact extractor), never
    asserted by the skill.
    """
    from . import skills
    from .skills import SkillFailed
    task = env.task
    if task.config.get("task_type") != "tool_handover":
        raise SkillFailed("handover is only supported for the tool_handover task")
    if not env.backend.physics:
        raise SkillFailed("the receiver's grasp is measured by PhysX contacts; this needs the Isaac physics backend")
    if not math.isfinite(wait_s) or not 0 <= wait_s <= 5:
        raise SkillFailed("wait_s must be in [0, 5]")
    if not math.isfinite(speed_mps) or not 0 < speed_mps <= 1.0:
        raise SkillFailed("speed_mps must be in (0, 1]")
    if not math.isfinite(max_wait_s) or not 0 < max_wait_s <= 30:
        raise SkillFailed("max_wait_s must be in (0, 30]")
    adapter = getattr(env.backend, "adapter", None)
    events = getattr(adapter, "events", None)
    if events is None or not hasattr(adapter, "_contact_forces"):
        raise SkillFailed("the package's contact extractor is not running")
    if walk_mps is not None and (not math.isfinite(walk_mps) or not 0 < walk_mps <= 1.0):
        raise SkillFailed("walk_mps must be in (0, 1]")
    presented = _present(env, object, speed_mps, walk_mps)
    side = next(s for s, (n, _) in env.held.items() if n == object)
    plates = {s: task.config["objects"][f"receiver_{s}_finger"]["prim_path"] for s in ("left", "right")}
    start = env.elapsed
    # Two stages (see _approach): align the tool CLEAR_ABOVE_M above the pose, over the open fingers, to within 5 mm
    # and a degree; bring it straight down into the pose and hold it there. The receiver's fingers close as the
    # package's law says (the adapter closes them about the handle's measured centre, and no narrower than the
    # handle until it is between them) and press it; the hand keeps holding until the package has measured their
    # grasp, they press firmly and `wait_s` has passed since the grasp (see held_at_the_pose), then lets go: the
    # receiver holds the tool before the robot releases it, as the package's grasp_before_release asks. Meanwhile
    # the held tool is set to the hand before every physics step (adapter `_held_source`), not once per control
    # tick, so the pressing fingers neither move it between ticks nor are knocked back by it being set back.
    handle_half = 0.025 / 2  # the 25 mm "Handle" box of behavior_task_scene, which the fingers close on
    finger_half = float(task.config["objects"]["receiver_left_finger"]["size"][0]) / 2
    goal, goal_q, goal_yaw = presented["goal"], presented["goal_q"], presented["goal_yaw"]
    # The hand-off from the streamed carry (whose last solutions can leave the tool centimetres off at the arm's
    # reach) is taken gently and the tool settles above the open fingers to millimetres (the posture change at the
    # start of a descent wobbles the tool a centimetre or two otherwise), then comes straight down between them.
    # The joint-rate caps of the servo scale with the pace below the brisk one: at a held lever of about 0.35 m, a
    # correction at 0.7 rad/s moves the tool at 0.25 m/s, past the careful user's 0.22 m/s cap.
    pace = min(1.0, speed_mps / BRISK_HANDOVER_MPS)
    stages = [("above the receiver's hand", np.array([goal[0], goal[1], presented["above"]]), 0.005, 1.0, False,
               min(0.2, speed_mps), HOLD_JOINT_RATE * pace),
              ("in the receiver's hand", np.asarray(goal, float), 0.005, 1.0, False, min(DESCENT_MPS, speed_mps),
               DESCENT_JOINT_RATE * pace)]
    _, relative = env.held[side]

    def fingers():
        forces = adapter._contact_forces  # per physics step (a fresh dictionary each step): read afresh
        left, right = forces.get(plates["left"], 0.0), forces.get(plates["right"], 0.0)
        tool_x = env.backend.object_matrix(object)[0, 3]
        gap_left = (tool_x - handle_half) - (env.backend.object_matrix("receiver_left_finger")[0, 3] + finger_half)
        gap_right = (env.backend.object_matrix("receiver_right_finger")[0, 3] - finger_half) - (tool_x + handle_half)
        return left, right, gap_left, gap_right

    minimum_force = float(task.config["behavior"].get("minimum_grasp_force_n", 1.0))

    firm = {"ticks": 0}

    def held_at_the_pose():
        # The package's grasp event (once, at the first step both fingers press at least minimum_grasp_force_n) can
        # come from a brush on the way down. The hand lets go once both fingers press the handle at the pose firmly
        # (FIRM_GRIP_N for FIRM_GRIP_TICKS in a row, or FIRM_GRIP_WAIT_S after the measured grasp, by when they have
        # closed as far as they will), and no earlier than `wait_s` after the measured grasp (the careful user's pause).
        grasp = next((e for e in events if e.get("type") == "receiver_grasp" and e.get("object") == object), None)
        if grasp is None:
            return False
        left, right, gap_left, gap_right = fingers()
        at_pose = (max(gap_left, gap_right) < 0.006
                   and np.linalg.norm(goal - env.backend.object_matrix(object)[:3, 3]) < 0.015)
        firm["ticks"] = firm["ticks"] + 1 if (at_pose and min(left, right) >= FIRM_GRIP_N) else 0
        since = float(adapter.elapsed) - float(grasp["time"])
        steady = firm["ticks"] >= FIRM_GRIP_TICKS or (
            since >= FIRM_GRIP_WAIT_S and at_pose and min(left, right) >= minimum_force)
        return steady and since >= wait_s

    adapter._held_source = env.backend.held
    try:
        _approach(env, object, side, relative, stages, goal_q, goal_yaw, held_at_the_pose, max_wait_s + wait_s,
                  f"the receiver did not hold {object} firmly within {max_wait_s + wait_s:g} s")
        left, right, *_ = fingers()
        env.detach(side)
    finally:
        adapter._held_source = None
    env.recorder.event(env.elapsed, "handover_let_go", object=object, left_n=round(float(left), 2),
                       right_n=round(float(right), 2))
    skills._release(env, side)  # fully open: fingers left curled under the blade would lift the tool with the hand
    tcp = np.asarray(env.tcp_pose(side)["position"])
    skills._move_tcp(env, side, [tcp, tcp + [0.0, 0.0, 0.08]], min(speed_mps, 0.15), settle=False)
    skills.ready(env, side)
    for _ in range(30):
        skills._tick(env)
    env.recorder.event(env.elapsed, "native_handover", object=object, wait_s=wait_s, waited_s=env.elapsed - start)

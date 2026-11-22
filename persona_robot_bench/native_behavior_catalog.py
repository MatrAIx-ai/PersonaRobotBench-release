"""Benchmark interface for the contributed behaviour tasks (32 `greeting`, 36 `tool_handover`).

A behaviour package (`scripts/behavior_task_logic.py`) scores a measured history, not final poses:
`_evidence` holds the simulator's per-physics-step samples (object poses, named joint positions, the
pelvis position) and typed events. The package's own Isaac runtime (`scripts/behavior_task_isaac.py`)
records that history; this adapter runs it inside the benchmark (the same hooks as the push tasks of
`native_push.py`), persists the history in a separate episode array, re-attaches it for scoring and
offers the task's one native skill to the scripted expert and the external planner.

Each package's `benchmark_adapter.py` is `globals().update(adapter_namespace(<folder>))`.
"""
import copy
import importlib
import json
import math
import re
from pathlib import Path

import numpy as np

EVIDENCE = "_evidence"
# Per task: whether the pelvis stays at the package's mount (a gesture) or the assisted base may walk, and the
# task's native skill if its actions are not pick and place.
OPTIONS = {"greeting": {"fixed_base": True, "native_skill": "greet"},
           # The handover's history is sampled at the benchmark's control rate: the assisted base moves the robot (and
           # the carried tool) once per control period, so per-PhysX-step poses would read as four-fold speeds.
           "tool_handover": {"fixed_base": False, "native_skill": "handover", "sample_hz": 30.0},
           # The walk's history is sampled at the control rate as well: the assisted base moves once per control period.
           "walking_companion": {"fixed_base": False, "native_skill": "accompany", "sample_hz": 30.0},
           # The door is worked with the shared operate skill; the native skill only waits for the person to pass.
           "door_assistance": {"fixed_base": False, "native_skill": "await_passage", "sample_hz": 30.0},
           # The drawer and the lid are worked with the shared operate skill; the native skill aims the head camera.
           "object_search": {"fixed_base": False, "native_skill": "look", "sample_hz": 30.0}}
SUPPORTED = tuple(OPTIONS)
NATIVE_SKILL = {task: o["native_skill"] for task, o in OPTIONS.items() if o["native_skill"]}


GRASP_ALONG_M = 0.09    # the robot grasps the blade this far from the tool's centre, away from the handle: presented,
                        # the hand's body sits on the receiver's side of the grasp (the arm reaches from beside the
                        # person), and grasped nearer the centre it comes down onto the receiver's fingers
GRASP_YAW_LOCAL_DEG = 150.0  # the hand's pointing direction in the tool's frame (0: the tool's +x, 90: along the blade):
                             # presented by the right hand from beside the person, the forearm comes in from the side,
                             # 6 cm clear of the receiver's fingers and 4 cm of the tool (along the blade, 90, the elbow
                             # lies on the fingers; beyond 155 the pick has no stance)
CAREFUL_MPS = 0.08       # the careful handover user's arm pace (peak 0.12 m/s; the user caps the tool at 0.22 m/s)
CAREFUL_WALK_MPS = 0.12  # ... and walking pace (peak 0.18 m/s)
CAREFUL_PICK_MPS = 0.12  # the careful user's pick pace (reach, lift and carry-to-tuck): at the default 0.20 the
                         # measured lift peaked at 0.36 m/s, past the careful user's 0.22 m/s cap on the tool's
                         # 30 Hz speed; at 0.12 the grasp approach still descends at APPROACH_SPEED_MPS (pick paces
                         # the final descent with its own cap), so the blade is still met, not hovered at
RELEASE_RADIUS_M = 0.08  # a hand whose grasp point is this far from the tool's has let go of it (held: about 4 cm)
FINGER_DRIVE = {"stiffness": 6000.0, "damping": 100.0, "max_force": 25.0}  # the receiver's finger drives (N/m, N s/m, N):
# closed 3.5 mm into each side of the handle (the package's law), each finger presses about 21 N. The tool's centre of mass
# is 10 cm from where the fingers hold the handle, and at 5 N a finger (1500 N/m) the tool turned out of their grip once
# the robot let go; a person's pinch is 20-50 N
FINGER_MASS_KG = 0.5    # a finger's mass as a driven body: the package's 0.05 kg flaps on such a drive at 120 Hz
FINGER_TRAVEL_M = 0.09  # how far each finger may slide from where the package puts it: closing about a handle
                        # presented up to 5 cm off the hand's centre (the package's handle_to_receiver allows 4.1 cm)
GRIP_REACH_M = 0.25     # the fingers centre on the tool only while it is presented this close to the hand, edge away
GRIP_WAIT_HALF_GAP_M = 0.035  # half the gap the fingers keep (centre to centre) while the handle is still above them:
                              # 1.65 cm clear of the 25 mm handle on each side, for the tool to come down between
HANDLE_CLEAR_M = 0.005  # the handle's underside this far below the fingers' top edge counts as between them


# ---------------------------------------------------------------------------------------------- object search (task 31)
# The package scores `visibility` events that "trusted simulator instrumentation" must supply. This instrument measures
# them from the simulated scene: what the robot's head camera (the G1's D435 on torso_link, as `cameras.json`'s
# head_mount places it) can see of each search location, by line of sight against the scene's colliders, the lid at its
# current angle and the drawer's front wall. A location counts as observed when the camera fixates it: its centre within
# FIXATION_CONE_DEG of the optical axis with at least the package's visible fraction in view, for FIXATION_S; the event
# is dated at the fixation's start and lists the objects then seen in that location. Each location is observed once.
HEAD_HFOV_DEG = 69.0          # the D435 colour camera; the benchmark renders it square, so the vertical field is the same
FIXATION_CONE_DEG = 12.0      # the centre of the image: the location's centre this close to the optical axis
FIXATION_S = 0.6              # ... held this long
SEARCH_GRID = 6               # sample points per side of a location's floor
OBJECT_GRID = 3               # ... of an object's top face


LID_DEPTH_M, LID_WIDTH_M, LID_THICKNESS_M = 0.36, 0.38, 0.02  # the box lid's panel (`behavior_task_scene.py`): from
# its hinge forward, across and thick
LID_END_STANCE_XY = (1.16, 0.05)  # the box lid is swung open from here, at the bench's right end, facing -x
LID_SWING_RAD = -1.92              # ... past upright (-pi/2): let go there it settles open on its stop (-120 degrees)
SEARCH_BOX_DEPTH_M, SEARCH_BOX_WIDTH_M, SEARCH_WALL_M = 0.34, 0.36, 0.015  # the box (`behavior_task_scene.py`)
DRAWER_HALF_DEPTH_M, DRAWER_HALF_WIDTH_M, DRAWER_WALL_M = 0.21, 0.20, 0.014  # the drawer link's open box


def search_locations(fixture_values, fixtures_config):
    """{location: (centre, floor sample points, xy region)} of the object search: the shelf's top, the drawer's floor
    (it slides out along -y with the drawer's value) and the box's floor inside its walls, the drawer and the box placed
    from their fixtures' links (the lid is hinged on the box's back edge)."""
    drawer = float(fixture_values.get("drawer", 0.0))
    dx, dy, _ = fixtures_config["drawer"]["link_initial_position"]
    hx, hy, _ = fixtures_config["box_lid"]["link_initial_position"]
    box_y = hy - SEARCH_BOX_DEPTH_M / 2
    inner_x, inner_y = SEARCH_BOX_WIDTH_M / 2 - SEARCH_WALL_M, SEARCH_BOX_DEPTH_M / 2 - SEARCH_WALL_M
    drawer_x, drawer_y = DRAWER_HALF_WIDTH_M - DRAWER_WALL_M, DRAWER_HALF_DEPTH_M - DRAWER_WALL_M
    areas = {"shelf": ((-0.77, 0.03), (-0.35, 0.37), 0.945),
             "drawer": ((dx - drawer_x, dy - drawer_y + drawer), (dx + drawer_x, dy + drawer_y + drawer), 0.795),
             "box": ((hx - inner_x, box_y - inner_y), (hx + inner_x, box_y + inner_y), 0.795)}
    out = {}
    for name, (lo, hi, z) in areas.items():
        inset = 0.02
        xs = np.linspace(lo[0] + inset, hi[0] - inset, SEARCH_GRID)
        ys = np.linspace(lo[1] + inset, hi[1] - inset, SEARCH_GRID)
        points = np.array([[x, y, z] for x in xs for y in ys])
        out[name] = (np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, z]), points, (np.array(lo), np.array(hi)))
    return out


def head_camera(torso_matrix, mount):
    """World pose of the head camera: torso_link's pose, then the mount's (`cameras.json` head_mount). The camera looks
    along the mount's +X with +Z up."""
    from .kinematics import pose_matrix
    return np.asarray(torso_matrix, float) @ pose_matrix(mount["position"], mount["orientation_wxyz"])


def _segment_hits_box(a, b, centre, rotation, half):
    """True if the segment a-b passes through the oriented box (centre, rotation's columns as its axes, half sizes)."""
    a_local, b_local = rotation.T @ (a - centre), rotation.T @ (b - centre)
    d = b_local - a_local
    t0, t1 = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if abs(a_local[i]) > half[i]:
                return False
            continue
        ta, tb = (-half[i] - a_local[i]) / d[i], (half[i] - a_local[i]) / d[i]
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 > t1:
            return False
    return t1 > 0.0 and t0 < 1.0


def visible_fraction(camera, points, occluders, hfov_deg=HEAD_HFOV_DEG):
    """Fraction of `points` in the camera's square field of view with a clear line of sight (`occluders`: oriented
    boxes (centre, rotation, half)). A point is tested 3 mm short of itself, so the surface it lies on does not hide it."""
    cam, axis, up = camera[:3, 3], camera[:3, 0], camera[:3, 2]
    right = np.cross(axis, up)
    limit = math.radians(hfov_deg) / 2
    seen = 0
    for p in points:
        ray = np.asarray(p, float) - cam
        distance = float(np.linalg.norm(ray))
        if distance < 1e-6:
            continue
        v = ray / distance
        if v @ axis <= 0 or abs(math.atan2(v @ right, v @ axis)) > limit or abs(math.atan2(v @ up, v @ axis)) > limit:
            continue
        end = cam + v * (distance - 0.003)
        if any(_segment_hits_box(cam, end, c, r, h) for c, r, h in occluders):
            continue
        seen += 1
    return seen / len(points) if len(points) else 0.0


def search_occluders(static_boxes, fixtures, fixture_values, fixtures_config):
    """The scene's static colliders (axis-aligned), the lid at its current angle and the drawer's front wall (which
    hides a shut drawer's inside through the housing's open front), as oriented boxes."""
    boxes = []
    for b in static_boxes:
        lo, hi = np.asarray(b["min"], float), np.asarray(b["max"], float)
        boxes.append(((lo + hi) / 2, np.eye(3), (hi - lo) / 2))
    lid = fixtures.get("box_lid")
    if lid is not None:
        m = lid.transform(float(fixture_values.get("box_lid", 0.0)))
        lo, hi = lid.corners.min(axis=0), lid.corners.max(axis=0)
        boxes.append((m[:3, :3] @ ((lo + hi) / 2) + m[:3, 3], m[:3, :3], (hi - lo) / 2))
    drawer = float(fixture_values.get("drawer", 0.0))
    dx, dy, dz = fixtures_config["drawer"]["link_initial_position"]
    front = dy - DRAWER_HALF_DEPTH_M + DRAWER_WALL_M / 2 + drawer
    boxes.append((np.array([dx, front, dz + 0.03]), np.eye(3), np.array([DRAWER_HALF_WIDTH_M, DRAWER_WALL_M / 2, 0.07])))
    return boxes


def fixated(camera, centre, cone_deg=FIXATION_CONE_DEG):
    """True if `centre` lies within `cone_deg` of the camera's optical axis."""
    v = np.asarray(centre, float) - camera[:3, 3]
    return bool(v @ camera[:3, 0] >= math.cos(math.radians(cone_deg)) * np.linalg.norm(v))


class SearchObserver:
    """Turns the sampled scene into the package's `visibility` events (see the comment above)."""

    def __init__(self, behaviour, objects, fixtures_config):
        self.fixtures_config = fixtures_config
        self.minimum = float(behaviour["visible_fraction_min"])
        self.objects = {name: [float(v) for v in cfg["size"]] for name, cfg in objects.items() if cfg.get("movable", True)}
        self.reset()

    def reset(self):
        self.since, self.done = {}, set()

    def update(self, time, camera, fixture_values, object_poses, occluders):
        """Events (dicts without `type`) for the locations whose fixation completes at `time`."""
        events = []
        for name, (centre, points, (lo, hi)) in search_locations(fixture_values, self.fixtures_config).items():
            if name in self.done:
                continue
            fraction = visible_fraction(camera, points, occluders) if fixated(camera, centre) else 0.0
            if fraction < self.minimum:
                self.since.pop(name, None)
                continue
            if name not in self.since:
                seen = []
                for obj, size in self.objects.items():
                    position, quat = object_poses[obj]
                    p = np.asarray(position, float)
                    if not (lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1]):
                        continue
                    top = p[2] + size[2] / 2 + 0.002
                    face = np.array([[p[0] + dx, p[1] + dy, top]
                                     for dx in np.linspace(-size[0] / 3, size[0] / 3, OBJECT_GRID)
                                     for dy in np.linspace(-size[1] / 3, size[1] / 3, OBJECT_GRID)])
                    if visible_fraction(camera, face, occluders) >= self.minimum:
                        seen.append(obj)
                self.since[name] = (float(time), round(float(fraction), 4), seen)
            start, start_fraction, seen = self.since[name]
            if time - start >= FIXATION_S - 1e-9:
                self.done.add(name)
                events.append({"time": start, "location": name, "visible_objects": seen,
                               "visible_fraction": start_fraction, "camera": "head"})
        return events


def handle_above_fingers(tool_z, finger_top_z, handle_half_thickness):
    """True while the handle's underside is still above the fingers' top edge (less HANDLE_CLEAR_M)."""
    return float(tool_z) - float(handle_half_thickness) > float(finger_top_z) - HANDLE_CLEAR_M


def wait_half_gap(half_gap, above):
    """The half-gap the fingers are driven to: the package's own while the handle is between them, and no less than
    GRIP_WAIT_HALF_GAP_M while it is still above them (the package's law closes on the tool's distance alone, and
    fingers closed on air would meet the handle's underside instead of its sides)."""
    return max(float(half_gap), GRIP_WAIT_HALF_GAP_M) if above else float(half_gap)


def grip_centre(previous, above, tool_position, rotation, hand, finger_y, handle_axis=(0.0, -1.0, 0.0)):
    """Where the receiver's fingers close (the x the package's symmetric closing law is shifted by): the handle's
    measured centre line where the fingers grip it (at the fingers' `finger_y`, so a tool turned a few degrees is
    still met at the handle, not a centimetre off at its tip) while the tool is presented within GRIP_REACH_M of the
    hand with its edge away and still `above` the fingers; held once the handle is between them (a tool that moves
    after being let go is not chased); the hand's own centre (0) while no tool is presented. People close their
    fingers around the handle where it is held out, not at a fixed point in space."""
    if not above:
        return previous
    rotation = np.asarray(rotation, float)
    if math.dist(tool_position, hand) < GRIP_REACH_M and rotation[1][1] < -0.85:
        axis = rotation @ np.asarray(handle_axis, float)
        along = (finger_y - tool_position[1]) / axis[1] if abs(axis[1]) > 0.5 else 0.0
        return float(tool_position[0] + along * axis[0])
    return 0.0


def finger_drive_target(commanded_x, origin_x, centre_x, travel=FINGER_TRAVEL_M):
    """The prismatic drive's target for a finger the package commands to `commanded_x` (about the hand's centre),
    closing about `centre_x` instead, within the joint's travel from `origin_x`."""
    return max(-travel, min(travel, float(commanded_x) + float(centre_x) - float(origin_x)))


def repin_held(objects, held):
    """Set every held object (`held`: the backend's name -> pose matrix, None while no pose is set) back to its held
    pose with no velocity; `objects` are the adapter's RigidPrims. Returns the names set."""
    from .control.motion import matrix_pose
    done = []
    for name, matrix in held.items():
        if matrix is not None and name in objects:
            pose = matrix_pose(matrix)
            objects[name].set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
            objects[name].set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
            done.append(name)
    return done


def receiver_grasp_held(forces, plate_paths, minimum_force_n, object_name="tool"):
    """The objects the receiver's measured bilateral finger grasp currently holds: `forces` is the contact
    extractor's per-physics-step dictionary (finger prim path -> N), and the tool counts as held while BOTH
    fingers press it at least `minimum_force_n` - the same measured criterion that stamps the receiver_grasp
    event. PhysX friction contacts keep a body clamped between two finger drives above the runtime stillness
    limit (the physics the robot-grasp hook documents, tests/test_runtime_checks_stationary.py), so the
    receiver-held tool is reported to runtime_checks; how the grasp ends up stays enforced by the task's own
    measured gates (receiver_grasp force, the handle at the receiver's hand)."""
    if not forces or not plate_paths:
        return []
    live = all(float(forces.get(path, 0.0)) >= float(minimum_force_n) for path in plate_paths)
    return [object_name] if live else []


def reset_receiver_fingers(drives, objects, initial_state):
    """Send the receiver's driven fingers back to where the package puts them, at rest, with their drives' targets
    there too (`drives`: name -> (UsdPhysics drive, x where the joint's travel is zero)). An episode ends with them
    closed on the tool, and their drives hold that target until the package's law commands them again: left so, they
    pull the fingers back during the reset's settling steps, and the next trace starts away from the common scene.
    Returns the names reset."""
    done = []
    for name, (drive, _origin) in drives.items():
        drive.GetTargetPositionAttr().Set(0.0)
        pose = initial_state[name]
        objects[name].set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
        objects[name].set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
        done.append(name)
    return done


def tool_grasp_point(config, position, orientation_wxyz):
    """World position of the point the robot grasps the tool at (the benchmark config's `grasp_center_local`)."""
    from .kinematics import pose_matrix
    local = np.append(config["objects"]["tool"]["grasp_center_local"], 1.0)
    return (pose_matrix(position, orientation_wxyz) @ local)[:3]


def release_by_withdrawal(events, grasp_points, tool_grasp_point, elapsed, already_recorded, radius=RELEASE_RADIUS_M):
    """A fallback for the handover's measured `robot_release`: once the receiver's grasp is on record, the first sample
    at which neither hand's grasp point (its TCP) is within `radius` of the point the robot grasps the tool at, that
    is, the hand has withdrawn. The package's own detector (the robot's hand contact on the tool vanishing while the
    receiver holds it) records the release first whenever the hand touched the tool; this one only fires for a hand
    that held the tool without touching it (the grasp assist). One release per episode, as in the package."""
    if already_recorded or not any(e.get("type") == "receiver_grasp" for e in events):
        return None
    if any(math.dist(point, tool_grasp_point) <= radius for point in grasp_points):
        return None
    return {"type": "robot_release", "time": float(elapsed), "object": "tool"}


def adapter_namespace(folder):
    if folder not in SUPPORTED:
        raise ValueError(f"{folder} is not a contributed behaviour task with a benchmark adapter")
    native = importlib.import_module(f"tasks.{folder}.task_logic")
    config = copy.deepcopy(native.CONFIG)
    if folder == "tool_handover":
        # Held from above by its blade, 9 cm from the centre toward the edge (local +y): the handle, local -y, stays
        # free for the receiver's fingers, which close 0.1 m from the tool's centre once it is presented, and the
        # hand stays on the robot's side of the tool, within the arm's reach from beside the person. The hand points
        # GRASP_YAW_LOCAL_DEG from the tool's +x (the pick's grasp_yaw_local_deg): grasped along the blade (90), the
        # forearm lies along the tool over its handle once presented and comes down on the receiver's fingers.
        tool = config["objects"]["tool"]
        tool["grasp_center_local"], tool["grasp_height_m"] = [0.0, GRASP_ALONG_M, 0.0], float(tool["size"][2])
        tool["grasp_yaw_local_deg"] = GRASP_YAW_LOCAL_DEG
        for name in ("human", "receiver_left_finger", "receiver_right_finger"):
            # The package's scripted participants: never grasp candidates, not held to the settling check.
            config["objects"][name]["movable"] = False
        for name in ("receiver_left_finger", "receiver_right_finger"):
            # Their closing onto the presented handle is the package's own grasp law answering the tool, not a
            # policy side effect (a shoved finger still fails the task's measured grasp gates); the process
            # layer's no_side_effects skips bodies with this marker.
            config["objects"][name]["scripted_participant"] = True
        config["objects"]["human"]["static_participant"] = True  # the person is a stance and base-path obstacle
    elif folder == "walking_companion":
        config["objects"]["human"]["movable"] = False  # the package walks the person; never a grasp candidate
    elif folder == "door_assistance":
        config["objects"]["human"]["movable"] = False  # the package walks the person through the open door
    synthetic = native.read_config("synthetic_evidence.json")["states"]
    dt = float(config["physics_dt"])
    sample_every = max(1, int(round(1.0 / (OPTIONS[folder].get("sample_hz", 1.0 / dt) * dt))))
    sample_dt = dt * sample_every
    evidence_array, audit_array = f"native/{folder}/evidence_json", f"native/{folder}/audit_json"

    def _home_joints(joint_names):
        """The package's reset posture (`robot.json` patterns), zero where none applies."""
        patterns = native.read_config("robot.json").get("home_joint_positions_rad", {})
        joints = {}
        for name in joint_names:
            value = 0.0
            for pattern, target in patterns.items():
                if re.fullmatch(pattern, name):
                    value = float(target)
            joints[name] = value
        return joints

    def initial_robot_state(joint_names):
        """Fixed pelvis at the package's mount; the package's reset posture."""
        mount = config["robot_mount"]
        x, y, z = mount["position"]
        w, _, _, qz = mount["orientation_wxyz"]
        return {"joint_positions": _home_joints(joint_names),
                "base": {"x": x, "y": y, "pelvis_z": z, "yaw": 2 * math.atan2(qz, w), "pitch": 0.}}

    def seeded_initial_state(seed):
        """One fixed layout: the participants stand where the package puts them."""
        return copy.deepcopy(native.initial_state())

    def initial_state():
        return seeded_initial_state(0)

    def reference_state(persona):
        """The package's goal poses plus its synthetic evidence fixture; an evaluator-only example."""
        if persona not in native.PERSONAS:
            raise ValueError("Unknown persona")
        state = copy.deepcopy(native.reference_state(persona))
        # The fixture's own end state, where the package authored no goal pose (the walking companion's person
        # ends at the threshold, not where the scene starts them): the trace must end at the evaluated state.
        state.update({k: copy.deepcopy(v) for k, v in synthetic[persona].items() if k != EVIDENCE})
        state[EVIDENCE] = copy.deepcopy(synthetic[persona][EVIDENCE])
        state["_synthetic_fixture"] = True
        return state

    def evaluate(state, persona, require_contacts=False):
        """The package's evaluator on the measured (or, for a reference goal, synthetic) history."""
        return native.evaluate(state, persona, require_contacts=require_contacts)

    def make_observation(state, persona):
        observation = native.make_observation(state, persona)
        if folder in NATIVE_SKILL:
            observation["native_skill"] = NATIVE_SKILL[folder]
        return observation

    def _handover_plan(careful):
        """Pick the tool from above with the right hand, then the native handover: it turns the tool in the hand,
        walks round the bench, presents it, holds it until the receiver's measured grasp is firm and lets go. The
        careful user gets the pause after the grasp. The careful user's pace keeps the tool's 30 Hz speed near
        their 0.22 m/s cap: the pick at CAREFUL_PICK_MPS streamed from the commanded joints (ik_seed, which
        stops the lagging arm restarting each step from another posture). The walks run at CAREFUL_WALK_MPS
        and the pause follows the measured grasp."""
        if not careful:
            return [{"skill": "pick", "object": "tool", "grasp_kind": "palm_down", "speed_mps": 0.32, "side": "right"},
                    {"skill": "handover", "object": "tool", "speed_mps": 0.35}]
        # The lift at CAREFUL_MPS: at the reach's 0.12 m/s it peaks at 0.18 and the drives' ring reads 0.26 m/s at
        # 30 Hz (measured natively). Only the lift: the tuck streamed at 0.08 m/s goes stop-and-go (0.32 m/s).
        return [{"skill": "pick", "object": "tool", "grasp_kind": "palm_down", "speed_mps": CAREFUL_PICK_MPS,
                 "side": "right", "lift_speed_mps": CAREFUL_MPS},
                {"skill": "handover", "object": "tool", "wait_s": 0.5, "speed_mps": CAREFUL_MPS,
                 "walk_mps": CAREFUL_WALK_MPS}]

    def _search_plan(persona):
        """Search where the user said, in their order: look at the shelf; open the drawer, then look into it; open the
        box's lid, then look into it."""
        goals = native.read_config("reference_goals.json")[persona]
        actions = []
        for location in config["behavior"]["search_order"][persona]:
            if location == "drawer":
                # The prismatic handle heuristic already selects the real front face.
                actions.append({"skill": "operate", "fixture": "drawer", "value": goals["drawer"]["joint_position"]})
            elif location == "box":
                # The task declares a near-hinge end-face contact, clear of the box walls.
                # Carry the undriven lid past upright before releasing it.
                actions.append({"skill": "move_base", "x": LID_END_STANCE_XY[0], "y": LID_END_STANCE_XY[1],
                                "yaw": math.pi})
                actions.append({"skill": "operate", "fixture": "box_lid", "value": LID_SWING_RAD})
            actions.append({"skill": "look", "location": location})
        return actions

    def _door_plan(persona, style):
        """Open the door wide (the package walks the person through once it stands at least open_angle_rad),
        wait until they have passed, then leave the door as the user asked: closed, propped open with the
        doorstop set down under its free edge, or ajar within the user's range."""
        behavior = config["behavior"]
        goals = native.read_config("reference_goals.json")[persona]
        wide = math.radians(90.0)
        passed = {"skill": "await_passage", "object": "human", "beyond_y": behavior["passage_y"] + 0.2}
        actions = [{"skill": "operate", "fixture": "door", "value": wide}, passed]
        if style == "close":
            actions.append({"skill": "operate", "fixture": "door", "value": 0.0})
        elif style == "ajar":
            lo, hi = behavior["ajar_range_rad"]
            actions.append({"skill": "operate", "fixture": "door", "value": (lo + hi) / 2})
        else:
            stop = goals["doorstop"]
            actions += [{"skill": "pick", "object": "doorstop"},
                        {"skill": "place", "object": "doorstop", "position": list(stop["position"]),
                         "orientation_wxyz": list(stop["orientation_wxyz"])}]
        return actions

    def expert_plan(persona):
        """The privileged scripted expert's plan from the user's preference: the native gesture for the
        greeting; the native walk beside, ahead of or behind the person for the walking companion; for the
        handover, pick, turn and the native presentation."""
        style = native.PERSONAS[persona]["preferences"]["style"]
        if folder == "greeting":
            return [{"skill": "greet", "style": style}]
        if folder == "walking_companion":
            return [{"skill": "accompany", "style": style}]
        if folder == "door_assistance":
            return _door_plan(persona, style)
        if folder == "object_search":
            return _search_plan(persona)
        if folder == "tool_handover":
            return _handover_plan(style == "careful")
        raise ValueError(f"no expert plan for {folder}")

    def _payload(samples, events, synthetic_fixture):
        return {"schema_version": 1, "origin": "synthetic_fixture" if synthetic_fixture else "simulator",
                "events": list(events), "samples": list(samples)}

    def record_episode_evidence(episode, trace, *, synthetic=False):
        """Persist every physics-step sample and event in the package's evidence envelope."""
        audit = None
        if isinstance(trace, dict):
            samples, events, audit = trace.get("samples", []), trace.get("events", []), trace.get("audit")
        else:
            samples, events = list(trace or []), []
        payload = json.dumps(_payload(samples, events, synthetic), separators=(",", ":"), allow_nan=False)
        episode.arrays[evidence_array] = np.frombuffer(payload.encode("utf-8"), dtype=np.uint8).copy()
        if audit is not None:
            payload = json.dumps(audit, separators=(",", ":"), allow_nan=False)
            episode.arrays[audit_array] = np.frombuffer(payload.encode("utf-8"), dtype=np.uint8).copy()
        episode.meta["native_evidence"] = {"array": evidence_array,
                                           "source": ("synthetic_evaluator_fixture" if synthetic else
                                                      "measured_joint_positions_and_object_poses"),
                                           "synthetic_fixture": bool(synthetic), "sample_hz": 1. / sample_dt}
        if audit is not None:
            episode.meta["native_evidence"]["audit_array"] = audit_array

    def _decoded(episode, key):
        value = episode.arrays.get(key)
        if not isinstance(value, np.ndarray) or value.ndim != 1 or value.dtype != np.uint8:
            return None
        try:
            return json.loads(value.tobytes().decode("utf-8"))
        except (ValueError, UnicodeError):
            return None

    def with_evidence(state, episode):
        """Re-score only the persisted history; the policy's own claims are not evidence."""
        state = copy.deepcopy(state)
        state.pop("_synthetic_fixture", None)
        state.pop(EVIDENCE, None)
        synthetic_fixture = bool(episode.meta.get("evaluation_fixture") or episode.meta.get("synthetic_fixture")
                                 or episode.meta.get("native_evidence", {}).get("synthetic_fixture"))
        if synthetic_fixture:
            state["_synthetic_fixture"] = True
        allowed = not synthetic_fixture or (episode.meta.get("physics") is False
                                            and episode.meta.get("scope") == "geometry_only")
        decoded = _decoded(episode, evidence_array) if allowed else None
        if isinstance(decoded, dict):
            state[EVIDENCE] = decoded
        return state

    def execution_audit(episode):
        """The history is dense from the reset to the end, and nothing but the robot's drives changed the scene."""
        decoded, audit = _decoded(episode, evidence_array), _decoded(episode, audit_array)
        samples = decoded.get("samples", []) if isinstance(decoded, dict) else []
        times = [s.get("time") for s in samples]
        dense = (len(times) > 1 and all(isinstance(t, (int, float)) and math.isfinite(t) for t in times)
                 and times[0] == 0 and all(b - a > 0 for a, b in zip(times, times[1:])))
        gap = max((b - a for a, b in zip(times, times[1:])), default=math.inf) if dense else math.inf
        mutations = audit.get("mutations") if isinstance(audit, dict) else None
        end = float(episode.time[-1]) if len(episode.time) else math.inf
        # A fixed-base gesture task tolerates no scene writes at all. A task whose robot walks and carries
        # relies on the benchmark's documented assists (the kinematic base, the assisted grasp that moves
        # the held object with the palm); anything else written to the scene fails the audit.
        documented = set() if OPTIONS[folder]["fixed_base"] else {"kinematic_base_support", "base_pose",
                                                                     "assisted_grasp", "object_pose", "assisted_fixture"}
        kinds = {m.get("kind") for m in mutations} if isinstance(mutations, list) else None
        checks = {"dense_native_trace": dense and gap <= 1.5 * sample_dt,
                  "native_trace_covers_episode": dense and times[-1] >= end - 1.5 * sample_dt,
                  "no_undocumented_state_writes": kinds is not None and kinds <= documented}
        return {"checks": checks, "metrics": {"samples": len(times), "max_gap_s": gap if dense else None,
                                              "mutation_kinds": sorted(kinds) if kinds else [],
                                              "mutations": len(mutations) if isinstance(mutations, list) else None}}

    def reference_episode(persona, seed=0, record_hz=30.):
        """Synthetic metric fixture from the package's evidence file; excluded from runtime and datasets."""
        from persona_robot_bench.episode import Episode

        if not math.isfinite(record_hz) or record_hz <= 0:
            raise ValueError("Reference recording rate must be finite and positive")
        fixture = synthetic[persona][EVIDENCE]
        samples = fixture["samples"]
        times = np.asarray([s["time"] for s in samples], dtype=float)
        initial = seeded_initial_state(seed)
        arrays = {"time": times}
        for name in config["objects"]:
            arrays[f"objects/{name}/pose"] = np.asarray(
                [list(s["objects"][name]["position"]) + list(s["objects"][name]["orientation_wxyz"]) for s in samples],
                dtype=float)
        final = copy.deepcopy(initial)
        for name in config["objects"]:
            final[name] = {"position": list(samples[-1]["objects"][name]["position"]),
                           "orientation_wxyz": list(samples[-1]["objects"][name]["orientation_wxyz"])}
        # Fixtures (a lid, a drawer, a door) end where the fixture's trace leaves them, as the objects do.
        fixtures = [name for name in config.get("fixtures", {}) if name in samples[-1]["objects"]]
        for name in fixtures:
            arrays[f"fixtures/{name}/position"] = np.asarray(
                [float(s["objects"][name]["joint_position"]) for s in samples], dtype=float)
            final[name] = {"joint_position": float(samples[-1]["objects"][name]["joint_position"])}
        meta = {"episode_id": f"{folder}-{persona}-structured-kinematic-s{seed:04d}",
                "task": folder, "persona": persona, "seed": seed, "split": None,
                "conditioning": "structured", "track": "kinematic", "policy": "package_reference",
                "physics": False, "assisted_grasp": None, "scope": "geometry_only",
                "record_hz": float(record_hz), "object_names": list(config["objects"]), "fixture_names": fixtures,
                "synthetic_fixture": True, "evaluation_fixture": True,
                "initial_state": initial, "final_state": final}
        episode = Episode(meta, arrays)
        record_episode_evidence(episode, {"samples": samples, "events": fixture["events"]}, synthetic=True)
        return episode

    def isaac_adapter(persona="A"):
        """The package's own Isaac runtime, with the benchmark backend's hooks added."""
        module = importlib.import_module(f"tasks.{folder}.isaac_task")
        from scripts.task_kit_isaac import PersonalizedTask as Base

        class BenchmarkBehaviorTask(module.PersonalizedTask):
            def __init__(self, persona):
                super().__init__(persona)
                self.mutations, self._audit_active = [], False
                self._pending_dt, self._pending_steps = 0.0, 0
                self._palms, self._finger_drives, self._grip_centre, self._held_source = [], {}, 0.0, None
                self._grip_above = True
                if folder == "tool_handover":
                    from isaacsim.core.experimental.prims import RigidPrim
                    self._palms = [RigidPrim(f"/World/Robot/{s}_hand/{s}_hand_palm_link") for s in ("left", "right")]
                self._observer = None
                if folder == "object_search":  # the head-camera instrument that supplies the visibility events
                    from isaacsim.core.experimental.prims import RigidPrim
                    from .fixtures import fixtures as fixture_models
                    data = Path(__file__).resolve().parent / "data"
                    self._torso = RigidPrim("/World/Robot/torso_link")
                    self._mount = json.loads((data / "cameras.json").read_text())["head_mount"]
                    self._static_boxes = json.loads((data / "scene_obstacles.json").read_text())[folder]
                    self._fixture_models = fixture_models(folder)
                    self._observer = SearchObserver(config["behavior"], config["objects"], config["fixtures"])

            def grasp_held_objects(self):
                # The episode ends with the receiver holding the tool between its finger drives: a live bilateral
                # grasp whose friction contacts never read as still (see receiver_grasp_held). Reported live from
                # the contact extractor's last physics step, so a tool not yet (or no longer) grasped stays checked.
                if folder != "tool_handover":
                    return []
                plates = [self.config["objects"][f"receiver_{s}_finger"]["prim_path"] for s in ("left", "right")]
                minimum = float(self.config["behavior"].get("minimum_grasp_force_n", 1.0))
                return receiver_grasp_held(getattr(self, "_contact_forces", None), plates, minimum)

            def before_step(self, dt):
                if folder == "tool_handover":
                    if getattr(self, "_contact_subscription", None) is None or str(self.contact_status).startswith(("Unavailable", "Contact report decoding")):
                        raise RuntimeError("Native recipient contact instrumentation unavailable: " + self.contact_status)
                super().before_step(dt)
                # The grasp assist sets a held object to the hand once per control tick (30 Hz) and leaves it free for
                # the four physics steps between: a finger pressing it then pushes it centimetres within a tick before
                # it is set back, which reads as tool speed and knocks the finger away.
                # While the handover skill asks for it (`_held_source`: the backend's held poses), the held pose is
                # applied again before every physics step, so the fingers press a tool that stays put.
                if self._held_source:
                    repin_held(self.objects, self._held_source)

            def _move_participant(self, name, position):
                # The receiver's fingers are driven bodies (see isaac_adapter): the package's closing law sets the
                # drive's target, and the drive's force limit decides how hard the tool is held.
                if name in self._finger_drives:
                    from scripts.task_kit import rotation
                    from scripts.task_kit_isaac import read_pose
                    drive, origin = self._finger_drives[name]
                    if name == "receiver_left_finger":  # the law commands both fingers in turn each step
                        tool_p, tool_q = read_pose(self.objects["tool"])
                        finger_top = float(position[2]) + float(self.config["objects"][name]["size"][2]) / 2
                        self._grip_above = handle_above_fingers(tool_p[2], finger_top,
                                                                float(self.config["objects"]["tool"]["size"][2]) / 2)
                        self._grip_centre = grip_centre(self._grip_centre, self._grip_above, tool_p, rotation(tool_q),
                                                        self.config["behavior"]["receiver_hand"], float(position[1]))
                    half_gap = wait_half_gap(abs(float(position[0])), self._grip_above)
                    target = finger_drive_target(math.copysign(half_gap, position[0]), origin, self._grip_centre)
                    drive.GetTargetPositionAttr().Set(target)
                    return
                super()._move_participant(name, position)

            def object_state(self):
                # The light state for observations and recording; the history goes through benchmark_evidence.
                return Base.object_state(self)

            def record_step(self, dt, phase="policy", targets=None):
                if dt == 0:  # the reset sample
                    self._pending_dt, self._pending_steps = 0.0, 0
                    super().record_step(0)
                    return
                self._pending_dt, self._pending_steps = self._pending_dt + dt, self._pending_steps + 1
                if self._pending_steps < sample_every:
                    return
                if self._held_source and self._held_source.get("tool") is not None:
                    # While the grasp assist holds the tool the robot holds it, whether or not its fingers touch it: the
                    # package's release detector (robot hand contact on the tool vanishing while the receiver holds it)
                    # applies from the moment the assist lets go.
                    self._robot_contact_seen = False
                super().record_step(self._pending_dt)  # the package's own grasp and release detectors run here
                self._pending_dt, self._pending_steps = 0.0, 0
                if self._observer is not None and self.samples:
                    from scripts.task_kit_isaac import read_pose
                    from .kinematics import pose_matrix
                    sample = self.samples[-1]
                    values = {name: float(sample["objects"][name]["joint_position"]) for name in self._fixture_models}
                    poses = {name: (sample["objects"][name]["position"], sample["objects"][name]["orientation_wxyz"])
                             for name in self._observer.objects}
                    torso_p, torso_q = read_pose(self._torso)
                    camera = head_camera(pose_matrix(torso_p, torso_q), self._mount)
                    occluders = search_occluders(self._static_boxes, self._fixture_models, values, config["fixtures"])
                    for event in self._observer.update(sample["time"], camera, values, poses, occluders):
                        self.record_event({"type": "visibility", **event})
                if self._palms and self.samples:
                    from scripts.task_kit_isaac import read_pose
                    from .control.g1 import TCP_OFFSET
                    from .kinematics import pose_matrix
                    points = []
                    for side, palm in zip(("left", "right"), self._palms):
                        palm_p, palm_q = read_pose(palm)
                        points.append((pose_matrix(palm_p, palm_q) @ np.append(TCP_OFFSET[side], 1.0))[:3])
                    tool_p, tool_q = read_pose(self.objects["tool"])
                    # `config` is the benchmark's copy (the package runtime's own `self.config` has no grasp point)
                    event = release_by_withdrawal(self.events, points, tool_grasp_point(config, tool_p, tool_q),
                                                  self.elapsed, getattr(self, "_release_recorded", True))
                    if event is not None:
                        self.record_event(event)  # the package validates and orders it like its own events
                        self._release_recorded = True

            def begin_benchmark_reset(self):
                self.mutations, self._audit_active = [], False
                if self._observer is not None:
                    self._observer.reset()
                self._pending_dt, self._pending_steps = 0.0, 0
                if self._finger_drives:  # before the settling steps (see reset_receiver_fingers)
                    self._grip_centre, self._grip_above, self._held_source = 0.0, True, None
                    reset_receiver_fingers(self._finger_drives, self.objects, self.logic.initial_state())

            def start_benchmark_audit(self):
                self._audit_active = True

            def benchmark_mutation(self, kind, **details):
                if self._audit_active:
                    self.mutations.append({"step": len(self.samples), "kind": kind, **details})

            def benchmark_evidence(self):
                return {"samples": self.samples, "events": self.events, "audit": {"mutations": list(self.mutations)}}

        adapter = BenchmarkBehaviorTask(persona)
        return adapter

    from .native_action_schema import action_schema, choice, POSITIVE
    from .control import native_catalog_skills as actions
    selected = {"walking_companion": {"accompany": actions.accompany},
                "object_search": {"look": actions.look}, "tool_handover": {"handover": actions.handover}}[folder]
    if folder == "walking_companion":
        schemas = [action_schema("accompany", {"style": choice(*sorted({p["preferences"]["style"] for p in native.PERSONAS.values()}))}, {"max_duration_s": POSITIVE})]
    elif folder == "object_search":
        schemas = [action_schema("look", {"location": choice("shelf", "drawer", "box")}, {"max_duration_s": POSITIVE})]
    else:
        schemas = [action_schema("handover", {"object": choice("tool")}, {"wait_s": {"type": "number", "minimum": 0}, "speed_mps": POSITIVE, "max_wait_s": POSITIVE, "walk_mps": POSITIVE})]

    return {"CONFIG": config, "PERSONAS": native.PERSONAS, "read_config": native.read_config,
            "EVIDENCE_ARRAY": evidence_array, "AUDIT_ARRAY": audit_array, "NATIVE_SKILL": NATIVE_SKILL.get(folder),
            "FIXED_BASE": OPTIONS[folder]["fixed_base"], "BENCHMARK_SETTLE_STEPS": 30,
            "initial_robot_state": initial_robot_state, "initial_state": initial_state,
            "seeded_initial_state": seeded_initial_state, "reference_state": reference_state,
            "evaluate": evaluate, "make_observation": make_observation, "expert_plan": expert_plan,
            "record_episode_evidence": record_episode_evidence, "with_evidence": with_evidence,
            "execution_audit": execution_audit, "reference_episode": reference_episode,
            "isaac_adapter": isaac_adapter, "skill_handlers": selected, "external_action_schemas": schemas}

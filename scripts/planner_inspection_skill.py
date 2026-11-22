"""Task 27: privileged scripted motion and measured collider-ray presentation.

The authored task, scene and evaluator are unchanged. Visibility is a geometric
proxy measured from the scene's Overview camera, not OCR or image recognition.
All three surfaces are observed by the same sensor, without a persona argument.
"""
import copy
import importlib
import json
import math
import re

import numpy as np

from persona_robot_bench.kinematics import matrix_to_quat, pose_matrix, quat_to_matrix

FEATURES = ("exterior", "interior", "underside_label")
CAMERA_PATH = "/World/Cameras/Overview"
SAMPLE_HZ = 10
GRID_SIZE = 63
LID_RATE_RAD_S = 0.4
ARRAY = "native/object_inspection/measured_presentation_json"


def surface_grid(config, feature):
    """Sample current case surfaces authored by behavior_task_scene.make_object.

    The 12 mm case floor/lid and the label face are the authored geometry. XY
    extents come from this package's CONFIG, rather than the repaired branch.
    The CONFIG size spans the case incl. its closed lid (centered by
    bounds_offset), so the floor/label planes subtract that offset back out.
    """
    case_cfg = config["objects"]["case"]
    sx, sy, sz = case_cfg["size"]
    bz = float(case_cfg.get("bounds_offset", [0, 0, 0])[2])
    if feature == "exterior":
        extent, center, normal = (sx / 2 - .02, sy / 2 - .02), (0, -sy / 2, .012), (0, 0, 1)
    elif feature == "interior":
        extent, center, normal = (sx / 2 - .02, sy / 2 - .02), (0, 0, -sz / 2 + .012 + bz), (0, 0, 1)
    elif feature == "underside_label":
        extent, center, normal = (.085, .045), (0, 0, -sz / 2 - .0015 + bz), (0, 0, -1)
    else:
        raise ValueError("Unknown inspection surface")
    points = [[x, y, 0] for x in np.linspace(-extent[0], extent[0], 9)
              for y in np.linspace(-extent[1], extent[1], 7)]
    return np.asarray(points) + center, np.asarray(normal, dtype=float)


def camera_from_stage(stage):
    """Read the actual authored camera transform and optical parameters."""
    from pxr import UsdGeom
    prim = stage.GetPrimAtPath(CAMERA_PATH)
    if not prim or not prim.IsA(UsdGeom.Camera):
        raise RuntimeError("Task 27 requires its unchanged authored Overview camera")
    camera = UsdGeom.Camera(prim)
    world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
    return {"path": CAMERA_PATH, "position": world[:3, 3].tolist(),
            "rotation": world[:3, :3].tolist(), "focal_length_mm": float(camera.GetFocalLengthAttr().Get()),
            "horizontal_aperture_mm": float(camera.GetHorizontalApertureAttr().Get()),
            "vertical_aperture_mm": float(camera.GetVerticalApertureAttr().Get())}


def in_view(point, normal, camera):
    delta = np.asarray(point) - np.asarray(camera["position"])
    local = np.asarray(camera["rotation"]).T @ delta
    depth = -float(local[2])  # USD cameras look down their local -Z axis.
    focal = float(camera["focal_length_mm"])
    return bool(depth > .01 and float(np.asarray(normal) @ -delta) > 0
                and abs(local[0]) <= depth * camera["horizontal_aperture_mm"] / (2 * focal)
                and abs(local[1]) <= depth * camera["vertical_aperture_mm"] / (2 * focal))


def measure_features(config, case_pose, lid_pose, camera, query):
    """Count visible surface samples using nearest native PhysX collider hits.

    query(eye, unit_direction, max_distance) is supplied by trusted runtime
    instrumentation. Policy actions cannot provide its counts or hit results.
    """
    eye = np.asarray(camera["position"], dtype=float)
    case_cfg = config["objects"]["case"]
    result = {}
    for feature in FEATURES:
        pose = lid_pose if feature == "exterior" else case_pose
        body = (case_cfg["fold_joints"]["lid"]["link_path"] if feature == "exterior"
                else case_cfg["prim_path"])
        rotation = quat_to_matrix(pose["orientation_wxyz"])
        points, normal = surface_grid(config, feature)
        points = points @ rotation.T + pose["position"]
        normal = rotation @ normal
        visible = 0
        for point in points:
            if not in_view(point, normal, camera):
                continue
            delta = point - eye
            distance = float(np.linalg.norm(delta))
            if not math.isfinite(distance) or distance <= .01:
                continue
            hit = query(eye, delta / distance, distance + .01)
            collider, rigid = str(hit.get("collision", "")), str(hit.get("rigidBody", ""))
            target_hit = rigid == body or collider.startswith(body + "/")
            if (hit.get("hit") and target_hit
                    and abs(float(hit["distance"]) - distance) <= .008):
                visible += 1
        result[feature] = {"visible_count": visible, "sample_count": GRID_SIZE}
    return result


def presentation_events(config, samples, visibility):
    """Reduce measured geometry into native presentation events, without persona.

    A presentation window marks the generic observe phase of a skill. It does
    not name a feature; all surfaces are classified from measured body poses,
    measured lid angle, camera frustum and collider-ray visibility.
    """
    if not samples or not visibility:
        return []
    times = np.asarray([row["time"] for row in samples], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid measured inspection times")
    cfg = config["behavior"]
    candidates = {f: [] for f in FEATURES}
    previous = -math.inf
    for row in visibility:
        time = float(row["time_s"])
        if not math.isfinite(time) or time <= previous:
            raise ValueError("Visibility samples must strictly increase")
        previous = time
        index = int(np.searchsorted(times, time - 1e-8))
        if index >= len(samples) or abs(times[index] - time) > 1e-6:
            raise ValueError("Visibility is not aligned with measured poses")
        case = samples[index]["objects"]["case"]
        rotation = quat_to_matrix(case["orientation_wxyz"])
        lid = float(case["fold_angles_rad"]["lid"])
        geometry = {"exterior": abs(lid) < .10 and rotation[2, 2] > .85,
                    "interior": lid <= -1.2,
                    "underside_label": abs(lid) < .10 and rotation[2, 2] < -.85}
        if type(row.get("presentation_window")) is not bool:
            raise ValueError("Missing generic presentation-window observation")
        for feature in FEATURES:
            grid = row["features"][feature]
            count, size = grid["visible_count"], grid["sample_count"]
            if type(count) is not int or size != GRID_SIZE or not 0 <= count <= size:
                raise ValueError("Malformed measured surface grid")
            fraction = count / size
            candidates[feature].append({"time": time, "fraction": fraction,
                "valid": row["presentation_window"] and geometry[feature]
                         and fraction >= cfg["visible_fraction_min"],
                "yaw": math.atan2(rotation[1, 0], rotation[0, 0])})
    events = []
    for feature, rows in candidates.items():
        active, windows = [], []
        for row in rows + [{"valid": False}]:
            if row["valid"] and (not active or 0 < row["time"] - active[-1]["time"] <= 1 / SAMPLE_HZ + 1e-5):
                active.append(row)
            else:
                if active:
                    windows.append(active)
                active = [row] if row["valid"] else []
        for window in windows:
            if window[-1]["time"] - window[0]["time"] + 1e-8 < cfg["minimum_presentation_s"]:
                continue
            if feature == "exterior" and np.ptp(np.unwrap([r["yaw"] for r in window])) < cfg["minimum_rotation_rad"]:
                continue
            events.append({"type": "presentation", "feature": feature, "camera": "authored_overview_geometry",
                           "time": window[0]["time"], "end_time": window[-1]["time"],
                           "visible_fraction": min(r["fraction"] for r in window)})
    return sorted(events, key=lambda e: e["time"])


def _surface_toward_camera(position, camera):
    z = np.asarray(camera["position"]) - position
    z /= np.linalg.norm(z)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return matrix_to_quat(np.column_stack((x, y, z))).tolist()


TILT_TOWARD_CAMERA_RAD = math.radians(25)


def _tilt_toward_camera(env, camera):
    """The held case's orientation with its lid normal tilted toward the camera."""
    now = env.backend.object_matrix("case")
    toward = np.asarray(camera["position"], float) - now[:3, 3]
    axis = np.cross([0, 0, 1], [toward[0], toward[1], 0])
    axis /= np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    tilt = np.eye(3) + math.sin(TILT_TOWARD_CAMERA_RAD) * k + (1 - math.cos(TILT_TOWARD_CAMERA_RAD)) * k @ k
    return matrix_to_quat(tilt @ now[:3, :3]).tolist()


def _await_lid(env, skills, reached):
    for _ in range(180):
        skills._tick(env)
        if reached(env.backend.object_state()["case"]["fold_angles_rad"]["lid"]):
            return
    raise skills.SkillFailed("Measured lid did not reach its open presentation angle")


def inspect_case(env, style):
    """Existing planner/grasp/carry skills plus a declared limited-rate lid assist."""
    from persona_robot_bench.control import skills, motion
    if not env.backend.physics:
        raise skills.SkillFailed("Inspection needs measured PhysX body/camera visibility")
    if style not in ("exterior", "interior", "label"):
        raise skills.SkillFailed("Unknown inspection style")
    adapter = env.backend.adapter
    if not hasattr(adapter, "set_presentation_window") or not hasattr(adapter, "camera_geometry"):
        raise RuntimeError("Task 27 measured visibility instrumentation is unavailable")
    config = env.task.config
    original = copy.deepcopy(env.backend.object_state()["case"])
    position = np.asarray(original["position"], dtype=float)
    display = position + [0, 0, max(.22, config["objects"]["case"]["size"][0] / 2 + .04)]
    # The palm-down grasp rests on the lid, so the lid is opened before the hand arrives (a
    # held lid stalls under the palm) and stays open, as in the interior reference goal.
    adapter.set_lid_target(-math.pi / 2 if style == "interior" else 0.)
    if style == "interior":
        _await_lid(env, skills, lambda lid: lid <= -1.4)
    skills.pick(env, "case", speed_mps=.15, lift_only=True, lift_m=.12)
    # The standard station/IK/RRT path is planned against this current scene.
    skills.place(env, "case", display.tolist(), original["orientation_wxyz"],
                 speed_mps=.15, keep_level=False, release=False, yaw_options_deg=(0,))
    side = next(s for s, (name, _) in env.held.items() if name == "case")
    if style == "interior":
        target = _surface_toward_camera(display, adapter.camera_geometry)
        skills._turn_for_carry(env, side, "case", target)
        _await_lid(env, skills, lambda lid: lid <= -1.4)
    elif style == "exterior":
        # The camera sees the level lid at ~15 deg, mostly behind the hand on it: tilt the lid
        # toward the camera (inside the exterior pose's 0.85 uprightness) before turning it.
        skills._turn_for_carry(env, side, "case", _tilt_toward_camera(env, adapter.camera_geometry))
    elif style == "label":
        # The native task requires an upside-down case, independent of camera.
        now = motion.matrix_pose(env.backend.object_matrix("case"))["orientation_wxyz"]
        turn = pose_matrix([0, 0, 0], now)[:3, :3] @ np.diag([-1., 1., -1.])
        skills._turn_for_carry(env, side, "case", matrix_to_quat(turn).tolist())
    adapter.set_presentation_window(True)
    try:
        if style == "exterior":
            now = env.backend.object_matrix("case")[:3, :3]
            angle = -config["behavior"]["minimum_rotation_rad"] * 1.4
            spin = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
            skills._turn_for_carry(env, side, "case", matrix_to_quat(now @ spin).tolist())  # about the lid normal
        for _ in range(int(math.ceil((config["behavior"]["minimum_presentation_s"] + .5) * 30))):
            skills._tick(env)
    finally:
        adapter.set_presentation_window(False)
    if style != "interior":
        adapter.set_lid_target(0.)
        for _ in range(180):
            skills._tick(env)
            if abs(env.backend.object_state()["case"]["fold_angles_rad"]["lid"]) < .08:
                break
    skills.place(env, "case", position.tolist(), original["orientation_wxyz"],
                 speed_mps=.15, keep_level=False, yaw_options_deg=(0,), careful_folds=True)
    env.recorder.event(env.elapsed, "inspection_control_complete", style=style,
                       visibility_source="native PhysX rays from authored Overview camera")


def namespace():
    native = importlib.import_module("tasks.object_inspection.task_logic")
    config, personas = copy.deepcopy(native.CONFIG), copy.deepcopy(native.PERSONAS)
    dt = float(config["physics_dt"])

    def initial_robot_state(names):
        patterns = native.read_config("robot.json")["home_joint_positions_rad"]
        joints = {n: next((float(v) for p, v in patterns.items() if re.fullmatch(p, n)), 0.) for n in names}
        x, y, z = config["robot_mount"]["position"]
        w, _, _, qz = config["robot_mount"]["orientation_wxyz"]
        return {"joint_positions": joints, "base": {"x": x, "y": y, "pelvis_z": z,
                "yaw": 2 * math.atan2(qz, w), "pitch": 0.}}

    def reference_state(persona):
        from scripts.behavior_task_fixtures import fixture_state
        state = fixture_state(native._logic, persona)
        state["_synthetic_fixture"] = True
        return state

    def evaluate(state, persona, require_contacts=False):
        measured = copy.deepcopy(state)
        payload = measured.pop("_inspection_measurements", None)
        if isinstance(payload, dict) and not state.get("_synthetic_fixture"):
            try:
                events = presentation_events(config, payload.get("samples", []), payload.get("visibility", []))
                measured["_evidence"] = {"schema_version": 1, "origin": "simulator",
                                         "events": events, "samples": payload.get("samples", [])}
            except (KeyError, TypeError, ValueError, IndexError):
                measured.pop("_evidence", None)
        elif require_contacts:
            measured.pop("_evidence", None)
        return native.evaluate(measured, persona, require_contacts=require_contacts)

    def decode(episode):
        data = episode.arrays.get(ARRAY)
        if isinstance(data, np.ndarray) and data.ndim == 1 and data.dtype == np.uint8:
            try:
                value = json.loads(data.tobytes().decode())
                if isinstance(value, dict):
                    return value
            except (ValueError, UnicodeError):
                pass
        raise ValueError("Missing serialized measured inspection evidence")

    def validate_measurements(payload):
        if (not isinstance(payload, dict) or not payload.get("samples") or not payload.get("visibility")
                or payload.get("camera", {}).get("path") != CAMERA_PATH
                or payload.get("visibility_source") != "native_physx_raycast_closest"
                or payload.get("synthetic_fixture")):
            raise ValueError("Native inspection pose and camera-ray channels are unavailable")
        presentation_events(config, payload["samples"], payload["visibility"])

    def record_episode_evidence(episode, payload, *, synthetic=False):
        payload = copy.deepcopy(payload) if isinstance(payload, dict) else {}
        payload["synthetic_fixture"] = bool(synthetic)
        if not synthetic:
            if episode.meta.get("physics") is not True or episode.meta.get("scope") != "runtime":
                raise ValueError("Only measured runtime inspection evidence may be persisted")
            validate_measurements(payload)
        episode.arrays[ARRAY] = np.frombuffer(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode(), dtype=np.uint8).copy()
        episode.meta["native_evidence"] = {"array": ARRAY, "synthetic_fixture": bool(synthetic),
            "source": "measured_120hz_poses_and_10hz_native_physx_camera_rays", "sample_hz": 1 / dt,
            "visibility_hz": SAMPLE_HZ, "camera": CAMERA_PATH}
        episode.meta["assisted_lid"] = True

    def with_evidence(state, episode):
        measured = copy.deepcopy(state)
        measured.pop("_evidence", None)
        measured.pop("_inspection_measurements", None)
        from persona_robot_bench.evidence import evaluation_fixture
        synthetic = evaluation_fixture(episode.meta)
        measured["_synthetic_fixture"] = synthetic
        if not synthetic:
            payload = decode(episode)
            validate_measurements(payload)
            measured["_inspection_measurements"] = payload
        return measured

    def execution_audit(episode):
        payload = decode(episode)
        samples, visibility = payload.get("samples", []), payload.get("visibility", [])
        times = [s.get("time") for s in samples] if isinstance(samples, list) else []
        dense = (len(times) > 1 and all(type(t) in (int, float) and math.isfinite(t) for t in times)
                 and abs(times[0]) < 1e-8 and all(abs(b - a - dt) < 1e-5 for a, b in zip(times, times[1:])))
        visible_times = [r.get("time_s") for r in visibility] if isinstance(visibility, list) else []
        camera = payload.get("camera", {})
        sensor = bool(visible_times and camera.get("path") == CAMERA_PATH
                      and payload.get("visibility_source") == "native_physx_raycast_closest"
                      and abs(visible_times[0]) < 1e-8
                      and all(abs(b - a - 1 / SAMPLE_HZ) < 1e-5 for a, b in zip(visible_times, visible_times[1:])))
        events = []
        try:
            events = presentation_events(config, samples, visibility)
        except (KeyError, ValueError, TypeError, IndexError):
            sensor = False
        mutations, held = payload.get("mutations"), False
        declared = isinstance(mutations, list) and episode.meta.get("assisted_grasp") is True
        limits = [math.radians(v) for v in config["objects"]["case"]["fold_joints"]["lid"]["limits_deg"]]
        for row in mutations if isinstance(mutations, list) else []:
            kind = row.get("kind")
            if kind == "assisted_grasp" and row.get("object") == "case":
                declared &= type(row.get("held")) is bool and row["held"] != held
                held = row.get("held")
            elif kind == "object_pose" and row.get("object") == "case":
                declared &= held is True
            elif kind in ("base_pose", "kinematic_base_support"):
                declared &= episode.meta.get("track") == "skill"
            elif kind == "lid_joint_assist":
                before, after = row.get("before_rad", math.inf), row.get("after_rad", math.inf)
                declared &= (episode.meta.get("assisted_fixtures") is True
                             and min(limits) - 1e-5 <= after <= max(limits) + 1e-5
                             and abs(after - before) <= LID_RATE_RAD_S * dt + 1e-6)
            else:
                declared = False
        checks = {"dense_native_trace": bool(dense),
                  "native_trace_covers_episode": bool(dense and times[-1] >= float(episode.time[-1]) - 1.5 * dt),
                  "measured_camera_visibility": bool(sensor and dense and 0 <= times[-1] - visible_times[-1] <= 1 / SAMPLE_HZ + dt),
                  "declared_case_grasp_base_and_lid_assists_only": bool(declared and not held),
                  "not_synthetic": not (payload.get("synthetic_fixture") or episode.meta.get("evaluation_fixture")
                                        or episode.meta.get("native_evidence", {}).get("synthetic_fixture"))}
        return {"checks": checks, "metrics": {"samples": len(times), "visibility_samples": len(visible_times),
                "presentation_events": events, "visibility_proxy": "native collider rays; no OCR or image model"}}

    def isaac_adapter(persona="A"):
        import carb
        import omni.physx
        import omni.usd
        from scripts.behavior_task_isaac import BehaviorTask
        from scripts.task_kit_isaac import PersonalizedTask as Base, as_numpy, read_pose

        class MeasuredInspection(BehaviorTask):
            def __init__(self):
                super().__init__(native.ROOT, persona)
                self.camera_geometry = camera_from_stage(omni.usd.get_context().get_stage())
                self.query = omni.physx.get_physx_scene_query_interface()
                self.visibility, self.mutations = [], []
                self.presentation_window, self.lid_target = False, None

            def reset(self, *args, **kwargs):
                super().reset(*args, **kwargs)
                self.visibility, self.mutations = [], []
                self.presentation_window, self.lid_target = False, None

            def object_state(self):
                return Base.object_state(self)  # avoid copying the dense history on every observation

            def begin_benchmark_reset(self):
                self.samples, self.visibility, self.mutations = [], [], []
                self.elapsed = 0.

            def start_benchmark_audit(self):
                self.mutations = []

            def benchmark_mutation(self, kind, **details):
                self.mutations.append({"kind": kind, "time_s": self.elapsed, **details})

            def set_presentation_window(self, active):
                self.presentation_window = bool(active)

            def set_lid_target(self, value):
                limits = config["objects"]["case"]["fold_joints"]["lid"]["limits_deg"]
                if not math.isfinite(value) or not min(limits) <= math.degrees(value) <= max(limits):
                    raise ValueError("Inspection lid target exceeds authored joint limits")
                self.lid_target = float(value)

            def before_step(self, step_dt):
                super().before_step(step_dt)
                if self.lid_target is None:
                    return
                art = self.articulated["case"]
                values = as_numpy(art.get_dof_positions()).copy()
                if values.shape != (1, 1):
                    raise RuntimeError("Expected the current case's one authored lid joint")
                before = float(values[0, 0])
                after = before + float(np.clip(self.lid_target - before, -LID_RATE_RAD_S * step_dt, LID_RATE_RAD_S * step_dt))
                values[0, 0] = after
                art.set_dof_positions(values)
                art.set_dof_velocities(np.zeros_like(values))
                self.benchmark_mutation("lid_joint_assist", before_rad=before, after_rad=after)

            def record_step(self, step_dt, targets=None):
                if step_dt == 0:
                    self.elapsed, self.samples, self.visibility = 0., [], []
                super().record_step(step_dt)
                step = round(self.elapsed / dt)
                if step % round(1 / (SAMPLE_HZ * dt)):
                    return
                case_pose = self.samples[-1]["objects"]["case"]
                lid_path = config["objects"]["case"]["fold_joints"]["lid"]["link_path"]
                position, orientation = read_pose(self.links[lid_path])
                def raycast(eye, direction, distance):
                    return self.query.raycast_closest(carb.Float3(*eye), carb.Float3(*direction),
                                                       distance, bothSides=True)
                features = measure_features(config, case_pose,
                    {"position": position, "orientation_wxyz": orientation}, self.camera_geometry, raycast)
                # The common closed case is visible in the authored Overview.
                # Catch a missing/unsynchronized ray interface before policy
                # execution, instead of manufacturing a zero-success batch.
                if step == 0 and not any(f["visible_count"] for f in features.values()):
                    raise RuntimeError("Task27 initial camera/ray sensor cannot observe its authored case; no scored policy attempt")
                self.visibility.append({"time_s": self.elapsed, "presentation_window": self.presentation_window,
                                        "features": features})

            def benchmark_evidence(self):
                return {"samples": self.samples, "visibility": self.visibility,
                        "camera": self.camera_geometry, "visibility_source": "native_physx_raycast_closest",
                        "mutations": self.mutations}
        return MeasuredInspection()

    from persona_robot_bench.native_action_schema import action_schema, choice
    schemas = [action_schema("inspect_case", {"style": choice(*sorted({p["preferences"]["style"] for p in personas.values()}))})]

    return {"ROOT": native.ROOT, "CONFIG": config, "PERSONAS": personas, "read_config": native.read_config,
            "initial_state": native.initial_state, "seeded_initial_state": lambda seed: native.initial_state(),
            "initial_robot_state": initial_robot_state, "reference_state": reference_state,
            "evaluate": evaluate, "make_observation": native.make_observation,
            "expert_plan": lambda persona: [{"skill": "inspect_case", "style": personas[persona]["preferences"]["style"]}],
            "skill_handlers": {"inspect_case": inspect_case}, "external_action_schemas": schemas, "isaac_adapter": isaac_adapter,
            "record_episode_evidence": record_episode_evidence, "with_evidence": with_evidence,
            "execution_audit": execution_audit, "_prb_evidence": {"velocities": False, "trajectory": None}}

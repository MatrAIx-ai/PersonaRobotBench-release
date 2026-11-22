"""Task 35 passage bridge with measured door/doorstop PhysX support contacts.

Robot motion uses the existing assisted fixture/pick/place planner. The native
runtime moves the benchmark participant and samples poses. This module adds a
read-only contact subscription for the prop-open persona's required evidence.
"""
import copy
import importlib
import json
import math
import re

import numpy as np

SUPPORTED = ("door_assistance",)
EVIDENCE = "_evidence"
NATIVE_SKILL = {"door_assistance": "await_passage"}

DOOR_HANDLE_FRONT_LOCAL = (-0.96, -0.095, 1.0)  # the front of the door's handle bar, from its hinge (the
                                                # link's origin; `behavior_task_scene.py`), toward the robot
DOOR_OPEN_DEG = 80.0   # ... opened this wide (the person walks through from 70 degrees)
DOOR_HELD_BACK_DEG = 68.0  # ... first to just short of that; the robot then steps round past the door's free end to
DOOR_LAST_STROKE_XY = (0.45, -1.42)  # here, so that the stroke past 70 degrees is made from a stance right of the
                                     # person's path: from one nearer, in line with the door, the folded arm reached
                                     # 9 cm into it as the person set off (kinematic plan, the person walked as under
                                     # physics)
DOOR_CLOSING_VIA_DEG = 40.0  # user A: closed in two operates, through this (one runs out of grasps short of closed)
DOOR_WAIT_XY = (0.85, -1.35)  # ... the robot then steps aside here, right of the doorway, out of the person's way
                              # and of the door's swing (the spec's stance keep_out)
DOOR_PROPPED_DEG = 73.5  # ... and, for the doorstop, eased back to this onto the doorstop set down near its free
                         # end, which it touches at 74 degrees (the door has no closer: it stays where it is left,
                         # and the push is what presses it on the doorstop)


def await_passage(env, object="human", beyond_y=.8, timeout_s=30.):
    from .control.skills import SkillFailed, _tick
    if env.task.config.get("task_type") != "door_assistance" or not env.backend.physics:
        raise SkillFailed("Passage requires the native door task running under PhysX")
    if object not in env.task.config["objects"] or not math.isfinite(timeout_s) or not 0 < timeout_s <= 60:
        raise SkillFailed("Invalid passage object or wait budget")
    start, beyond_since = env.elapsed, None
    while True:
        if env.done or env.elapsed - start > timeout_s:
            raise SkillFailed("The measured participant did not pass the open door in time")
        _tick(env)
        if float(env.backend.object_matrix(object)[1, 3]) >= beyond_y:
            beyond_since = env.elapsed if beyond_since is None else beyond_since
            if env.elapsed - beyond_since >= .3:
                break
        else:
            beyond_since = None
    env.recorder.event(env.elapsed, "native_passage_observed", object=object, beyond_y=beyond_y)


def adapter_namespace(folder):
    if folder not in SUPPORTED:
        raise ValueError(f"{folder} is not a contributed behaviour task with a benchmark adapter")
    native = importlib.import_module(f"tasks.{folder}.task_logic")
    config = copy.deepcopy(native.CONFIG)
    config["objects"]["human"]["movable"] = False
    synthetic = native.read_config("synthetic_evidence.json")["states"]
    dt = float(config["physics_dt"])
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
        """Start at the package's authored mount and reset joint posture."""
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
        state.update({key: copy.deepcopy(value) for key, value in synthetic[persona].items() if key != EVIDENCE})
        state[EVIDENCE] = copy.deepcopy(synthetic[persona][EVIDENCE])
        state["_synthetic_fixture"] = True
        return state

    def evaluate(state, persona, require_contacts=False):
        """The package's evaluator on the measured (or, for a reference goal, synthetic) history."""
        if require_contacts and (state.get("_synthetic_fixture")
                                 or state.get(EVIDENCE, {}).get("origin") == "synthetic_fixture"):
            state = copy.deepcopy(state)
            state.pop(EVIDENCE, None)
        return native.evaluate(state, persona, require_contacts=require_contacts)

    def make_observation(state, persona):
        observation = native.make_observation(state, persona)
        observation["native_skill"] = NATIVE_SKILL[folder]
        return observation

    def expert_plan(persona):
        style = native.PERSONAS[persona]["preferences"]["style"]
        behavior = config["behavior"]
        passed = {"skill": "await_passage", "object": "human", "beyond_y": behavior["passage_y"] + .2}

        def door(value):  # by the pull handle the spec declares (`fixture_handles`)
            return {"skill": "operate", "fixture": "door", "value": float(value)}

        # Open the door toward the robot's side by its declared handle, in strokes from stances outside the
        # swing the spec keeps out (`stance.keep_out`): to just short of open_angle_rad, then, from past the
        # door's free end, on to DOOR_OPEN_DEG (the package walks the person through once it stands at least
        # open_angle_rad). The robot then steps aside right of the doorway, out of the person's way.
        hinge = config["fixtures"]["door"]["link_initial_position"]
        c, s = math.cos(math.radians(DOOR_HELD_BACK_DEG)), math.sin(math.radians(DOOR_HELD_BACK_DEG))
        hx, hy = DOOR_HANDLE_FRONT_LOCAL[:2]  # the door swings counter-clockwise about its hinge
        handle = (hinge[0] + c * hx - s * hy, hinge[1] + s * hx + c * hy)
        round_past = {"skill": "move_base", "x": DOOR_LAST_STROKE_XY[0], "y": DOOR_LAST_STROKE_XY[1],
                      "yaw": math.atan2(handle[1] - DOOR_LAST_STROKE_XY[1], handle[0] - DOOR_LAST_STROKE_XY[0])}
        aside = {"skill": "move_base", "x": DOOR_WAIT_XY[0], "y": DOOR_WAIT_XY[1], "yaw": math.pi / 2}
        actions = [door(math.radians(DOOR_HELD_BACK_DEG)), round_past, door(math.radians(DOOR_OPEN_DEG)), aside, passed]
        if style == "close":
            # Through DOOR_CLOSING_VIA_DEG: one operate runs out of grasps short of closed.
            actions += [door(math.radians(DOOR_CLOSING_VIA_DEG)), door(0.0)]
        elif style == "ajar":
            lo, hi = behavior["ajar_range_rad"]
            actions.append(door((lo + hi) / 2))
        else:
            target = native.read_config("reference_goals.json")[persona]["doorstop"]
            actions += [{"skill": "pick", "object": "doorstop"},
                        {"skill": "place", "object": "doorstop", "position": list(target["position"]),
                         "orientation_wxyz": list(target["orientation_wxyz"])},
                        # Ease the door back onto the doorstop's pad: the push is what presses it on.
                        door(math.radians(DOOR_PROPPED_DEG))]
        return actions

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
                                           "synthetic_fixture": bool(synthetic), "sample_hz": 1. / dt}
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
        contacts_match = False
        try:
            raw = audit["doorstop_contact_reports"]
            reported = [event for event in decoded["events"] if event["type"] == "support_contact"]
            expected = []
            for row in raw:
                reports = row["reports"]
                count = sum(item["points"] for item in reports)
                position = (sum(np.asarray(item["position"]) * item["points"] for item in reports) / count).tolist()
                expected.append({"type": "support_contact", "time": row["time_s"], "body": "door", "other": "doorstop",
                                 "force_n": sum(item["impulse_Ns"] for item in reports) / dt, "position": position})
            contacts_match = len(expected) == len(reported) and all(
                actual["type"] == wanted["type"] and actual["body"] == wanted["body"]
                and actual["other"] == wanted["other"]
                and math.isclose(actual["time"], wanted["time"], abs_tol=1e-12)
                and math.isclose(actual["force_n"], wanted["force_n"], abs_tol=1e-12)
                and np.allclose(actual["position"], wanted["position"], rtol=0, atol=1e-12)
                for actual, wanted in zip(reported, expected))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pass
        checks = {"dense_native_trace": dense and gap <= 1.5 * dt,
                  "native_trace_covers_episode": dense and times[-1] >= end - 1.5 * dt,
                  "no_undocumented_state_writes": isinstance(mutations, list) and all(row.get("kind") in {"kinematic_base_support", "base_pose", "assisted_grasp", "object_pose", "assisted_fixture"} for row in mutations),
                  "native_contact_capture_available": isinstance(audit, dict) and audit.get("contact_capture") == "native_physx_contact_report" and audit.get("contact_errors") == [],
                  "support_events_match_native_impulse_reports": contacts_match}
        return {"checks": checks, "metrics": {"samples": len(times), "max_gap_s": gap if dense else None,
                                              "mutations": mutations}}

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
        meta = {"episode_id": f"{folder}-{persona}-structured-kinematic-s{seed:04d}",
                "task": folder, "persona": persona, "seed": seed, "split": None,
                "conditioning": "structured", "track": "kinematic", "policy": "package_reference",
                "physics": False, "assisted_grasp": None, "scope": "geometry_only",
                "record_hz": float(record_hz), "object_names": list(config["objects"]), "fixture_names": [],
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
                self.links.update(self.fixture_links)
                self._contact_current, self._contact_reports, self._contact_errors = [], [], []
                self._contact_dt, self._capture_contacts = dt, False
                from omni.physx import get_physx_simulation_interface
                from pxr import PhysxSchema
                import omni.usd
                stage = omni.usd.get_context().get_stage()
                self._door_path = config["fixtures"]["door"]["link_path"]
                self._stop_path = config["objects"]["doorstop"]["prim_path"]
                for path in (self._door_path, self._stop_path):
                    prim = stage.GetPrimAtPath(path)
                    if not prim:
                        raise RuntimeError("Door support contact body was not found: " + path)
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                self._support_subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._receive_support)
                if self._support_subscription is None:
                    raise RuntimeError("Native door support contact reports are unavailable")

            def _receive_support(self, headers, data):
                if not self._capture_contacts:
                    return
                try:
                    from pxr import PhysicsSchemaTools
                    for header in headers:
                        actors = {str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                                  str(PhysicsSchemaTools.intToSdfPath(header.actor1))}
                        if actors != {self._door_path, self._stop_path} or not header.num_contact_data:
                            continue
                        points, impulse = [], 0.
                        for index in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                            row = data[index]
                            point = np.asarray(row.position, dtype=float)
                            if point.shape != (3,) or not np.isfinite(point).all():
                                raise ValueError("Malformed native support contact position")
                            points.append(point)
                            impulse += float(np.linalg.norm(np.asarray(row.impulse, dtype=float)))
                        if not math.isfinite(impulse):
                            raise ValueError("Malformed native support contact impulse")
                        self._contact_current.append({"position": np.mean(points, axis=0).tolist(),
                                                      "force_n": impulse / self._contact_dt,
                                                      "impulse_Ns": impulse, "points": len(points)})
                except Exception as error:
                    self._contact_errors.append(f"{type(error).__name__}: {error}")

            def _move_participant(self, name, position):
                if self._kinematic_sim_view is None:
                    from isaacsim.core.simulation_manager import SimulationManager
                    if SimulationManager.get_backend() == "numpy":
                        self._kinematic_sim_view = SimulationManager.get_physics_sim_view()
                super()._move_participant(name, position)

            def before_step(self, delta):
                self._contact_current = []
                self._contact_dt = delta
                super().before_step(delta)

            def object_state(self):
                # The light state for observations and recording; the history goes through benchmark_evidence.
                return Base.object_state(self)

            def record_step(self, dt, phase="policy", targets=None):
                super().record_step(dt)
                if dt > 0 and self._contact_errors:
                    raise RuntimeError("Native door support instrumentation failed: " + self._contact_errors[-1])
                if dt > 0 and self._contact_current:
                    count = sum(row["points"] for row in self._contact_current)
                    position = (sum(np.asarray(row["position"]) * row["points"] for row in self._contact_current) / count).tolist()
                    event = {"type": "support_contact", "time": self.elapsed, "body": "door", "other": "doorstop",
                             "force_n": sum(row["impulse_Ns"] for row in self._contact_current) / dt,
                             "position": position}
                    self.record_event(event)
                    self._contact_reports.append({"time_s": self.elapsed, "reports": list(self._contact_current)})

            def begin_benchmark_reset(self):
                self.mutations, self._audit_active = [], False
                self._contact_current, self._contact_reports, self._contact_errors = [], [], []
                self._capture_contacts = False

            def start_benchmark_audit(self):
                self._audit_active = True
                self._capture_contacts = True

            def benchmark_mutation(self, kind, **details):
                if self._audit_active:
                    self.mutations.append({"step": len(self.samples), "kind": kind, **details})

            def benchmark_evidence(self):
                return {"samples": self.samples, "events": self.events,
                        "audit": {"mutations": list(self.mutations), "contact_errors": list(self._contact_errors),
                                  "contact_capture": "native_physx_contact_report",
                                  "doorstop_contact_reports": list(self._contact_reports)}}

        return BenchmarkBehaviorTask(persona)

    from .native_action_schema import action_schema, POSITIVE
    schemas = [action_schema("await_passage", {}, {"object": {"type": "string", "enum": ["human"]},
                "beyond_y": {"type": "number"}, "timeout_s": POSITIVE})]

    return {"CONFIG": config, "PERSONAS": native.PERSONAS, "read_config": native.read_config,
            "EVIDENCE_ARRAY": evidence_array, "AUDIT_ARRAY": audit_array, "NATIVE_SKILL": NATIVE_SKILL[folder],
            "FIXED_BASE": False, "BENCHMARK_SETTLE_STEPS": 30,
            "initial_robot_state": initial_robot_state, "initial_state": initial_state,
            "seeded_initial_state": seeded_initial_state, "reference_state": reference_state,
            "evaluate": evaluate, "make_observation": make_observation, "expert_plan": expert_plan,
            "record_episode_evidence": record_episode_evidence, "with_evidence": with_evidence,
            "execution_audit": execution_audit, "reference_episode": reference_episode,
            "isaac_adapter": isaac_adapter, "skill_handlers": {"await_passage": await_passage},
            "external_action_schemas": schemas}

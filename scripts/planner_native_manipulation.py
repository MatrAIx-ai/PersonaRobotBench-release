"""Measured Task 17/19 native experts inside the standard physical recorder.

Only joint-drive commands are issued. Original scenes, policies, contact
extraction and evaluate_episode implementations are imported unchanged.
"""
import copy
from contextlib import contextmanager
import importlib
import json
import math
import re
import sys


POLICIES = {"breakfast_preparation": ("NativeBreakfastPolicy", "prepare_breakfast"),
            "product_photography": ("NativeCameraPolicy", "frame_product")}


class CallbackErrorLatch:
    """Move Python callback failures out of the PhysX callback boundary."""
    def __init__(self):
        self.error = None

    def wrap(self, callback, label):
        def guarded(*args, **kwargs):
            try:
                return callback(*args, **kwargs)
            except Exception as exc:
                if self.error is None:
                    self.error = f"{label}: {type(exc).__name__}: {exc}"
                return None
        return guarded

    def check(self):
        if self.error is not None:
            raise RuntimeError("Native contact callback failed: " + self.error)


@contextmanager
def guard_callback_construction(methods, latch):
    """Bind guarded methods into subscriptions; restore original classes immediately.

    Workers create one task in a fresh process. A subscription retains the bound
    guarded callback after this constructor-only patch is restored. Original
    task source and subsequent class method lookups remain unchanged.
    """
    originals = []
    try:
        for cls, name in methods:
            original = getattr(cls, name)
            originals.append((cls, name, original))
            setattr(cls, name, latch.wrap(original, f"{cls.__name__}.{name}"))
        yield
    finally:
        for cls, name, original in reversed(originals):
            setattr(cls, name, original)


class FixedSceneObject:
    """Expose a static photo prop to backend reset without authoring new poses."""
    def __init__(self, name, state_reader):
        self.name, self.state_reader = name, state_reader

    def get_world_poses(self):
        import numpy as np
        pose = self.state_reader()[self.name]
        return np.asarray([pose["position"]]), np.asarray([pose["orientation_wxyz"]])

    def set_world_poses(self, positions, orientations):
        import numpy as np
        actual_p, actual_q = self.get_world_poses()
        q = np.asarray(orientations)
        same_rotation = (np.allclose(actual_q, q, atol=1e-6, rtol=0)
                         or np.allclose(actual_q, -q, atol=1e-6, rtol=0))
        if not np.allclose(actual_p, positions, atol=1e-6, rtol=0) or not same_rotation:
            raise ValueError("Native camera background differs from the authored fixed scene")


def drive_policy(env, policy, *, max_duration_s=90.0):
    """Keep the source policy's 120 Hz clock, rather than advancing four ticks per command."""
    from persona_robot_bench.control.skills import SkillFailed
    dt = float(env.backend.dt)
    old_substeps, started = env.substeps, env.elapsed
    env.substeps = 1
    try:
        while env.elapsed - started < max_duration_s:
            if env.done:
                raise TimeoutError
            observation = env.backend.adapter.observations()
            try:
                action = policy.step(observation, dt)
            except (ValueError, RuntimeError) as exc:
                # Native grasp, IK and tracking checks are controller failures.
                # Missing/malformed observations and broken sensor APIs propagate.
                raise SkillFailed(str(exc)) from exc
            targets = action.get("joint_targets_rad")
            if not isinstance(targets, dict) or any(not math.isfinite(float(v)) for v in targets.values()):
                raise ValueError("Native policy produced malformed joint targets")
            env.backend.adapter.phase = action.get("phase", "native_policy")
            env._apply(joints=targets)
            if action.get("done"):
                return
        raise SkillFailed("native manipulation exceeded its action time budget")
    finally:
        env.substeps = old_substeps


def adapter_namespace(folder):
    if folder not in POLICIES:
        raise ValueError("Only breakfast and product photography have this native bridge")
    import numpy as np
    native = importlib.import_module(f"tasks.{folder}.task_logic")
    config, dt = native.CONFIG, float(native.CONFIG["physics_dt"])
    evidence_array = f"native/{folder}/trace_json"
    audit_array = f"native/{folder}/audit_json"
    policy_class_name, skill_name = POLICIES[folder]

    def initial_robot_state(joint_names):
        patterns = native.read_config("robot.json")["home_joint_positions_rad"]
        joints = {name: next((float(v) for pattern, v in reversed(list(patterns.items()))
                              if re.fullmatch(pattern, name)), 0.) for name in joint_names}
        mount = config["robot_mount"]
        x, y, z = mount["position"]
        w, _, _, qz = mount["orientation_wxyz"]
        return {"joint_positions": joints,
                "base": {"x": x, "y": y, "pelvis_z": z, "yaw": 2 * math.atan2(qz, w), "pitch": 0.}}

    def seeded_initial_state(seed):
        # Original native policies are fixed-scene experts. Seeds identify
        # repeated trials; no unimplemented randomization is claimed.
        return copy.deepcopy(native.initial_state())

    def encode(value):
        return np.frombuffer(json.dumps(value, separators=(",", ":"), allow_nan=False).encode(), dtype=np.uint8).copy()

    def decode(episode, key):
        value = episode.arrays.get(key)
        if not isinstance(value, np.ndarray) or value.ndim != 1 or value.dtype != np.uint8:
            raise ValueError(f"Missing measured native evidence array: {key}")
        return json.loads(value.tobytes().decode())

    def validate_rows(rows):
        from scripts.manipulation_scoring import validate_trace
        validate_trace(rows, native._logic)
        # An invalid channel is not an unsuccessful task attempt.
        for persona in native.PERSONAS:
            result = native.evaluate_episode(rows, persona)
            if result.get("error"):
                raise ValueError(f"Native sensor/trace scoring failed: {result['error']}")

    def record_episode_evidence(episode, evidence, *, synthetic=False):
        if synthetic or episode.meta.get("evaluation_fixture") or episode.meta.get("synthetic_fixture"):
            raise ValueError("Synthetic evidence cannot enter a native physical trial")
        if episode.meta.get("physics") is not True or episode.meta.get("scope") != "runtime":
            raise ValueError("Native manipulation requires measured PhysX runtime evidence")
        if not isinstance(evidence, dict) or evidence.get("origin") != "native_physx":
            raise ValueError("Native physical sensor provenance is missing")
        validate_rows(evidence.get("trace"))
        audit = evidence.get("audit", {})
        if audit.get("sensor_health") is not True:
            raise ValueError("Native contact sensor subscriptions are unavailable")
        episode.arrays[evidence_array] = encode(evidence["trace"])
        episode.arrays[audit_array] = encode(audit)
        episode.meta["native_evidence"] = {"array": evidence_array, "audit_array": audit_array,
                                          "source": "measured_native_physx", "synthetic_fixture": False,
                                          "sample_hz": 1 / dt, "layout": "fixed_authored_scene"}

    def with_evidence(state, episode):
        meta = episode.meta
        if (meta.get("physics") is not True or meta.get("scope") != "runtime"
                or meta.get("evaluation_fixture") or meta.get("synthetic_fixture")):
            raise ValueError("A measured native runtime episode is required")
        rows, audit = decode(episode, evidence_array), decode(episode, audit_array)
        if audit.get("sensor_health") is not True:
            raise ValueError("Native sensor health was not established")
        validate_rows(rows)
        output = copy.deepcopy(state)
        output["_trajectory"] = rows
        return output

    def execution_audit(episode):
        rows, audit = decode(episode, evidence_array), decode(episode, audit_array)
        validate_rows(rows)
        end = float(episode.time[-1]) if len(episode.time) else math.inf
        mutations = audit.get("mutations")
        return {"checks": {"dense_native_trace": len(rows) > 1,
                           "native_trace_covers_episode": rows[-1]["time_s"] >= end - 1.5 * dt,
                           "no_assisted_state_writes": mutations == [],
                           "native_contact_sensors_available": audit.get("sensor_health") is True},
                "metrics": {"samples": len(rows), "sample_hz": 1 / dt, "mutations": mutations}}

    def before_physics_setup(stage):
        from tasks.beverage_selection._support.scene_setup import configure_stage
        configure_stage(stage)

    def isaac_adapter(persona="A"):
        # Breakfast's original module uses an unqualified task_logic import.
        # Bind it temporarily, then restore any other task's global alias.
        previous = sys.modules.get("task_logic")
        sys.modules["task_logic"] = native
        try:
            module = importlib.import_module(f"tasks.{folder}.isaac_task")
        finally:
            if previous is None:
                sys.modules.pop("task_logic", None)
            else:
                sys.modules["task_logic"] = previous

        class MeasuredManipulationTask(module.PersonalizedTask):
            def __init__(self, persona):
                self._contact_errors = CallbackErrorLatch()
                if folder == "breakfast_preparation":
                    from tasks.breakfast_preparation.contacts import FoodContacts
                    from tasks.beverage_selection._support.global_contacts import GlobalRobotContacts
                    callbacks = [(FoodContacts, "_on_report"), (GlobalRobotContacts, "receive")]
                else:
                    from tasks.product_photography.contacts import CameraContacts
                    callbacks = [(CameraContacts, "receive")]
                with guard_callback_construction(callbacks, self._contact_errors):
                    super().__init__(persona)
                if folder == "product_photography":
                    self.objects = {name: (self.camera if name == "camera" else FixedSceneObject(name, self.object_state))
                                    for name in config["objects"]}
                self.mutations, self._audit_active = [], False

            def begin_benchmark_reset(self):
                self.mutations, self._audit_active = [], False

            def before_step(self, dt):
                self._contact_errors.check()
                return super().before_step(dt)

            def record_step(self, dt, phase="policy", targets=None):
                self._contact_errors.check()
                if dt == 0:
                    # Native camera velocity differencing cannot accept dt=0.
                    if folder == "product_photography":
                        self.previous_state = self.object_state()
                        self.initial_bottom = native._logic.validate_state(self.previous_state)["camera"][0][2]
                    self.start_recording()
                else:
                    self.after_step(dt)

            def start_benchmark_audit(self):
                self._audit_active = True

            def benchmark_mutation(self, kind, **details):
                if self._audit_active:
                    self.mutations.append({"step": self.step_index, "kind": kind, **details})

            def benchmark_evidence(self):
                self._contact_errors.check()
                healthy = getattr(self.ledger, "subscription", None) is not None
                if folder == "breakfast_preparation":
                    healthy = healthy and getattr(self.contacts, "subscription", None) is not None
                return {"origin": "native_physx", "trace": copy.deepcopy(self.trace),
                        "audit": {"sensor_health": bool(healthy), "mutations": list(self.mutations)}}

        return MeasuredManipulationTask(persona)

    profiles = ({"muffin": "A", "cookie": "B"} if folder == "breakfast_preparation" else
                {"high_far": "A", "low_near": "B", "overhead": "C"})
    argument = "food" if folder == "breakfast_preparation" else "viewpoint"

    def selected_native_skill(env, max_duration_s=90.0, **parameters):
        """The model selects the physical profile; target persona is never consulted."""
        from persona_robot_bench.control.skills import SkillFailed
        selected = parameters.get(argument)
        if selected not in profiles or set(parameters) != {argument}:
            raise ValueError(f"{skill_name} requires explicit {argument}: {list(profiles)}")
        if env.task.entry.folder != folder or env.backend.physics is not True:
            raise ValueError("Native skill task/backend mismatch")
        if not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 120:
            raise ValueError("Invalid native skill time budget")
        adapter = env.backend.adapter
        if adapter.benchmark_evidence()["audit"]["sensor_health"] is not True:
            raise ValueError("Native contact instrumentation is unavailable")
        class SelectedProfile:
            persona = profiles[selected]
            def __getattr__(self, name):
                return getattr(adapter, name)
        policy_class = getattr(importlib.import_module(f"tasks.{folder}.native_policy"), policy_class_name)
        try:
            policy = policy_class(SelectedProfile(), "baseline")
        except ValueError as exc:
            raise SkillFailed(str(exc)) from exc
        try:
            drive_policy(env, policy, max_duration_s=max_duration_s)
        finally:
            env.recorder.event(env.elapsed, "native_manipulation", task=folder, selected_parameters={argument: selected},
                               tracking_errors=list(policy.tracking_errors),
                               controller=f"{folder}.native_policy.{policy_class_name}", control_hz=1 / dt)

    def native_skill(env, **parameters):
        return selected_native_skill(env, **parameters)

    from persona_robot_bench.native_action_schema import action_schema, choice, POSITIVE
    schemas = [action_schema(skill_name, {argument: choice(*profiles)}, {"max_duration_s": POSITIVE})]

    def expert_plan(persona):
        selected = next(name for name, profile in profiles.items() if profile == persona)
        return [{"skill": skill_name, argument: selected}]

    return {"CONFIG": config, "PERSONAS": native.PERSONAS, "ROOT": native.ROOT,
            "read_config": native.read_config, "initial_state": native.initial_state,
            "reference_state": native.reference_state, "seeded_initial_state": seeded_initial_state,
            "initial_robot_state": initial_robot_state, "make_observation": native.make_observation,
            "evaluate": native.evaluate, "expert_plan": expert_plan,
            "skill_handlers": {skill_name: native_skill}, "external_action_schemas": schemas, "NATIVE_SKILL": skill_name,
            "FIXED_BASE": True, "PRESERVE_AUTHORED_SELF_COLLISION": True,
            "BENCHMARK_SETTLE_STEPS": 60, "before_physics_setup": before_physics_setup,
            "isaac_adapter": isaac_adapter, "record_episode_evidence": record_episode_evidence,
            "with_evidence": with_evidence, "execution_audit": execution_audit}

"""Bind seven original synthetic predicates without changing valid goal sets."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from scripts.repository_paths import repository_path

from .goal_state import evaluate_goal_state, predicate_result, unevaluated_result

TASK_PACKAGES = (
    "shared_desk", "glass_organization", "lift_table", "travel_packing",
    "coffee_station", "shoe_storage", "laundry_organization",
)


def _root(root=None):
    return Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]


def load_task_logic(task_package, root=None):
    if task_package not in TASK_PACKAGES:
        raise ValueError(f"No implemented original task package: {task_package}")
    path = repository_path(Path(task_package) / "task_logic.py", _root(root))
    spec = importlib.util.spec_from_file_location("_persona_native_" + task_package, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_contract(task_package, root=None):
    root = _root(root)
    if task_package not in TASK_PACKAGES:
        raise ValueError(f"No implemented original task package: {task_package}")
    package = repository_path(task_package, root)
    files = [package / "task_logic.py", package / "isaac_task.py", package / "run_task.py",
             package / "config/task.json", package / "config/personas.json"]
    if (package / "scene_state.py").exists():
        files.append(package / "scene_state.py")
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    version = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"id": f"synthetic:{task_package}:native_goal", "version": version,
            "validated": True, "personalization": "what_to_do",
            "source": {"kind": "original_benchmark_authored_predicates", "files_sha256": hashes},
            "semantic_verifier": f"{task_package}/task_logic.py:evaluate+runtime_stationarity_if_applicable",
            "persona_execution_applicable": False,
            "persona_execution_inapplicable_reason": "Original task personalizes the accepted goal state; no additional execution-style constraint is authored.",
            "state_contract": "Original package object state, including articulated garment/link/contact state where applicable",
            "reference_goals_are_examples_only": True,
            "runtime_stationarity": {"linear_speed_lt_m_s": 0.015, "angular_speed_lt_rad_s": 0.1,
                                     "temporal_scope": "scoring_instant; no dwell interval asserted"}}


def reference_state(task_package, persona, root=None):
    """Evaluator fixture only. Never return this through policy conditioning."""
    logic = load_task_logic(task_package, root)
    if hasattr(logic, "reference_state"):
        return logic.reference_state(persona)
    state = logic.initial_state()
    for name, position in logic.read_config("reference_goals.json")[persona].items():
        state[name]["position"] = list(position)
    return state


def _missing_state(logic, state, persona, scope):
    missing = []
    if not isinstance(state, dict):
        return ["object_state"]
    for name, cfg in logic.CONFIG["objects"].items():
        pose = state.get(name)
        if not isinstance(pose, dict):
            missing.append(name)
            continue
        for field in ("position", "orientation_wxyz"):
            if field not in pose:
                missing.append(name + "." + field)
        if cfg.get("fold_joints"):
            angles = pose.get("fold_angles_rad")
            for key in cfg["fold_joints"]:
                if not isinstance(angles, dict) or key not in angles:
                    missing.append(name + ".fold_angles_rad." + key)
            if scope == "runtime" and "world_corners" not in pose:
                missing.append(name + ".world_corners")
    if scope == "runtime" and logic.CONFIG.get("task_type") == "laundry":
        prefs = logic.PERSONAS[persona]["preferences"]
        for name, cfg in logic.CONFIG["objects"].items():
            if cfg["movable"] and prefs.get(name + "_storage") == "hanger":
                pose = state.get(name)
                if not isinstance(pose, dict) or "hanger_contact" not in pose:
                    missing.append(name + ".hanger_contact")
    return missing


def _native_evaluate(logic, state, persona, scope):
    if logic.ROOT.name == "shared_desk":
        return logic.evaluate(state, persona)
    return logic.evaluate(state, persona, require_contacts=scope == "runtime")


def runtime_provenance(native_result):
    """Only explicit launcher provenance can make a policy trial eligible."""
    result = native_result
    initial = result.get("initial_layout")
    manual = "manual_table_height_m" in result
    fixture = initial in ("A", "B") or result.get("mode") == "reference"
    policy = result.get("policy")
    kind = ("manual_control" if manual else "reference_fixture" if fixture else
            "policy_execution" if policy else "runtime_inspection")
    provenance = {"kind": kind, "policy": policy, "initial_layout": initial,
            "started_from_initial": initial == "initial", "manual_control": manual,
            "reference_fixture": fixture, "replay": False,
            "policy_actions_executed": result.get("policy_actions_executed"),
            "source": "native_task_launcher"}
    if "policy_steps_executed" in result:
        provenance["policy_steps_executed"] = result["policy_steps_executed"]
    return provenance


def wrap_synthetic_score(task_package, native_result, *, persona=None, root=None,
                         provenance=None, scope="runtime", state=None):
    """Keep legacy fields and qualify the original semantic and physical checks.

    Geometry fixtures can PASS their geometric contract but are excluded from
    policy denominators. Runtime requires the native stationarity check and all
    runtime-specific state evidence; missing contacts are not observed no-contact.
    """
    native = deepcopy(native_result)
    logic = load_task_logic(task_package, root)
    contract = synthetic_contract(task_package, root)
    persona = persona or native.get("persona")
    if persona not in logic.PERSONAS:
        raise ValueError("Unknown persona for original task")
    if native.get("persona") is not None and native["persona"] != persona:
        raise ValueError("Native result belongs to a different persona")
    if scope not in ("runtime", "geometry_only"):
        raise ValueError("Synthetic scope must be runtime or geometry_only")
    provenance = deepcopy(provenance) if provenance is not None else runtime_provenance(native)
    if state is None:
        state = native.get("final_object_state")
    aux = deepcopy(native.get("auxiliary_metrics", {}))
    aux["native_state_diagnostics"] = deepcopy(native.get("metrics", {}))
    context = dict(contract=contract, scope=scope, provenance=provenance, auxiliary_metrics=aux)
    missing = _missing_state(logic, state, persona, scope)
    if missing:
        envelope = unevaluated_result("Missing state observations: " + ", ".join(missing), **context)
    elif scope == "runtime" and type(native.get("checks", {}).get("objects_stationary")) is not bool:
        envelope = unevaluated_result("Native runtime stationarity evidence unavailable", **context)
    elif scope == "runtime" and native.get("evaluation_scope") == "geometry_only":
        envelope = unevaluated_result("A geometry-only score cannot supply runtime contact evidence", **context)
    else:
        expected = _native_evaluate(logic, state, persona, scope)
        if expected.get("error") or expected.get("checks", {}).get("valid_state") is False:
            native.update(unevaluated_result("Invalid observation rejected by native state validator", **context))
            native["task_package"] = task_package
            native["persona"] = persona
            return native
        checks = native.get("checks", {})
        mismatch = any(name not in checks or type(checks[name]) is not bool or checks[name] != value
                       for name, value in expected["checks"].items())
        expected_success = expected["success"]
        if scope == "runtime":
            expected_success = expected_success and checks["objects_stationary"]
        if mismatch or type(native.get("success")) is not bool or native["success"] != expected_success:
            envelope = unevaluated_result("Native score is inconsistent with current predicates and observed state", **context)
        else:
            observed = {"native_checks": deepcopy(checks), "task_package": task_package,
                        "persona_id": persona,
                        "object_state_sha256": hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest(),
                        "contact_scope": "physical_hanger_contact" if task_package == "laundry_organization" and scope == "runtime" else "geometric_support",
                        "stationarity_scope": "measured_at_scoring_instant" if scope == "runtime" else "not_evaluated_in_geometry_fixture"}
            predicate = predicate_result(native["success"], verifier=contract["semantic_verifier"], observations=observed)
            envelope = evaluate_goal_state(semantic_end_state=predicate, **context)
    native.update(envelope)
    native["task_package"] = task_package
    native["persona"] = persona
    return native


def evaluate_synthetic_state(task_package, state, persona, *, root=None,
                             scope="geometry_only", provenance=None):
    """Evaluate a supplied state; runtime stationarity cannot be inferred here."""
    logic = load_task_logic(task_package, root)
    if persona not in logic.PERSONAS:
        raise ValueError("Unknown persona for original task")
    native = _native_evaluate(logic, state, persona, scope)
    native["final_object_state"] = deepcopy(state)
    return wrap_synthetic_score(task_package, native, persona=persona, root=root,
                                scope=scope, provenance=provenance or {"kind": "offline_state"})

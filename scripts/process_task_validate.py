"""Offline checks of the recorded-trajectory evaluation for tasks 88-92 (synthetic fixtures only).

Each user's fixture (``config/trajectory_fixtures.json``) must pass that user and fail every
other user; removing, truncating or tampering with the trajectory must fail. Fixtures are
kinematic paths, not robot demonstrations.
"""
import copy
import importlib.util
import json
from pathlib import Path


def _logic(root):
    spec = importlib.util.spec_from_file_location(f"_process_logic_{root.name}", root/"task_logic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_state(module, persona):
    fixture = module.reference_trajectory(persona)
    state = copy.deepcopy(module.reference_state(persona))
    for name, value in fixture["final_state"].items():
        state[name].update(value)
    state["_trajectory"] = fixture["trajectory"]
    state["_synthetic_fixture"] = True
    return state


def validate_process(root, report):
    root = Path(root)
    module = _logic(root)
    personas = sorted(module.PERSONAS)
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    states = {p: fixture_state(module, p) for p in personas}
    for p in personas:
        state = states[p]
        own = module.evaluate(state, p)
        check(f"process_{p}_fixture_passes", own["success"])
        check(f"process_{p}_fixture_is_synthetic", own["metrics"].get("evidence_kind") == "synthetic_fixture")
        for q in personas:
            if q != p:
                check(f"process_{p}_fixture_fails_{q}", not module.evaluate(state, q)["success"])
        missing = {k: v for k, v in state.items() if k != "_trajectory"}
        check(f"process_{p}_missing_trajectory_rejected", not module.evaluate(missing, p)["success"])
        short = {**state, "_trajectory": state["_trajectory"][:5]}
        check(f"process_{p}_short_trajectory_rejected", not module.evaluate(short, p)["success"])
        backwards = copy.deepcopy(state)
        backwards["_trajectory"][3]["time_s"] = backwards["_trajectory"][2]["time_s"]
        check(f"process_{p}_non_increasing_time_rejected", not module.evaluate(backwards, p)["success"])
        jump = copy.deepcopy(state)
        name = next(iter(module.CONFIG["objects"]))
        jump["_trajectory"][len(jump["_trajectory"])//2]["objects"][name]["position"][0] += 1.0
        check(f"process_{p}_teleport_rejected", not module.evaluate(jump, p)["success"])
        shifted = copy.deepcopy(state)
        shifted["_trajectory"][0]["objects"][name]["position"][1] += 0.05
        check(f"process_{p}_wrong_start_rejected", not module.evaluate(shifted, p)["success"])
        stale = copy.deepcopy(state)
        stale[name]["position"] = [v+0.05 for v in stale[name]["position"]]
        check(f"process_{p}_trajectory_must_match_final_state", not module.evaluate(stale, p)["success"])
    report["checks"].update(checks)
    report["passed"] = len(report["checks"])
    report["scope"] += (" Recorded-trajectory evaluation is checked on synthetic kinematic fixtures only "
                        "(each user's fixture passes only that user; missing, short or tampered trajectories fail).")
    (root/"validation_report.json").write_text(json.dumps(report, indent=2)+"\n")
    print("Passed", len(checks), "trajectory checks;", report["passed"], "in total")
    return report

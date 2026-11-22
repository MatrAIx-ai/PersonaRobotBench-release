"""Offline scene, persona and measured-state checks for expansion task packages."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_expansion_tasks import select_tasks
from scripts.expansion_task_logic import ExpansionTaskLogic
from scripts.setup_task_logic import state_from_stage
from scripts.validate_document_tasks import validate as validate_composition


def validate_package(root):
    from pxr import Usd, UsdGeom, UsdPhysics
    root = Path(root)
    logic = ExpansionTaskLogic(root)
    cfg = logic.config
    checks = {}

    def check(name, value):
        checks[name] = bool(value)

    for name, fixture in cfg["fixtures"].items():
        if fixture.get("parent_fixture"):
            parent = cfg["fixtures"][fixture["parent_fixture"]]
            check(name + "/connected_joints_share_articulation_root", fixture["prim_path"] == parent["prim_path"])

    for layout in ["initial", *logic.personas]:
        filename = cfg["scene_name"] + "_g1.usda" if layout == "initial" else f"goal_{layout}.usda"
        stage = Usd.Stage.Open(str(root / "scenes" / filename))
        check(layout + "/composition", stage and not stage.GetCompositionErrors())
        if not stage:
            continue
        state = state_from_stage(stage, cfg)
        cache = UsdGeom.BBoxCache(0, ["default", "render", "proxy"])
        environment = [(str(p.GetPath()), cache.ComputeWorldBound(p).ComputeAlignedRange())
                       for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
                       and str(p.GetPath()).startswith("/World/Furniture/")]
        overlaps = []
        moving_roots = [obj["prim_path"] for obj in cfg["objects"].values()]
        moving_roots += [fixture["link_path"] for fixture in cfg["fixtures"].values()]
        for path in moving_roots:
            for collider in Usd.PrimRange(stage.GetPrimAtPath(path)):
                if not collider.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                box = cache.ComputeWorldBound(collider).ComputeAlignedRange()
                for other_path, other in environment:
                    depth = min(min(box.GetMax()[i], other.GetMax()[i]) - max(box.GetMin()[i], other.GetMin()[i]) for i in range(3))
                    if depth > .004:
                        overlaps.append((str(collider.GetPath()), other_path))
        check(layout + "/objects_and_fixtures_clear_furniture", not overlaps)
        if overlaps:
            print(root.name, layout, "furniture overlap:", overlaps)
        # USD poses and metadata must agree with the evaluator, including float
        # quaternion precision and support heights of compound rigid objects.
        if layout == "initial":
            for persona in logic.personas:
                check(persona + "/initial_fails", not logic.evaluate(state, persona, False)["success"])
            continue
        result = logic.evaluate(state, layout, False)
        check(layout + "/authored_goal_succeeds", result["success"])
        check(layout + "/progress_complete", result["metrics"]["progress"] >= .999)
        check(layout + "/missing_runtime_measurements_rejected", not logic.evaluate(state, layout)["success"])
        for other in logic.personas:
            if other != layout:
                check(layout + "/rejects_persona_" + other, not logic.evaluate(state, other, False)["success"])
        observed = copy.deepcopy(state)
        for name in (*cfg["objects"], *cfg["fixtures"]):
            observed[name]["linear_velocity_m_s"] = [0., 0., 0.]
            observed[name]["angular_velocity_rad_s"] = [0., 0., 0.]
        check(layout + "/stationary_fixture_passes", logic.evaluate(observed, layout)["success"])
        for name in (*cfg["objects"], *cfg["fixtures"]):
            moving = copy.deepcopy(observed)
            moving[name]["linear_velocity_m_s"] = [.1, 0., 0.]
            check(layout + "/moving_" + name + "_fails", not logic.evaluate(moving, layout)["success"])
    failed = [name for name, passed in checks.items() if not passed]
    report = {"task_id": cfg["task_id"], "scope": "Offline authored USD and synthetic measured-state fixtures; no physics rollout",
              "passed": len(checks) - len(failed), "failed": failed, "checks": checks,
              "runtime_validation": "not_run"}
    (root / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{root.name}: {report['passed']} checks passed; {len(failed)} failed", flush=True)
    if failed:
        raise AssertionError(root.name + ": " + ", ".join(failed))
    return report


def validate(tasks=None, report_path=None):
    tasks = select_tasks() if tasks is None else tasks
    destination = Path(report_path) if report_path else ROOT / "validation/expansion_tasks_report.json"
    reports = {folder: validate_package(ROOT / "tasks" / folder) for _, _, folder in tasks}
    report = validate_composition(tasks, destination)
    report["scope"] = "Offline USD composition, physics metadata, authored goal/persona semantics and synthetic measured-state fixtures for expansion task packages. No robot execution."
    report["task_count"] = len(tasks)
    report["task_ids"] = [number for number, _, _ in tasks]
    report["package_checks"] = reports
    report["package_checks_passed"] = sum(item["passed"] for item in reports.values())
    destination.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+")
    parser.add_argument("--report")
    args = parser.parse_args()
    try:
        tasks = select_tasks(args.task)
    except ValueError as exc:
        parser.error(str(exc))
    validate(tasks, args.report)

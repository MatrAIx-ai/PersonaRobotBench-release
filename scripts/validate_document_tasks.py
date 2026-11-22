"""Offline validation of new document tasks; never claims simulator execution."""
import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.build_document_tasks import select_tasks
from scripts.task_registry import DOCUMENT_TASKS, ALL_TASKS, resolve_task


def load_logic(folder):
    name = "prb_document_" + folder
    spec = importlib.util.spec_from_file_location(name, ROOT / "tasks" / folder / "task_logic.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate(tasks=None, report_path=None):
    from pxr import Usd, UsdGeom, UsdPhysics

    tasks = DOCUMENT_TASKS if tasks is None else tasks
    checks, packages = {}, {}

    def check(name, condition):
        checks[name] = bool(condition)

    numbers = [number for number, _, _ in ALL_TASKS]
    check("unique_document_numbers", len(numbers) == len(set(numbers)))
    check("retained_document_rows_registered", set(DOCUMENT_TASKS).issubset(ALL_TASKS))
    for number, alias, folder in tasks:
        start = len(checks)
        root = ROOT / "tasks" / folder
        try:
            logic = load_logic(folder)
            config, personas = logic.CONFIG, logic.PERSONAS
            check(folder + "/document_number", config["task_id"] == number)
            check(folder + "/numeric_and_named_launch", resolve_task(number) == resolve_task(alias) == folder)
            check(folder + "/multiple_personas", len(personas) >= 2)
            initial = logic.initial_state()
            initial_copy = copy.deepcopy(initial)
            progress = []
            for persona in personas:
                obs = logic.make_observation(copy.deepcopy(initial), persona)
                check(folder + f"/{persona}/same_instruction", obs["instruction"] == config["instruction"])
                result = logic.evaluate(copy.deepcopy(initial), persona, require_contacts=False)
                check(folder + f"/{persona}/initial_not_success", not result["success"])
                p = result.get("metrics", {}).get("progress", -1)
                check(folder + f"/{persona}/finite_progress", math.isfinite(p) and 0 <= p <= 1)
                progress.append(p)
                missing = logic.evaluate({}, persona, require_contacts=False)
                check(folder + f"/{persona}/empty_state_rejected", not missing["success"])
                if config["objects"]:
                    bad = copy.deepcopy(initial)
                    name = next(iter(config["objects"]))
                    bad[name]["position"][0] = float("nan")
                    check(folder + f"/{persona}/nonfinite_state_rejected",
                          not logic.evaluate(bad, persona, require_contacts=False)["success"])
                reference = logic.reference_state(persona)
                reference_progress = [logic.evaluate(copy.deepcopy(reference), other, require_contacts=False)["metrics"]["progress"]
                                      for other in personas]
                check(folder + f"/{persona}/reference_progress_independent",
                      max(reference_progress) - min(reference_progress) < 1e-9)
            check(folder + "/initial_progress_independent", max(progress) - min(progress) < 1e-9)
            check(folder + "/evaluation_preserves_initial", initial == initial_copy == logic.initial_state())

            for filename in [config["scene_name"] + ".usda", config["scene_name"] + "_g1.usda",
                             *("goal_" + p + ".usda" for p in personas)]:
                path = root / "scenes" / filename
                prefix = folder + "/" + filename
                check(prefix + "/exists", path.is_file())
                if not path.is_file():
                    continue
                stage = Usd.Stage.Open(str(path))
                check(prefix + "/composition", stage is not None and not stage.GetCompositionErrors())
                if stage is None:
                    continue
                check(prefix + "/meters_z_up", UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z")
                check(prefix + "/one_physics_scene", sum(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()) == 1)
                check(prefix + "/overview_camera", stage.GetPrimAtPath("/World/Cameras/Overview").IsA(UsdGeom.Camera))
                check(prefix + "/local_dependencies", all(not layer.realPath or Path(layer.realPath).resolve().is_relative_to(ROOT)
                                                          for layer in stage.GetUsedLayers()))
                check(prefix + "/portable_references", all(not ref.startswith(("/", "http:", "https:", "omniverse:"))
                                                          and not re.match(r"^[A-Za-z]:", ref)
                                                          for ref in re.findall(r"@([^@]+)@", path.read_text())))
                if filename != config["scene_name"] + ".usda":
                    robot = stage.GetPrimAtPath("/World/Robot")
                    check(prefix + "/G1_43_joints", bool(robot) and sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot)) == 43)
                if filename == config["scene_name"] + "_g1.usda":
                    # Catch an inherited robot mount intersecting its worktable.
                    # This is an AABB clearance check, not full reachability proof.
                    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
                    pelvis = cache.ComputeWorldBound(stage.GetPrimAtPath("/World/Robot/pelvis")).ComputeAlignedRange()
                    overlaps = []
                    for prim in stage.Traverse():
                        if str(prim.GetPath()).startswith("/World/Robot") or not prim.HasAPI(UsdPhysics.CollisionAPI):
                            continue
                        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                        if box.IsEmpty():
                            continue
                        depth = min(min(box.GetMax()[i], pelvis.GetMax()[i]) - max(box.GetMin()[i], pelvis.GetMin()[i]) for i in range(3))
                        if depth > .006:
                            overlaps.append(str(prim.GetPath()))
                    check(prefix + "/pelvis_clear_of_environment", not overlaps)
                for name, obj in config["objects"].items():
                    prim = stage.GetPrimAtPath(obj["prim_path"])
                    check(prefix + f"/{name}/exists", bool(prim))
                    if not prim:
                        continue
                    check(prefix + f"/{name}/collision", any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim)))
                    if obj.get("movable", True):
                        check(prefix + f"/{name}/rigid_body", prim.HasAPI(UsdPhysics.RigidBodyAPI))
                        mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
                        check(prefix + f"/{name}/positive_mass", mass is not None and mass > 0)
                for name, fixture in config.get("fixtures", {}).items():
                    link = stage.GetPrimAtPath(fixture["link_path"])
                    joint = stage.GetPrimAtPath(fixture["joint_path"])
                    check(prefix + f"/{name}/fixture_link", bool(link) and link.HasAPI(UsdPhysics.RigidBodyAPI))
                    check(prefix + f"/{name}/fixture_joint", bool(joint) and joint.IsA(UsdPhysics.PrismaticJoint if fixture["type"] == "prismatic" else UsdPhysics.RevoluteJoint))
            packages[folder] = {"task_id": number, "checks": len(checks) - start, "personas": list(personas)}
        except Exception as exc:
            check(folder + "/completed_validation", False)
            packages[folder] = {"task_id": number, "error": f"{type(exc).__name__}: {exc}"}
    failed = [name for name, passed in checks.items() if not passed]
    report = {"scope": "Offline USD composition, physics metadata, task API and evaluation invariants; no physics stepping, policy completion or RTX rendering.",
              "passed": len(checks) - len(failed), "failed": failed, "checks": checks, "packages": packages,
              "runtime_validation": "not_run"}
    destination = Path(report_path) if report_path else ROOT / "validation/document_tasks_report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Document tasks: {report['passed']} checks passed; {len(failed)} failed. Report: {destination}")
    for name in failed:
        print("FAIL:", name)
    for folder, result in packages.items():
        if "error" in result:
            print(folder, result["error"])
    if failed:
        raise SystemExit(1)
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

"""Start a task's objects where physics leaves them.

Reads the Isaac rest probe (``scripts/isaac_rest_probe.py``) for a task and, for every object
that moved more than the limit with the robot idle, moves its authored start by the measured
displacement and takes the measured resting orientation - in ``config/task.json`` and in the
base scene alike, so the two keep agreeing. An object that starts in the air or leaning then
starts at rest. Run the probe again afterwards: it has to pass.

  /home/robot/.venvs/amazon-litellm/bin/python -m scripts.settle_initial_poses \\
      cleaning_supplies artifacts/audit/rest/cleaning.json
"""
import argparse
import json
from pathlib import Path

from pxr import Gf, Usd

ROOT = Path(__file__).resolve().parents[1]
LIMIT_M = 0.005


def settle(name, probe_path):
    probe = json.loads(Path(probe_path).read_text())
    if not probe.get("ok"):
        raise SystemExit(f"{probe_path}: the probe did not load the task")
    package = ROOT / "tasks" / name
    config_path = package / "config" / "task.json"
    config = json.loads(config_path.read_text())
    stage = Usd.Stage.Open(str(package / "scenes" / (name + ".usda")))
    changed = []
    for key, measured in probe["objects"].items():
        if measured["moved_m"] <= LIMIT_M or key not in config.get("objects", {}):
            continue
        item = config["objects"][key]
        delta, orientation = measured["delta_m"], measured["end_orientation_wxyz"]
        item["initial_position"] = [round(item["initial_position"][i] + delta[i], 4) for i in range(3)]
        prim = stage.GetPrimAtPath(item["prim_path"])
        translate = prim.GetAttribute("xformOp:translate")
        translate.Set(Gf.Vec3d(*[translate.Get()[i] + delta[i] for i in range(3)]))
        orient = prim.GetAttribute("xformOp:orient")
        if orientation and orient:
            orient.Set(type(orient.Get())(orientation[0], *orientation[1:]))
            if "initial_orientation_wxyz" in item:
                item["initial_orientation_wxyz"] = orientation
        changed.append((key, delta))
    if changed:
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
        stage.GetRootLayer().Save()
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task")
    parser.add_argument("probe")
    args = parser.parse_args()
    for key, delta in settle(args.task, args.probe):
        print(f"{args.task}: {key} start moved by {delta}")


if __name__ == "__main__":
    main()

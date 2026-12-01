"""Put a task's reference goals where physics leaves them.

Reads the Isaac goal probe (``scripts/isaac_rest_probe.py --goal``) for a task and, for every
object that settles between the two limits after being placed at a persona's reference goal,
moves that goal by the measured displacement and takes the measured resting orientation in
``config/reference_goals.json``. A larger move is a goal that is held or driven by design, or a
real defect: it is reported and left alone, as is a goal the probe did not start from (the probe
of another task, or one that was already applied). Run the goal probe again afterwards.

  /home/robot/.venvs/amazon-litellm/bin/python -m scripts.settle_goal_poses \\
      bedside_table artifacts/audit/rest/goal/bedside.json
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT_M = 0.005
MAX_M = 0.06
START_M = 0.003  # the probe reads the start one physics step after posing: a real goal sits within this of it


def settle(name, probe_path):
    probe = json.loads(Path(probe_path).read_text())
    if not probe.get("ok"):
        raise SystemExit(f"{probe_path}: the probe did not load the task")
    goals_path = ROOT / "tasks" / name / "config" / "reference_goals.json"
    goals = json.loads(goals_path.read_text())
    changed, skipped = [], []
    for persona, report in probe["personas"].items():
        for key, measured in report["objects"].items():
            goal = goals.get(persona, {}).get(key)
            if measured["moved_m"] <= LIMIT_M or not isinstance(goal, dict) or "position" not in goal:
                continue
            if max(abs(goal["position"][i] - measured["start"][i]) for i in range(3)) > START_M:
                # The probe did not start from this goal: another task's probe, or one already applied.
                skipped.append((persona, key, measured["moved_m"]))
                continue
            if measured["moved_m"] > MAX_M:
                skipped.append((persona, key, measured["moved_m"]))
                continue
            delta, orientation = measured["delta_m"], measured["end_orientation_wxyz"]
            goal["position"] = [round(goal["position"][i] + delta[i], 4) for i in range(3)]
            if orientation and "orientation_wxyz" in goal:
                goal["orientation_wxyz"] = [round(value, 5) for value in orientation]
            changed.append((persona, key, measured["moved_m"]))
    if changed:
        goals_path.write_text(json.dumps(goals, indent=2) + "\n")
    return changed, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", help="task package name, e.g. bedside_table")
    parser.add_argument("probe", help="goal probe json for that task")
    args = parser.parse_args()
    changed, skipped = settle(args.task, args.probe)
    for persona, key, moved in changed:
        print(f"{args.task} {persona}:{key} goal moved {moved * 1000:.1f} mm")
    for persona, key, moved in skipped:
        print(f"{args.task} {persona}:{key} left alone, moves {moved * 1000:.0f} mm")


if __name__ == "__main__":
    main()

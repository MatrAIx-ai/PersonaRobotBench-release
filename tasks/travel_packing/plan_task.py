"""Preference-conditioned oracle plan; robot grasping and motion control are not included."""
import argparse
import json
from task_logic import CONFIG, PERSONAS, read_config


def plan(persona):
    goals = read_config("reference_goals.json")[persona]
    actions = []
    for name, target in goals.items():
        action = "adjust_height" if CONFIG["task_type"] == "lift_table" else "pick_place_and_release"
        actions.append({
            "action": action,
            "object": name,
            "target_position_m": target["position"],
            "target_orientation_wxyz": target["orientation_wxyz"],
        })
    return {
        "instruction": CONFIG["instruction"],
        "preferences": PERSONAS[persona]["preferences"],
        "execution_status": "plan_only_requires_manipulation_controller",
        "actions": actions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona", choices=["A", "B"], default="A")
    print(json.dumps(plan(parser.parse_args().persona), indent=2))

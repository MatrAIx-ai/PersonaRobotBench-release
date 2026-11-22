import argparse
import json
from task_logic import CONFIG, PERSONAS, read_config


def plan(persona):
    return {
        "instruction": CONFIG["instruction"],
        "preferences": PERSONAS[persona]["preferences"],
        "execution_status": "plan_only_requires_grasp_and_motion_controller",
        "actions": [
            {
                "action": "pick_place_and_release",
                "object": name,
                "target_position_m": pose["position"],
                "target_orientation_wxyz": pose["orientation_wxyz"],
            }
            for name, pose in read_config("reference_goals.json")[persona].items()
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona", choices=["A", "B"], default="A")
    print(json.dumps(plan(parser.parse_args().persona), indent=2))

"""Preference-conditioned high-level plan; no low-level robot/grasp execution."""
import argparse
import json
from task_logic import CONFIG, PERSONAS

def plan(persona):
    preferences = PERSONAS[persona]["preferences"]
    # Deterministic rule baseline uses preferences rather than current_user identity.
    side_sign = {"left": -1, "right": 1}
    z = {name: cfg["initial_position"][2] for name,cfg in CONFIG["objects"].items()}
    coffee = [-0.50,0.26,z["mug"]] if preferences["mug_placement"]=="away_from_electronics" else [0.46,0.27,z["mug"]]
    targets = {"mug": coffee,
               "notebook": [side_sign[preferences["notebook_side"]]*.35,-.12,z["notebook"]],
               "mouse": [side_sign[preferences["mouse_side"]]*.32,-.12,z["mouse"]]}
    return {"instruction": CONFIG["instruction"], "preferences": preferences,
            "execution_status": "plan_only_requires_grasp_and_motion_controller",
            "actions": [{"action": "pick_place", "object": name,
                         "prim_path": CONFIG["objects"][name]["prim_path"],
                         "target_position_m": position,
                         "target_orientation_wxyz": [1,0,0,0], "suggested_lift_height_m": .18}
                        for name,position in targets.items()]}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona", choices=["A","B"], default="A")
    print(json.dumps(plan(parser.parse_args().persona),indent=2))

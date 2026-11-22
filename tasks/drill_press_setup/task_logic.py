"""Task definitions and geometry-only or measured-runtime scoring."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.setup_task_logic import plan as _plan
from scripts.expansion_task_logic import ExpansionTaskLogic
_logic = ExpansionTaskLogic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS, CRITERIA = _logic.root, _logic.config, _logic.personas, _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation
def plan(persona):
    return _plan(_logic, persona)


def expert_plan(persona):
    """Load below the stationary spindle, then raise only the flat-stock job."""
    goal = reference_state(persona)
    name = "flat_stock" if persona == "A" else "tall_stock"
    target = list(goal[name]["position"])
    # Flat stock can ride the table up after loading; tall stock needs the
    # table lowered first so its lateral insertion stays below the quill.
    if persona == "A":
        fixture = CONFIG["fixtures"]["table_height"]
        target[2] += fixture["initial"] - goal["table_height"]["joint_position"]
    # Leave clearance for the streamed IK's tracking error and gravity settling.
    target[2] += .015
    orientation = list(goal[name]["orientation_wxyz"])
    yaws = list(range(-180, 180, 15))
    operate = {"skill": "operate", "fixture": "table_height",
               "value": goal["table_height"]["joint_position"]}
    load = [
        {"skill": "pick", "object": name, "speed_mps": .16, "side": "right",
         "place_hint": {"position": target, "orientation_wxyz": orientation,
                        "yaw_free": True, "yaw_options_deg": yaws}},
        {"skill": "place", "object": name, "position": target,
         "orientation_wxyz": orientation, "speed_mps": .16,
         "approach": "from_robot", "keep_level": True,
         "yaw_options_deg": yaws, "ik_seed": "commanded"},
    ]
    if persona == "A":
        # A frontal grasp avoids rotating this wide stock across the arm's
        # wrist limit when a few millimetres of layout jitter favor a side stance.
        import math
        source = CONFIG["objects"][name]["initial_position"]
        approach = {"skill": "move_base", "x": source[0], "y": source[1] - .5,
                    "yaw": math.pi / 2, "pelvis_z": .79}
        load[0].update(fixed_base=True, grasp_kind="palm_down")
        return [approach] + load + [operate]
    return [operate] + load

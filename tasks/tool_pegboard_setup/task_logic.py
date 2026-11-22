from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.persona_task_logic import TaskLogic

_logic = TaskLogic(Path(__file__).resolve().parent)
ROOT = _logic.root
CONFIG = _logic.config
PERSONAS = _logic.personas
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation


def expert_plan(persona):
    """Install each matching hook before hanging its tool, left-to-right, fitting each stacked column from the top."""
    goals = read_config("reference_goals.json")[persona]
    actions = []
    tools = [n for n, cfg in CONFIG["objects"].items() if cfg["role"] == "tool"]
    tools.sort(key=lambda n: (round(goals[n]["position"][0], 2), -goals[n]["position"][2]))
    for tool in tools:
        for name in ("hook_" + tool, tool):
            pose = goals[name]
            pick = {
                "skill": "pick",
                "object": name,
                "side": "right",
                "speed_mps": 0.24,
                "place_hint": {**pose, "yaw_free": name != tool},
            }
            # Keep the wrist below high hooks and out of an upper tool's column.
            above = any(other != tool
                        and abs(goals[other]["position"][0] - pose["position"][0]) < 0.06
                        and goals[other]["position"][2] > pose["position"][2]
                        for other in tools)
            high_hook = name != tool and pose["position"][2] > 1.2
            if high_hook or (name != tool and above):
                pick["grasp_kind"] = "forward"
            if name == tool:
                pick["grasp_kind"] = "forward"
                pick["lift_m"] = 0.18
                if name == "tape_measure":
                    pick["carry_height_m"] = 1.08
            actions.append(pick)
            actions.append({
                "skill": "place",
                "object": name,
                **pose,
                "speed_mps": 0.24,
                "approach": "from_above" if high_hook else "from_robot",
                "keep_level": True,
                "careful_folds": True,
                "clears_objects": True,
                "ik_seed": "commanded",
                "yaw_options_deg": [180],
                "yaw_fallback_deg": [0],
            })
            if high_hook:
                actions[-1]["near_target"] = {"radius_m": 0.12, "max_speed_mps": 0.04}
    return actions

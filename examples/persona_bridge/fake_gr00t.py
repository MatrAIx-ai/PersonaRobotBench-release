"""CPU-only contract example; no pretrained weights and no task completion.

Run from the repository root:
    python -m examples.persona_bridge.fake_gr00t

The fake model copies measured joint angles as hold targets. Its input/output
keys are an example, NOT REAL_G1 or SONIC modality definitions.
"""
import json
import numpy as np

from persona_bridge import export_case, load_task, personalize_instruction
from persona_bridge.gr00t import Gr00tObservationAdapter, Gr00tPolicyAdapter
from persona_bridge.runtime import PublicPolicyContext


class FakeGr00t:
    def __init__(self):
        self.instructions_seen = []

    def get_modality_config(self):
        return {
            "video": {"modality_keys": ["ego_view"], "delta_indices": [0]},
            "state": {"modality_keys": ["joint_positions"], "delta_indices": [0]},
            "language": {"modality_keys": ["annotation.human.task_description"], "delta_indices": [0]},
            "action": {"modality_keys": ["joint_targets"], "delta_indices": [0, 1]},
        }

    def get_action(self, observation):
        self.instructions_seen.append(observation["language"]["annotation.human.task_description"][0][0])
        state = observation["state"]["joint_positions"][:, -1:, :]
        return {"joint_targets": np.repeat(state, 2, axis=1)}, {"fake_model": True}


def create_setup(context):
    names = list(context.joint_names)

    def decode(chunk, observation):
        return [dict(zip(names, map(float, row))) for row in chunk["joint_targets"][0]]

    return {
        "policy": FakeGr00t(), "camera_map": {"ego_view": "overview"},
        "state_map": {"joint_positions": names}, "state_dims": {"joint_positions": len(names)},
        "sample_dt_s": 4 * context.physics_dt, "control_dt_s": 4 * context.physics_dt,
        "action_decoder": decode, "execute_steps": 1,
    }


def demo():
    output = []
    for case in ("A", "B"):
        compiled = personalize_instruction(load_task(18).instruction, export_case(18, case), task=18)
        context = PublicPolicyContext(18, "beverage_selection", compiled["personalized_instruction"],
                                      ("left_shoulder_pitch_joint", "left_elbow_joint"), 1 / 120)
        setup = create_setup(context)
        obs_adapter = Gr00tObservationAdapter(setup["policy"], camera_map=setup["camera_map"],
                                              state_map=setup["state_map"], sample_dt_s=setup["sample_dt_s"],
                                              state_dims=setup["state_dims"])
        policy = Gr00tPolicyAdapter(setup["policy"], obs_adapter,
                                   action_decoder=setup["action_decoder"],
                                   control_dt_s=setup["control_dt_s"])
        policy.set_instruction(compiled)
        for tick in range(9):
            observation = {"instruction": context.instruction, "raw_instruction": compiled["raw_instruction"],
                           "time_s": tick * context.physics_dt,
                           "robot": {"joint_names": list(context.joint_names), "joint_positions_rad": [0.1, 0.2]},
                           "cameras": {"overview": np.zeros((32, 48, 3), dtype=np.uint8)}}
            action = policy.step(observation, context.physics_dt)
        output.append({"case": case, "instruction_received_by_policy": setup["policy"].instructions_seen[-1],
                       "last_hold_command": action, "model_calls": len(setup["policy"].instructions_seen)})
    return {"validation": "CPU interface only; synthetic images, fake model, no physical execution", "cases": output}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))

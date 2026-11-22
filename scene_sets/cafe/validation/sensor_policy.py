"""Public sensor-contract diagnostic, not an inference or task-solving policy.

Run from the repository root:
  bash run_scene_set.sh --headless --check-all --steps 12 \
    --policy scene_sets.cafe.validation.sensor_policy:create_policy \
    --report outputs/cafe_validation/policy_interface.json

The received RGB and whitelist metadata are retained for visual inspection.
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[3]


class SensorPolicy:
    def __init__(self, context):
        self.context = context

    def step(self, observation, dt):
        from PIL import Image
        import numpy as np
        if set(observation) != {"instruction", "raw_instruction", "robot", "cameras", "time_s", "camera_metadata"}:
            raise AssertionError("Policy observation does not match the public whitelist")
        if len(observation["robot"]["joint_names"]) != 43 or dt != self.context.physics_dt:
            raise AssertionError("Expected measured G1 joints and the physics timestep")
        output = ROOT / "outputs/cafe_validation/sensors"
        output.mkdir(parents=True, exist_ok=True)
        frames = observation["cameras"]
        for name, frame in frames.items():
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
                raise AssertionError("Expected real 640 x 480 RGB policy input")
            Image.fromarray(frame).save(output / f"task_{self.context.task_id}_{name}.jpg", quality=95)
        record = {"task_id": self.context.task_id, "fields": sorted(observation), "joint_count": 43,
                  "physics_dt": dt, "camera_metadata": observation["camera_metadata"],
                  "camera_shapes": {n: list(f.shape) for n, f in frames.items()},
                  "instruction": observation["instruction"], "robot_actions": "none"}
        (output / f"task_{self.context.task_id}.json").write_text(json.dumps(record, indent=2) + "\n")
        return {"joint_targets_rad": {}, "done": True}


def create_policy(context):
    return SensorPolicy(context)

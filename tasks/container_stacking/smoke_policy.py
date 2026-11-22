"""Small elbow motion for checking physical action execution; does not solve the task."""


class SmokePolicy:
    def __init__(self, task):
        observation = task.observations()
        self.joint = next(name for name in observation["robot"]["joint_names"] if name.startswith("left_") and "elbow" in name)
        index = observation["robot"]["joint_names"].index(self.joint)
        self.initial = observation["robot"]["joint_positions_rad"][index]
        self.target = self.initial + 0.10
        self.steps = 0

    def step(self, observation, dt):
        del observation, dt
        self.steps += 1
        return {
            "joint_targets_rad": {self.joint: self.initial + 0.10 * min(self.steps / 60, 1)},
            "done": self.steps >= 120,
        }


def create_policy(task):
    return SmokePolicy(task)

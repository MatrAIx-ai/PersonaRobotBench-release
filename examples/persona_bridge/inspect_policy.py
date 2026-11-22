"""Exercise the public policy interface without issuing robot motion.

This validates wiring only. It is not a task-completing controller.
"""


class InspectPolicy:
    def __init__(self, context):
        self.context = context
        self.logged = False

    def step(self, observation, dt):
        if not self.logged:
            print("Personalized robot instruction:", observation["instruction"], flush=True)
            print("Policy observation fields:", sorted(observation), flush=True)
            self.logged = True
        return {"joint_targets_rad": {}, "done": True}


def create_policy(context):
    return InspectPolicy(context)

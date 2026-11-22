"""Drive-only carry/slide controller starting from a collision-free raised-outside home posture."""
import numpy as np

UNFOLD_PHASES = ("unfold_outside", "swing_outside", "raise_outside")
SEAT_CLEARANCE_M = 0.002


class _SelectedTask:
    """Bind an explicit carry/slide strategy without consulting the evaluator's target persona."""

    def __init__(self, task, strategy):
        if strategy not in ("carry", "slide"):
            raise ValueError(f"Unsupported transfer strategy {strategy!r}; expected carry or slide")
        self._task = task
        self.persona = "A" if strategy == "carry" else "B"

    def __getattr__(self, name):
        return getattr(self._task, name)


def _policy_class():
    from scripts.transfer_control import TransferPolicy as BaseTransferPolicy

    class _LiftedTransferPolicy(BaseTransferPolicy):
        def __init__(self, task, *, strategy, control="baseline"):
            super().__init__(_SelectedTask(task, strategy), control=control, strategy=strategy, grasp_region="body")
            # Home posture already raises both arms clear of the worktable;
            # repeating the low unfold sequence would sweep through the tabletop.
            self.phases = [phase for phase in self.phases if phase[0] not in UNFOLD_PHASES]
            if not self.slide and control != "noop":
                release_idx = next(i for i, phase in enumerate(self.phases) if phase[0] == "release")
                thumb_open = {name: 0.0 for name in self.closed if "thumb" in name}
                self.phases.insert(release_idx, ("release_thumb", "fingers", thumb_open, 1.0))

        def _start(self, observation):
            name, kind, *args = self.phases[self.index]
            if name == "lower":
                hand = self.k.fk(self.q, self.link)
                point = (hand @ np.r_[self.tcp, 1.0])[:3]
                center_z = self.task.config["objects"]["container"]["target_position"][2]
                point[2] += center_z + SEAT_CLEARANCE_M - observation["objects"]["container"]["position"][2]
                self.rot = hand[:3, :3].copy()
                # Seat the container 2 mm above resting height before opening so release does not drag it.
                self.phases[self.index] = ("place_on_table", kind, point, args[1])
            super()._start(observation)

    return _LiftedTransferPolicy


def TransferPolicy(task, *, strategy, control="baseline"):
    return _policy_class()(task, strategy=strategy, control=control)


def create_policy(task):
    return TransferPolicy(task, strategy="carry" if task.persona == "A" else "slide")


def wrong_persona_policy(task):
    return TransferPolicy(task, strategy="slide" if task.persona == "A" else "carry")


def noop_policy(task):
    return TransferPolicy(task, strategy="carry", control="noop")

"""Native contact-preserving interface to infra_core for task 69 (cup_grasp)."""
import math
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from persona_robot_bench.native_action_schema import POSITIVE, action_schema, choice
from scripts.transfer_benchmark import exports

ROOT = Path(__file__).resolve().parent
globals().update(exports(ROOT))

external_action_schemas = [
    action_schema(
        "transfer_container",
        {"grasp_region": choice("handle", "body")},
        {"strategy": choice("carry"), "max_duration_s": POSITIVE},
    ),
]


class _SelectedTask:
    """Bind the model-selected grasp_region without consulting target persona."""

    def __init__(self, adapter, persona):
        self._adapter = adapter
        self.persona = persona

    def __getattr__(self, name):
        return getattr(self._adapter, name)


def transfer_container(env, strategy="carry", grasp_region=None, max_duration_s=150.0):
    from persona_robot_bench.control.skills import SkillFailed

    if not env.backend.physics:
        raise SkillFailed("Native transfer requires PhysX contact measurements; CPU IK cannot prove success")
    strategy = "carry" if strategy is None else strategy
    max_duration_s = 150.0 if max_duration_s is None else max_duration_s
    if strategy != "carry" or grasp_region not in ("handle", "body"):
        raise SkillFailed("transfer_container requires grasp_region in ('handle', 'body') and strategy='carry'")
    if isinstance(max_duration_s, bool) or not isinstance(max_duration_s, (int, float)) or not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 150:
        raise SkillFailed("max_duration_s must be in (0, 150]")

    from tasks.cup_grasp.native_policy import CupGraspPolicy

    selected = _SelectedTask(env.backend.adapter, "A" if grasp_region == "handle" else "B")
    try:
        policy = CupGraspPolicy(selected, strategy=strategy, grasp_region=grasp_region)
    except ValueError as exc:
        raise SkillFailed(str(exc)) from exc

    start = env.elapsed
    while env.elapsed - start < max_duration_s:
        if env.done:
            raise TimeoutError
        try:
            command = policy.step(env.backend.adapter.observations(), 1 / 30.0)
        except ValueError as exc:
            raise SkillFailed(str(exc)) from exc
        env._apply(joints=command["joint_targets_rad"])
        if command["done"]:
            env.recorder.event(
                env.elapsed,
                "native_transfer",
                strategy=strategy,
                grasp_region=grasp_region,
                ik_reports=policy.ik_reports,
                phases=policy.phase_history,
            )
            return
    raise SkillFailed("Native transfer exceeded its action time budget")


skill_handlers = {"transfer_container": transfer_container}

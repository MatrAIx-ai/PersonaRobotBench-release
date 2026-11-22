"""Native contact-preserving interface to infra_core."""
import math
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from persona_robot_bench.native_action_schema import POSITIVE, action_schema, choice
from scripts.transfer_benchmark import exports

_BASE = exports(Path(__file__).resolve().parent)
globals().update(_BASE)

NATIVE_SKILL = "transfer_container"
external_action_schemas = [
    action_schema(NATIVE_SKILL, {"strategy": choice("carry", "slide")}, {"max_duration_s": POSITIVE}),
]


def make_observation(state, persona):
    observation = _BASE["make_observation"](state, persona)
    observation["native_skill"] = NATIVE_SKILL
    return observation


def transfer_container(env, *, strategy, grasp_region="body", max_duration_s=150.0):
    from persona_robot_bench.control.skills import SkillFailed

    if strategy not in ("carry", "slide"):
        raise SkillFailed(f"Unsupported transfer strategy {strategy!r}; expected carry or slide")
    if grasp_region != "body":
        raise SkillFailed("Lifted transfer requires the body grasp")
    if max_duration_s is None:
        max_duration_s = 150.0
    if (isinstance(max_duration_s, bool) or not isinstance(max_duration_s, (int, float))
            or not math.isfinite(max_duration_s) or not 0.0 < max_duration_s <= 150.0):
        raise SkillFailed("max_duration_s must be in (0, 150]")
    if not env.backend.physics:
        raise SkillFailed("Native transfer requires PhysX contact measurements; CPU IK cannot prove success")

    from tasks.lifted_transfer.native_policy import TransferPolicy

    policy = TransferPolicy(env.backend.adapter, strategy=strategy)
    start = env.elapsed
    while env.elapsed - start < max_duration_s:
        if env.done:
            raise TimeoutError
        try:
            command = policy.step(env.backend.adapter.observations(), 1.0 / 30.0)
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


skill_handlers = {NATIVE_SKILL: transfer_container}

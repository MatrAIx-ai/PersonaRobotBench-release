"""Task-native contact skills that command robot drives through the shared recorder."""
import importlib
import math


def press_button(env, button, max_duration_s=20.0):
    """Physically press a model-selected speaker cap, then retract.

    The primitive only commands robot joints. The native contact ledger and cap
    displacement sensors are sampled by IsaacBackend at every physics step.
    """
    from .skills import SkillFailed
    if env.task.key != "painter_speaker_volume":
        raise SkillFailed("press_button is only supported for painter_speaker_volume")
    if not env.backend.physics:
        raise SkillFailed("native button contacts require the Isaac physics backend")
    if button not in ("volume_down", "volume_up"):
        raise SkillFailed("unknown speaker button")
    if not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 60:
        raise SkillFailed("max_duration_s must be in (0, 60]")
    from painter_speaker_volume.controller import SpeakerPolicy
    policy = SpeakerPolicy(env.backend.adapter, button=button)
    start = env.elapsed
    while not policy.done and env.elapsed - start < max_duration_s:
        if env.done:
            raise TimeoutError
        command = policy.step(env.backend.adapter.observations(), 1.0 / 30)
        env._apply(joints=command["joint_targets_rad"])
    env.recorder.event(env.elapsed, "native_button_motion", button=button,
                       selection=policy.selection, ik_reports=policy.ik_reports,
                       phases=policy.phase_history)
    if not policy.done:
        raise SkillFailed("button motion exceeded its action time budget")


def _push(env, task, calibration, controls, max_duration_s, **record):
    """Run a contributed package's own push controller (Tasks 109-111) until it completes.

    It returns joint targets only; the caps move by native contact, and the package
    adapter samples cap travel and PhysX contacts at every physics step. The controller
    names its calibrated stroke profiles by user; `calibration` selects one.
    """
    from .skills import SkillFailed
    if env.task.config.get("scene_name") != task:
        raise SkillFailed(f"this push skill is only supported for {task}")
    if not env.backend.physics:
        raise SkillFailed("native push contacts require the Isaac physics backend")
    if not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 60:
        raise SkillFailed("max_duration_s must be in (0, 60]")
    adapter = env.backend.adapter
    package = env.task.entry.folder
    kinematics = importlib.import_module(f"tasks.{package}._support.kinematics").USDJointKinematics(adapter.stage)
    controller_class = importlib.import_module(f"tasks.{package}._support.push_controller").PushController
    config = dict(env.task.config, controls=[c for c in env.task.config["controls"] if c["name"] in controls])
    controller = controller_class(adapter.robot, kinematics, config, calibration)
    start, failure = env.elapsed, None
    while not controller.done and env.elapsed - start < max_duration_s:
        if env.done:
            raise TimeoutError
        try:
            command = controller.step(adapter.observations(), 1.0 / 30)
        except RuntimeError as exc:  # the controller's own checks on the observed travel
            failure = str(exc)
            break
        env._apply(joints=command["joint_targets_rad"])
    env.recorder.event(env.elapsed, "native_push_motion", controls=list(controls), **record,
                       ik_reports=controller.ik_reports, phases=controller.phase_history)
    if failure:
        raise SkillFailed(failure)
    if not controller.done:
        raise SkillFailed("push motion exceeded its action time budget")


def push_tiles(env, tiles, max_duration_s=30.0):
    """Slide the named tiles, in board order, to the end of their guides (Task 109)."""
    from .skills import SkillFailed
    names = [c["name"] for c in env.task.config.get("controls", [])]
    if not tiles or len(set(tiles)) != len(tiles) or not set(tiles) <= set(names):
        raise SkillFailed(f"tiles must be distinct names from {names}")
    _push(env, "guided_tile_assistance", "B", tiles, max_duration_s)


def press_stamp(env, style, max_duration_s=20.0):
    """One press-hold-release cycle of the stamp platen: light_brief or firm_sustained (Task 110)."""
    from .skills import SkillFailed
    from ..native_push import STAMP_STYLES
    if style not in STAMP_STYLES:
        raise SkillFailed(f"style must be one of {sorted(STAMP_STYLES)}")
    _push(env, "stamp_press_operation", STAMP_STYLES[style], ["press"], max_duration_s, style=style)


def press_shutter(env, wait_for_readiness=False, max_duration_s=30.0):
    """Press and release the shutter once: now, or once the subject's readiness lamp is on (Task 111).
    Waiting withdraws without a press if no signal comes before the episode's last second."""
    _push(env, "portrait_shutter_timing", "B" if wait_for_readiness else "A", ["shutter"], max_duration_s,
          wait_for_readiness=bool(wait_for_readiness))


def greet(env, style, hold_s=0.6, max_duration_s=40.0):
    """Perform the greeting task's gesture: the right arm moves through the package's joint-space
    phases for `style` (wave, salute or heart) and holds each, then returns to neutral (Task 32).

    The primitive only commands robot joints at the control rate; the package adapter samples the
    measured joint positions at every physics step, and its evaluator scores that history.
    """
    from .skills import SkillFailed
    if env.task.config.get("task_type") != "greeting":
        raise SkillFailed("greet is only supported for the greeting task")
    if not env.backend.physics:
        raise SkillFailed("measured joint motion requires the Isaac physics backend")
    behavior = env.task.config["behavior"]
    styles = {cfg["preferences"]["style"]: p for p, cfg in env.task.personas.items() if "style" in cfg["preferences"]}
    if style not in styles:
        raise SkillFailed(f"style must be one of {sorted(styles)}")
    if not math.isfinite(hold_s) or not behavior["minimum_hold_s"] < hold_s <= 5.0:
        raise SkillFailed(f"hold_s must be in ({behavior['minimum_hold_s']}, 5]")
    if not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 60:
        raise SkillFailed("max_duration_s must be in (0, 60]")
    phases = behavior["gesture_phases"][styles[style]]
    rate, move_s = 30.0, 1.0
    start = env.elapsed
    measured = dict(env.backend.joint_positions())

    def tick(targets):
        if env.done or env.elapsed - start > max_duration_s:
            raise SkillFailed("gesture exceeded its action time budget")
        env._apply(joints=targets)

    for target in phases:
        begin = {j: float(measured.get(j, 0.0)) for j in target}
        steps = max(1, int(round(move_s * rate)))
        for k in range(1, steps + 1):
            s = k / steps
            s = s * s * (3 - 2 * s)  # smoothstep: the drives track without overshoot
            tick({j: begin[j] + (float(target[j]) - begin[j]) * s for j in target})
        for _ in range(int(math.ceil(hold_s * rate))):
            tick({j: float(v) for j, v in target.items()})
        measured.update(env.backend.joint_positions())
    env.recorder.event(env.elapsed, "native_gesture", style=style, phases=len(phases), hold_s=hold_s)

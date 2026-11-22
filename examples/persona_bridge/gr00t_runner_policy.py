"""Policy-runner entry point for an explicitly configured GR00T checkpoint.

Set PERSONA_BRIDGE_GR00T_SETUP=your_g1_adapter:create_setup. The setup function
receives PublicPolicyContext and returns the settings below. It owns loading a
local/remote policy and the embodiment's sensor/action conversion, without
receiving simulator objects, hidden personas, or goal poses from the runner.
"""
import importlib
import os

from persona_bridge.gr00t import Gr00tObservationAdapter, Gr00tPolicyAdapter


class _RunnerPolicy:
    def __init__(self, executor):
        self.executor = executor
        self._instruction = None

    def step(self, observation, dt):
        # The public factory context deliberately contains no profile envelope.
        # Obtain the actual raw instruction from the first whitelisted frame.
        identity = (observation.get("raw_instruction"), observation.get("instruction"))
        if identity != self._instruction:
            self.executor.set_instruction({"schema_version": "1.0", "status": "ready",
                                            "raw_instruction": identity[0],
                                            "personalized_instruction": identity[1]})
            self._instruction = identity
        return self.executor.step(observation, dt)

    def reset(self):
        self.executor.reset()
        self._instruction = None


def create_policy(context):
    setup_path = os.environ.get("PERSONA_BRIDGE_GR00T_SETUP", "")
    module, separator, name = setup_path.partition(":")
    if not separator or not module or not name:
        raise ValueError("Set PERSONA_BRIDGE_GR00T_SETUP=your_g1_adapter:create_setup; a matching checkpoint and explicit G1 action decoder are required")
    settings = getattr(importlib.import_module(module), name)(context)
    if not isinstance(settings, dict):
        raise ValueError("GR00T setup must return a settings dictionary")
    required = {"policy", "camera_map", "state_map", "sample_dt_s", "control_dt_s", "action_decoder"}
    missing = required - settings.keys()
    extra = settings.keys() - required - {"state_dims", "execute_steps", "timestamp_tolerance_s"}
    if missing or extra:
        raise ValueError(f"GR00T setup fields: missing={sorted(missing)}, unknown={sorted(extra)}")
    observations = Gr00tObservationAdapter(
        settings["policy"], camera_map=settings["camera_map"], state_map=settings["state_map"],
        sample_dt_s=settings["sample_dt_s"], state_dims=settings.get("state_dims"),
        timestamp_tolerance_s=settings.get("timestamp_tolerance_s", 1e-6),
    )
    adapter = Gr00tPolicyAdapter(settings["policy"], observations,
                                action_decoder=settings["action_decoder"],
                                control_dt_s=settings["control_dt_s"],
                                execute_steps=settings.get("execute_steps", 1))
    return _RunnerPolicy(adapter)

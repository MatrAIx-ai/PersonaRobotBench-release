"""Benchmark interface for task 21, imported from RoboBench as Morning Medication Preparation.

The package keeps its source numbering (`task_id` 14) and its `task_logic.py` imports the shared
logic from a `robobench_support` folder next to the package, which is inside it here. This adapter
loads that logic from the package and reports the benchmark number. The native evaluator, its
regions and tolerances are unchanged.
"""
import copy
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NUMBER = 21

_spec = importlib.util.spec_from_file_location("_prb_medication_prep_support",
                                               ROOT / "robobench_support" / "persona_task_logic.py")
_support = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_support)
_logic = _support.TaskLogic(ROOT)

CONFIG = {**copy.deepcopy(_logic.config), "task_id": NUMBER}
PERSONAS = _logic.personas
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation


def isaac_adapter(persona="A"):
    """Load the unchanged folder runtime against this exact native configuration."""
    import sys
    previous = sys.modules.get("task_logic")
    sys.modules["task_logic"] = sys.modules[__name__] if __name__ in sys.modules else _support
    # The runtime only imports these public native symbols from task_logic.
    import types
    logic = types.ModuleType("task_logic")
    for key in ("CONFIG", "PERSONAS", "read_config", "initial_state", "make_observation", "evaluate", "rotation"):
        setattr(logic, key, globals()[key])
    sys.modules["task_logic"] = logic
    sys.path.insert(0, str(ROOT))
    try:
        spec = importlib.util.spec_from_file_location("_prb_medication_isaac", ROOT / "isaac_task.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.PersonalizedTask(persona)
    finally:
        sys.path.remove(str(ROOT))
        if previous is None:
            sys.modules.pop("task_logic", None)
        else:
            sys.modules["task_logic"] = previous

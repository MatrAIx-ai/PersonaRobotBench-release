"""Write new task packages without regenerating historical document tasks."""
import json
from pathlib import Path

from scripts.setup_task_generate import Spec, PACKAGES, TASK_LOGIC, BUILD, ISAAC, STATE

ROOT = Path(__file__).resolve().parents[1]

# Source design numbers remain stable when a package receives a public slot.
SOURCE_TASK_NUMBERS = {
    "document_camera_setup": 102,
    "presentation_kit_preparation": 103,
    "drill_press_setup": 105,
    "inspection_turntable_setup": 106,
    "socket_set_preparation": 107,
}


class ExpansionSpec(Spec):
    def __init__(self, number, folder, title, instruction, preferences):
        super().__init__(number, folder, title, instruction, preferences)
        PACKAGES.remove(self)
        self.cfg["source"] = {"kind": "benchmark_extension", "task_number": SOURCE_TASK_NUMBERS.get(folder, number),
                              "design_date": "2026-10-04",
                              "description": "New task design extending the supplied 1–94 catalog."}
        self.cfg["implementation_status"] = "scene_and_evaluator; physical_task_execution_unvalidated"


def write_specs(specs):
    from scripts.task_preview_docs import with_task_previews
    from scripts.task_registry import ALL_TASKS
    public = {folder for _, _, folder in ALL_TASKS}
    robot = json.loads((ROOT / "tasks/wine_bottle/config/robot.json").read_text())
    for spec in specs:
        if spec.folder not in public:
            continue
        root = ROOT / "tasks" / spec.folder
        (root / "config").mkdir(parents=True, exist_ok=True)
        (root / "scenes").mkdir(exist_ok=True)
        for name, value in (("task", spec.cfg), ("personas", spec.personas),
                            ("success_criteria", spec.criteria), ("reference_goals", spec.goals),
                            ("robot", robot)):
            (root / "config" / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        logic = TASK_LOGIC.replace("from scripts.setup_task_logic import SetupTaskLogic, plan as _plan",
                                  "from scripts.setup_task_logic import plan as _plan\nfrom scripts.expansion_task_logic import ExpansionTaskLogic")
        logic = logic.replace("_logic = SetupTaskLogic(", "_logic = ExpansionTaskLogic(")
        build = BUILD.replace("scripts.setup_task_scene import SetupBuilder", "scripts.expansion_task_scene import ExpansionBuilder").replace("builder = SetupBuilder(", "builder = ExpansionBuilder(")
        isaac = ISAAC.replace("from task_logic import ROOT", "from task_logic import ROOT\nfrom scripts.expansion_task_logic import ExpansionTaskLogic")
        isaac += "        self.logic = ExpansionTaskLogic(ROOT)\n        self.config = self.logic.config\n"
        for name, text in (("task_logic.py", logic), ("build_scene.py", build),
                           ("isaac_task.py", isaac), ("scene_state.py", STATE)):
            (root / name).write_text(text)
        (root / "run_task.py").write_text('from pathlib import Path\nimport sys\nsys.path.insert(0, str(Path(__file__).resolve().parents[2]))\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\nfrom scripts.persona_task_runner import main\nif __name__ == "__main__":\n    main()\n')
        (root / "plan_task.py").write_text('import argparse\nimport json\nfrom task_logic import PERSONAS, plan\np = argparse.ArgumentParser()\np.add_argument("--persona", choices=tuple(PERSONAS), default="A")\nif __name__ == "__main__":\n    print(json.dumps(plan(p.parse_args().persona), indent=2))\n')
        (root / "validate.py").write_text('from pathlib import Path\nimport sys\nsys.path.insert(0, str(Path(__file__).resolve().parents[2]))\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\nfrom scripts.validate_expansion_tasks import validate_package\nif __name__ == "__main__":\n    validate_package(Path(__file__).resolve().parent)\n')
        personas = "\n".join(f'- **{p}:** {v["preference_text"]}' for p, v in spec.personas.items())
        readme = f'''# Task {spec.cfg["task_id"]}: {spec.cfg["title"]}

Shared instruction: **“{spec.cfg["instruction"]}”** The initial scene and instruction are identical for every persona.

{personas}

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/{spec.folder}/build_scene.py
bash scripts/usd_python.sh tasks/{spec.folder}/validate.py
bash open_task.sh --task {spec.cfg["task_id"]}
bash open_task.sh --task {spec.cfg["task_id"]} --scene B
bash run_task.sh --task {spec.cfg["task_id"]} --persona A --mode simulate --headless --steps 240
```

The shared initial stage is `scenes/{spec.folder}_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored example outcomes. These reference layouts are not executed robot demonstrations. Keep the repository together so the existing licensed G1 asset and shared helpers resolve locally.

## Evaluation and assumptions

{chr(10).join(spec.notes)}

Success requires all of the selected persona's placement, orientation and fixture criteria. Runtime scoring additionally requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. This is a single final stationarity sample; support is geometric, and contact forces and a stability duration are not measured. Offline scoring uses `evaluate(state, persona, require_contacts=False)` and cannot establish physical execution.

Progress is independent of the selected persona. For each persona's complete layout, it computes the fraction of object and fixture work units completed, excluding units already satisfied initially for that layout; the reported score is the largest of these fractions. A mixed layout can have partial progress while failing every persona. The same state always receives the same progress for all users. Complete layouts must fail the other persona's success check.

Metres and Z-up are used throughout. The user faces +Y: left is -X, right is +X, front is -Y. Dimensions, tolerances and these persona profiles are explicit new benchmark design choices; this task is not attributed to the supplied PDF. Object semantics and scene state are available as simulator ground truth. A robot policy supplies joint targets through the existing runner's `--policy module:factory` interface.

See [package validation](validation_report.json) for offline scene and scoring checks, and [the full task catalog](../../docs/task_catalog.md) for task-specific execution evidence and its limits. Authored reference layouts and offline scoring cannot establish physical completion.
'''
        (root / "README.md").write_text(with_task_previews(readme, root))
    print(f"Generated {len(specs)} expansion task packages")

# Evaluating a robot policy

This page is for a policy that consumes observations and returns named joint
targets. It covers the released single-task Isaac integration path, the report
it produces, and the boundary between that path and the multi-seed benchmark
backend.

## What this release supports

| Path | Policy interface | Seeds | Output |
|---|---|---|---|
| `run_task.sh` with `--policy module:factory` | Your Python policy; returns `joint_targets_rad` | Authored layout (seed 0) | One `--report` JSON per episode |
| `python -m persona_robot_bench rollout` | Built-in skill policies only: `expert`, `blind_expert`, `noop` | `--seeds` and protocol splits | Per-episode results plus `python -m persona_robot_bench report` |
| `scripts/model_rollouts.py` | Privileged assisted skill planning by an API model | Planned cohorts | Model-comparison reports |

The middle row is **not** a `module:factory` interface. Passing
`--policy my_policy:create_policy` to `python -m persona_robot_bench rollout`
raises `Unknown policy`; the accepted names are defined in
[`experts.py`](../persona_robot_bench/experts.py). The joint-target interface is
exposed by `run_task.sh`.

The paper's seed cohorts use the benchmark backend, not `run_task.sh`. The
Isaac task runner evaluates the authored initial layout and has no `--seed`
option. A single-layout episode is an integration result, not a multi-seed
benchmark score.

## 1. Install and preflight

```bash
python3 -m pip install -r requirements-benchmark.txt
bash install_isaacsim.sh

mkdir -p outputs
python3 -B scripts/validate_task_layout.py
python3 -m persona_bridge validate-catalog > outputs/persona_bridge_catalog.json
```

`validate-catalog` compiles and binds every authored case on CPU. It does not
run physics. `install_isaacsim.sh` creates `.venv-isaacsim`; `run_task.sh`
requires that environment, an active NVIDIA driver, and Isaac Sim 6.0.

## 2. Select a task and an authored case

```bash
python3 -m persona_robot_bench tasks
python3 -m persona_bridge catalog
mkdir -p outputs/persona_bridge
```

Case labels are local to each task. To use the released preference rather than
hand-authoring one, export the case and compile it:

```bash
python3 -m persona_bridge export-case --task 18 --case A \
  --output outputs/persona_bridge/task18_A_profile.json
python3 -m persona_bridge compile --task 18 \
  --profile outputs/persona_bridge/task18_A_profile.json \
  --output outputs/persona_bridge/task18_A.json
```

`compile` writes a `ready` envelope and exits 0 when the case is bound;
`needs_clarification` exits 2. See the
[interface guide](persona_policy_interface.md#profile-and-evidence-formats) for
the profile formats and the `evaluation_binding` field.

## 3. Write the policy

Place `my_policy.py` at the repository root or in an importable package inside
the repository. The Isaac launcher runs

```bash
unset PYTHONPATH PYTHONHOME
```

so a module that is importable only through `PYTHONPATH`, or that lives outside
the checkout, will not be found.

### Legacy task interface

Without `--instruction-file`, the factory receives the native task object:

```python
class MyPolicy:
    def __init__(self, task):
        self.task = task

    def step(self, observation, dt):
        # observation is task.observations(): task-specific measured state
        return {"joint_targets_rad": {}, "done": False}


def create_policy(task):
    return MyPolicy(task)
```

This interface is useful for integration and debugging. It exposes explicit
preferences and measured object/fixture state, so it is not the sensor-only
public API.

### Public instruction interface

With `--instruction-file`, the factory receives a frozen `PublicPolicyContext`:

```python
class MyPolicy:
    def __init__(self, context):
        self.context = context

    def step(self, observation, dt):
        # observation keys: instruction, raw_instruction, robot, cameras,
        # time_s, camera_metadata
        return {"joint_targets_rad": {}, "done": False}


def create_policy(context):
    return MyPolicy(context)
```

The public observation contains the compiled instruction, measured robot
joints, requested RGB frames, and timing metadata. It excludes hidden profiles,
object-pose dictionaries, reference goals, and scorer outputs. The exact
contract is in
[Run through the public policy interface](persona_policy_interface.md#run-through-the-public-policy-interface).
The installed example
[`inspect_policy.py`](../examples/persona_bridge/inspect_policy.py) prints the
fields without issuing motion.

Both interfaces return named absolute joint targets:

```python
{"joint_targets_rad": {"joint_name": target_radians}, "done": False}
```

`done=True` stops policy calls while the remaining physics steps continue.
Task success always comes from the task's scorer, not from `done`.

## 4. Run one episode

Legacy interface:

```bash
bash run_task.sh --task 18 --persona A --mode simulate \
  --policy my_policy:create_policy \
  --headless --steps 2400 \
  --report outputs/policy/task-18_A.json
```

Public interface:

```bash
bash run_task.sh --task 18 --persona A --mode simulate \
  --instruction-file outputs/persona_bridge/task18_A.json \
  --policy my_policy:create_policy \
  --cameras /World/Cameras/Overview \
  --headless --steps 2400 \
  --report outputs/policy/task-18_A_public.json
```

`--headless` requires a finite `--steps` budget. Camera paths are USD prim
paths; the public observation key is the lowercase final component
(`/World/Cameras/Overview` becomes `overview`).

Some older task packages use their own runner. Check
`bash run_task.sh --task <id> --help` before assuming that `--policy` or
`--report` is available for that package.

Before simulator startup, the public bootstrap checks that the compiled task
and case match `--task` and `--persona`. A mismatched file is rejected rather
than silently rescored.

## 5. Read the report

The `--report` JSON is the task's native score plus run metadata. The fields
that matter for a policy result are:

| Field | Meaning |
|---|---|
| `success` | Native evaluator success for the selected persona (Rule A) |
| `wrong_persona_success` | The same trace scored under the evaluator's alternate persona (A/B diagnostic) |
| `checks` | Named Boolean checks used by the native evaluator |
| `metrics.progress` | Task progress diagnostic; not personalized success |
| `persona`, `policy`, `mode`, `physics_steps` | Run identity and budget |

Rule B is a reporting convention that additionally rejects an explicit
violation of the task's process preferences. The single-task report does not
emit a separate Rule B field; apply the process rules in
`tasks/<folder>/config/benchmark.json` and report which rule you used. A
reference goal image or a passing geometry check alone is not evidence of robot
execution.

## 6. Batch over tasks and cases

`run_task.sh` has no seed argument. The following sweep uses the authored
initial layout (seed 0) and is therefore a **single-layout** evaluation:

```python
import json
import pathlib
import subprocess

catalog = json.loads(subprocess.check_output(
    ["python3", "-m", "persona_bridge", "catalog"], text=True))
out = pathlib.Path("outputs/policy")
out.mkdir(parents=True, exist_ok=True)

for entry in catalog:
    for case in entry["cases"]:
        report = out / f"task-{entry['id']}_{case}.json"
        if report.exists():
            continue
        subprocess.run([
            "bash", "run_task.sh",
            "--task", str(entry["id"]), "--persona", case,
            "--mode", "simulate", "--policy", "my_policy:create_policy",
            "--headless", "--steps", "2400", "--report", str(report),
        ], check=True)
```

For the public interface, add `export-case` and `compile` inside the loop and
pass `--instruction-file` plus `--cameras`. Keep the compiled task/case pair
with the report; changing only a file's case label does not establish a match.

A minimal collector for the legacy reports:

```python
import json
import pathlib
import re

rows = []
for path in pathlib.Path("outputs/policy").glob("task-*_*.json"):
    match = re.fullmatch(r"task-(\d+)_([A-Z])(?:_public)?\.json", path.name)
    if not match:
        continue
    result = json.loads(path.read_text())
    rows.append({
        "task": int(match.group(1)),
        "persona": match.group(2),
        "success": bool(result["success"]),
        "wrong_persona_success": bool(result.get("wrong_persona_success", False)),
    })

def rate(items):
    return sum(item["success"] for item in items) / len(items) if items else None

tasks = sorted({row["task"] for row in rows})
personas = sorted({row["persona"] for row in rows})
for task in tasks:
    print("task", task, rate([row for row in rows if row["task"] == task]))
for persona in personas:
    print("persona", persona, rate([row for row in rows if row["persona"] == persona]))
print("overall", rate(rows))
print("task macro", sum(rate([row for row in rows if row["task"] == task]) for task in tasks) / len(tasks))
```

Report the number of episodes, the tasks and cases covered, and the layout. Do
not describe a partial sweep as a full benchmark score.

## 7. Multi-seed benchmark evaluation

The benchmark backend supports seeds, personas, and report aggregation:

```bash
python3 -m persona_robot_bench rollout \
  --task 18 --personas A B --seeds 0-9 \
  --policy expert --out outputs/kinematic
python3 -m persona_robot_bench report outputs/kinematic
```

But `--policy` accepts only the built-in skill policies. A joint-target robot
policy needs an adapter from its observation/action contract to the benchmark's
skill track; this release does not include that adapter. Do not present
single-layout `run_task.sh` results as multi-seed Task SR or True-User Persona
SR.

For the privileged assisted skill-planning comparison used by the paper's
model cohorts, see [Model rollouts](model_rollouts.md). That interface receives
structured simulator state and explicit reference goals; it is not an RGB-only
robot-policy score.

## Checklist

- [ ] Environment installed and `validate_task_layout.py` passes.
- [ ] Authored case exported and compiled (`ready`, bound to the task).
- [ ] Policy module is inside the repository and importable after `PYTHONPATH` is cleared.
- [ ] Policy returns finite named joint targets; `done` is not treated as success.
- [ ] Report is retained with task, persona, layout, policy, and source revision.
- [ ] Rule A/Rule B scope and episode count are stated.
- [ ] Single-layout results are not reported as multi-seed benchmark scores.

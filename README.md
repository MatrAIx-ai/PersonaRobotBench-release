<div align="center">

# PersonaRobotBench

**100 tasks · 217 task-local persona cases · NVIDIA Isaac Sim 6 · Unitree G1**

Same initial scene. Same request. Different user preferences. Different correct behavior.

[Project website](https://matraix-ai.github.io/PersonaRobotBench-website/) · [arXiv paper](https://arxiv.org/abs/2612.01475)

</div>

PersonaRobotBench evaluates whether a robot completes a task **according to the current user's preferences**. A shared request such as *“Get me something to drink”* leaves choices unresolved: the right object, placement, setting, or manner of execution depends on the user. Each task fixes the initial scene and the request, varies the user's persona, and scores both the outcome and the execution process with a task-specific evaluator.

This repository contains the **Task100 v2 release** of the benchmark. It contains the 100 task packages, shared scene assets, the core evaluation code, and the public policy interface. It includes selected [evaluation summaries](results/README.md) and [scene and execution evidence](docs/release_validation.md). The 100 registered tasks and 217 persona cases are listed in [the task index](docs/tasks.md). v2 restores four source textures and aligns the [task previews](previews/task_overview_100/README.md) with the public website. The simulation and scoring protocol comes from the v1 task package.

## Requirements

- Linux x86_64 with a compatible NVIDIA RTX GPU and driver
- Python 3.10+ for the CPU interfaces
- NVIDIA Isaac Sim 6.0 for physical rollouts
- Several GB for the checkout, plus additional space for Isaac Sim and its cache

## Install

```bash
git clone https://github.com/MatrAIx-ai/PersonaRobotBench-release.git PersonaRobotBench
cd PersonaRobotBench

# CPU interfaces
python3 -m pip install -r requirements-benchmark.txt

# Isaac Sim 6.0.0.1 and PyTorch (creates .venv-isaacsim)
bash install_isaacsim.sh
```

## Validate the task packages

```bash
python3 -B scripts/validate_task_layout.py
```

This checks package structure, documentation links, and all 217 persona bindings. It does not run physics or establish policy success.

## Quick start

List the registered tasks, their instructions, and persona labels:

```bash
python3 -m persona_robot_bench tasks
```

Open a task's initial scene in the Isaac Sim viewer:

```bash
bash open_task.sh --task 18
```

Run the scripted controller on a physical task:

```bash
bash scripts/isaac_python.sh -m persona_robot_bench.sim.rollout \
  --task 18 --personas A B --seeds 100 --out outputs/isaac
```

Run a fast, simulator-free kinematic rollout:

```bash
python3 -m persona_robot_bench rollout \
  --task 18 --personas A B --seeds 100 --out outputs/kinematic
```

## Connect your policy

PersonaRobotBench separates *understanding the user* from *executing the preference*. The reported Task100 language-model execution policies choose parameterized skills from structured simulator inputs. The shared controller translates those choices into motion for Isaac Sim. The public integration interface also accepts joint targets from a custom policy. See the [recorded policy protocols](results/README.md) and the [policy interface](docs/persona_policy_interface.md).

Compile a supplied profile into a personalized instruction:

```bash
python3 -m persona_bridge compile --task 18 \
  --profile examples/persona_bridge/matraix_beverage.json \
  --output outputs/persona_bridge/beverage_A.json
```

Inspect the available cases and their authored preferences:

```bash
python3 -m persona_bridge catalog
```

Run your own policy through a task package:

```bash
bash run_task.sh --task 18 --persona A --mode simulate \
  --policy my_policy:make_policy --headless
```

`--policy` takes a `module:factory` pair. The factory receives the task object and returns an object with a `step(observation, dt)` method. The observation contains the task instruction, the current user's preference fields, measured object and fixture state, robot joint positions, held objects, end-effector poses, and elapsed simulated time. See [`docs/persona_policy_interface.md`](docs/persona_policy_interface.md) for the public contract.

Without `--instruction-file`, the factory receives the native task object (the integration and debugging interface above). With `--instruction-file`, it receives a frozen `PublicPolicyContext` and sensor-only observations. See [Evaluating a robot policy](docs/policy_evaluation.md) for the complete single-task recipe, a batch sweep, the report fields, and the multi-seed limitation.

## Task package layout

```text
tasks/<folder>/
  README.md                  task description and persona cases
  config/task.json           scene, objects, instruction, verifier parameters
  config/personas.json       task-local persona definitions
  config/benchmark.json      benchmark-facing checks and process preferences
  config/reference_goals.json
  task_logic.py              native evaluator
  run_task.py                Isaac Sim entry point
  scenes/                    initial scene and goal states
  assets/                    task assets and robot model
```

Persona labels A/B/C/D are **local to each task**. They do not identify a persistent user across the benchmark, and the same profile may map to different labels on different tasks.

## Evaluation

- **Rule A** requires strict native success under the task's evaluator.
- **Rule B** additionally rejects an explicit violation of the task's process preferences.

See [historical evaluation results](results/README.md) for the model cohorts and their different settings. The evaluation protocol, verification signals, and metric definitions are documented in [`docs/evaluation.md`](docs/evaluation.md). Each task's `README.md` lists its own checks and thresholds. Static previews and reference goal states are not evidence of a successful policy execution.

## Repository layout

| Path | Contents |
|---|---|
| `persona_robot_bench/` | Benchmark environment, scoring, protocol, and CPU/Isaac backends |
| `persona_bridge/` | Profile-to-instruction compiler and policy interface |
| `tasks/` | 100 task packages and 217 persona cases |
| `home_backgrounds/`, `scene_sets/` | Shared scene assets |
| `scripts/` | Task registry, shared builders, validators, and launchers |
| `docs/` | Task index, running guide, evaluation protocol, policy interface |
| `results/` | Summary tables for recorded policy cohorts |
| [Task100 v2 overview](previews/task_overview_100/README.md) | Static previews of all 100 release scenes |
| `examples/persona_bridge/` | Example profiles for the policy interface |

The task registry is `scripts/task_registry.py`. It is the single source of truth for release membership.

## Scope and reporting

This is a simulation benchmark. Reported scores describe the disclosed controller and planner interfaces; they are not a claim of deployed robot performance. A completed simulator episode, a static reference image, a scripted physics check, and a model rollout establish different levels of evidence. Report the exact task, persona, seed, controller configuration, and source revision with any new result.

## Citation and license

Cite the [arXiv paper](https://arxiv.org/abs/2612.01475) and record the exact commit or release tag used in your experiment.

```bibtex
@misc{hu2026personarobotbenchbenchmarkuserpreferenceinference,
  title={PersonaRobotBench: A Benchmark for User-Preference Inference and Personalized Robot Execution},
  author={Haodi Hu and Haichao Zhang and Cong Wang and Zongtan Li and Qisen Cheng and Zhiwen Qiu
          and Yi Ge and Lixin Tu and Xihang Yu and Mengzhao Jia and Pengsong Zhang and Yixuan
          Wang and Xiang Shi and Zheyuan Deng and Jingwen Zhang and Taoran Li and Chang Shi and
          Pengyi Liao and Yu Wang and Haixin Wang and Yuan Zhuang and Dihong Huang and Zhibin Li
          and Robert Joseph George and Yueying Li and Yun Fu and Yijun Wang and Xiaomin Li and
          Yuexing Hao},
  year={2026},
  eprint={2612.01475},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.01475},
}
```

- Python source is licensed under [Apache 2.0](LICENSE).
- Task data, documentation and project media are licensed under [CC BY 4.0](LICENSE-DATA). The data license credits the PersonaRobotBench contributors.
- Bundled third-party assets retain their own terms. See [Third-party notices](THIRD_PARTY_NOTICES.md).

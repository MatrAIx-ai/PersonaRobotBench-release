# Installing and running tasks

The release launchers select **100 tasks (IDs 1–100) and 217 persona cases** from [`tasks/`](../tasks/README.md). Run the commands below from the repository root. Keep the repository together: task scenes reference robot assets and shared layers in other folders. Use the [main README](../README.md) for the project overview and [persona-to-policy guide](persona_policy_interface.md) for instruction compilation and GR00T integration.

## Install Isaac Sim on Linux

The [installer](../install_isaacsim.sh) supports Linux x86_64. It requires Python with pip, internet access, sufficient disk space, and an NVIDIA driver for which `nvidia-smi` succeeds. Check NVIDIA's [hardware and OS requirements](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html) before installing.

```bash
git clone https://github.com/MatrAIx-ai/PersonaRobotBench-release.git PersonaRobotBench
cd PersonaRobotBench
bash install_isaacsim.sh
```

The installer creates `.venv-isaacsim` using Python 3.12, Isaac Sim 6.0.0.1, and PyTorch 2.11.0 with CUDA 12.8. Versions are pinned in [requirements-isaacsim.txt](../requirements-isaacsim.txt) and [requirements-torch.txt](../requirements-torch.txt). Downloads, caches and installation logs stay in ignored local directories. Isaac Sim is installed separately; its binaries are not distributed with this repository.

Check the checkout before starting Isaac Sim:

```bash
python3 -B scripts/validate_task_layout.py
```

This checks package structure, local documentation links and all 217 instruction/case bindings. It does not run physics. For the separate model-planning environment, use Python 3.11 or newer (Python 3.12 is recommended); see [model evaluation](model_rollouts.md).

Review NVIDIA's license prompt on first launch. Initial shader compilation can take several minutes. NVIDIA's [Python installation guide](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/install_python.html) describes the underlying installation.

## Select an existing installation

For an existing pip environment:

```bash
export ISAACSIM_PYTHON=/absolute/path/to/isaacsim-environment/bin/python
bash open_task.sh --task desk
```

For an existing Isaac Sim binary installation:

```bash
export ISAACSIM_ROOT=/absolute/path/to/isaac-sim
bash open_task.sh --task desk
```

[scripts/isaac_python.sh](../scripts/isaac_python.sh) selects `ISAACSIM_PYTHON`, then `ISAACSIM_ROOT/python.sh`, then `.venv-isaacsim/bin/python`. It checks the NVIDIA driver and clears `PYTHONPATH` and `PYTHONHOME` before launch. Custom policy modules must therefore be importable from the repository or the selected environment, rather than only through `PYTHONPATH`.

Task-specific recorded evidence may use another simulator version. In particular, [Task 18's furnished physical recordings](../tasks/beverage_selection/README.md) use its standalone Isaac Sim 5.1 recorder. That evidence does not validate the common Isaac Sim 6.0 runner.

## View initial and reference scenes

Close one simulator window before opening another:

```bash
bash open_task.sh --task desk
bash open_task.sh --task 18
bash open_task.sh --task 13 --scene C
bash open_task.sh --task 96 --home --scene C
```

The [viewer](../view_scene.py) accepts registered task numbers and aliases. `initial` is the shared starting scene; `A`, `B`, and configured `C` select authored reference outcomes. `--scene environment` opens the task without G1 where that layer is provided. Use `bash open_task.sh --help` for viewer options and `python3 -m persona_bridge catalog` for current task IDs, folders and case IDs. Aliases are defined in the [registry](../scripts/task_registry.py).

The viewer selects `/World/Cameras/Overview`. Use the viewport camera menu to choose other cameras provided by the task, such as `TopDown`. Opening a reference scene or pressing Play does not run a manipulation policy or establish task success.

`--home` selects a delivered furnished layer for tasks in the [shared background scope](../home_backgrounds/task_scope.py). Tasks 82–87 have their own worksites and should be opened without it. See the [background guide](../home_backgrounds/README.md) and [4K gallery](../home_backgrounds/previews/4k/README.md). Shared background scenery is generally visual-only; task-specific physical recorders may add documented colliders, as Task 18 does.

## Run a shared cafe task set

The [Persona Cafe](../scene_sets/cafe/README.md) places Tasks 2, 5, 9, 11, 26 and 79 in one physical room with a shared G1:

```bash
bash run_scene_set.sh --station coffee --persona A
bash run_scene_set.sh --task-set guest_service --station handover --persona B
```

Close one viewer before opening the next. The panel selects and resets task episodes, switches between room/station/robot cameras, and provides manual joint controls. Changing stations resets the scene and relocates the fixed robot mount; it does not navigate between stations. See the [scene guide](../scene_sets/cafe/README.md) for supported task sets, public policy inputs, physical diagnostics and HD captures. The launcher uses the installation settings above, with a local `.runtime/isaacsim-python` fallback when no explicit setting or installer environment is present.

## Open USD directly, including on Windows

In an installed Isaac Sim, choose **File → Open**. Examples:

| View | File relative to the repository |
| --- | --- |
| Desk initial scene with G1 | `tasks/shared_desk/scenes/shared_desk_g1.usda` |
| Books, persona C reference | `tasks/book_organization/scenes/goal_C.usda` |
| Furnished curtain initial scene | `home_backgrounds/curtain_positioning_home_initial.usda` |

Task scenes usually follow `tasks/<package>/scenes/<package>_g1.usda`; reference layers use `goal_<case>.usda`. Preserve relative asset paths and the full directory structure when moving the checkout. Launch commands by ID or alias remain rooted at the repository; standalone Python commands now use `tasks/<package>/<script>.py`.

The shell launchers target Linux. For a Windows binary installation, the equivalent viewer invocation from PowerShell is:

```powershell
& 'C:\isaac-sim\python.bat' 'C:\tasks\PersonaRobotBench\view_scene.py' --task laundry
```

Windows execution has not been validated here.

## Run physics and a policy

For an uncommanded physics run:

```bash
mkdir -p outputs
bash run_task.sh --task 18 --persona A --mode simulate \
  --headless --steps 240 --report outputs/beverage_physics.json
```

Without a policy, this checks loading and physics behavior; it does not attempt the task. Available flags vary across older task runners, so inspect `bash run_task.sh --task 18 --help` for the selected package. The common runner supports `--cameras`, `--camera-resolution`, `--gpu`, `--capture`, and `--home`. `--headless` requires a finite step budget. Most manipulation scenes fix G1's pelvis; `--free-base` needs an external balance controller.

The default policy interface calls `factory(task)` from `--policy your_module:create_policy`. The controller implements `step(observation, dt)` and returns:

```python
{"joint_targets_rad": {"joint_name": target_radians}, "done": False}
```

These are named absolute joint-position targets. `done=True` stops further policy calls while the remaining physics steps continue, allowing objects to settle. Task success comes from the scorer, including required trajectory and contact evidence. Legacy observations often include explicit preferences and exact object state; their contents are documented per task.

For the public instruction interface:

```bash
python3 -m persona_bridge compile --task 18 \
  --profile examples/persona_bridge/matraix_beverage.json \
  --output outputs/persona_bridge/beverage_A.json
bash run_task.sh --task 18 --persona A --mode simulate \
  --instruction-file outputs/persona_bridge/beverage_A.json \
  --policy examples.persona_bridge.inspect_policy:create_policy \
  --cameras /World/Cameras/Overview --headless --steps 2 \
  --report outputs/persona_bridge/inspection.json
```

This inspection policy prints the public inputs and issues no motion. `--instruction-file` selects a shared bootstrap for all registered tasks, validates the compiled task/case binding before simulator startup, and passes a frozen `PublicPolicyContext` to the factory. Observations contain compiled/raw instructions, measured robot state, requested RGB and timing metadata. This API excludes hidden profiles and object-pose dictionaries; it is not a Python or filesystem sandbox.

To check the compiled file and launch arguments without starting Isaac Sim:

```bash
python3 scripts/run_persona_bridge_task.py --task 18 --validate-only \
  --instruction-file outputs/persona_bridge/beverage_A.json \
  --mode simulate --persona A \
  --policy examples.persona_bridge.inspect_policy:create_policy \
  --cameras /World/Cameras/Overview
```

See the [interface guide](persona_policy_interface.md) for GR00T camera/state mappings, action decoding and timing. For a complete joint-target policy recipe, batch sweep, report fields, and the single-layout limitation, see [Evaluating a robot policy](policy_evaluation.md). Compilation and preflight coverage do not establish successful physical execution. For reproducible physical baselines, follow the task-local instructions and evidence for [Task 18](../tasks/beverage_selection/README.md) and [Task 87](../tasks/painter_speaker_volume/README.md), rather than substituting authored goal scenes.

For rebuilding scenes, checking assets and rendering new previews, see [maintenance](maintenance.md).

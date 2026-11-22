# Validation, rebuilding and previews

The checked-in scenes can be opened directly; rebuilding is optional. Run commands from the repository root and use the [installation guide](running_tasks.md) to select Python/Isaac Sim. Task-local READMEs define the authoritative execution and evidence procedures.

## Choose the validation scope

Different checks answer different questions:

| Check | What it establishes |
| --- | --- |
| Persona compilation and binding | Supplied preferences compile and match an existing evaluation case |
| CPU logic tests and synthetic trajectories | API behavior and evaluator acceptance/rejection rules |
| USD composition and asset checks | Delivered layers, dependencies, geometry metadata and provenance |
| RTX previews | Appearance of the captured scene and layout |
| Recorded physical episodes | Measured behavior under the recorded controller and simulator conditions |

Successful compilation, authored goal layouts and synthetic fixtures do not establish robot completion. [Task 18's furnished delivery evidence](../tasks/beverage_selection/PHYSICAL_DELIVERY.md) and [Task 87's records](../tasks/painter_speaker_volume/README.md) document physical baselines separately.

For the current checkout's package structure, documentation links, instruction compilation and case binding:

```bash
python3 scripts/validate_task_layout.py
```

For the instruction interface:

```bash
python3 -m persona_bridge validate-catalog \
  --output outputs/persona_bridge/catalog_compilation.json
python3 -B -m unittest discover -s tests -p 'test_persona_bridge*.py' -v
```

The release catalog covers 100 registered tasks and 217 cases. The first command tests export, compilation and case binding only. Interface tests use NumPy for the optional GR00T adapter; PyYAML enables YAML input coverage. No pretrained model or GPU is required.

## Historical validation records

Checked-in reports describe the source and scope used for their original runs. The interface and directory-migration records describe earlier task sets, before the current 100-task, 217-case release scope:

| Record | Catalog at capture | Scope |
| --- | --- | --- |
| [Original persona interface](../validation/persona_bridge_report.json) | 115 tasks, 256 cases | Compilation and case binding, 85 CPU checks, fake-model calls and mocked runner integration; before importing Tasks 20–21 and adding Task 131 |
| [Task directory migration](../validation/task_directory_migration.json) | 117 tasks, 260 cases | Moving packages into `tasks/`, importing Tasks 20–21, asset preservation and offline integration checks |
| [Directory layout check](../validation/task_directory_layout_report.json) | 117 tasks, 260 cases | Migration-era package/link/binding checks and composition of 386 USD scenes; before adding Task 131 |

Use the commands above to check the current checkout. Keep the original reports and counts intact so their provenance remains traceable.

Model and simulator reports remain evidence for their recorded runs: [GR00T inference](../validation/local_gr00t_probe.json), [Task 1 GR00T motion](../validation/local_gr00t_video.json), [Task 1 Astra motion](../validation/local_astra_video.json), [Task 18 Astra delivery](../validation/astra_beverage_demo.json) and [Task 87 Astra volume adjustment](../validation/astra_persona_demo.json). Task 1's records do not evaluate task success; the Task 18 and 87 A/B demonstrations include native persona scoring and opposite-persona controls. Additional task-local evidence is linked from each package's README, including the [Task 14 assisted physics check](../validation/task131_whiteboard_reset/README.md).

Source hashes and historical paths identify the files used for each run. The [historical-path resolver](../scripts/repository_paths.py) locates pre-migration files without rewriting the recorded hashes. Moving packages, changing IDs or updating links does not constitute a new simulator rollout. Task-specific execution records do not establish benchmark-wide completion or persona adherence.

## Offline USD checks

[scripts/usd_python.sh](../scripts/usd_python.sh) selects a Python environment with `pxr` without starting `SimulationApp` or requiring a GPU. Set `USD_PYTHON` explicitly when needed. An ordinary preview environment can be created with:

```bash
python3 -m venv .venv-preview
.venv-preview/bin/pip install -r tasks/coffee_station/requirements-preview.txt
bash scripts/usd_python.sh scripts/validate_repository.py
```

The [repository validator](../scripts/validate_repository.py) checks its defined task cohort, vendor provenance, portable/relocated USD composition, shared furnished backgrounds, published previews and file-size limits. It records `validation/repository_report.json`; it is not a single complete semantic or physical test for every registered task.

Use scoped validators for the document and expansion families:

```bash
bash scripts/usd_python.sh scripts/validate_document_tasks.py \
  --task 13 29 --report outputs/validation/document_subset.json
bash scripts/usd_python.sh scripts/validate_expansion_tasks.py \
  --task 95 96 --report outputs/validation/expansion_subset.json
bash scripts/usd_python.sh home_backgrounds/validate_backgrounds.py
```

Validators may refresh reports, including task-local reports. Inspect the resulting diff and retain accurate scope labels. Additional families have their own checks, including the [interaction-task validator](../scripts/new_interactions/validate.py) and task-local physical-evidence verifiers. Do not replace those checks with final-pose validation when the task scores order, contact, speed, release or other process conditions.

## Rebuild selected scenes

Read the selected package's README before rebuilding. Prefer explicit task selection:

```bash
bash scripts/usd_python.sh scripts/build_document_tasks.py --task 13 29 --validate
bash scripts/usd_python.sh scripts/build_expansion_tasks.py --task 95 96 --validate
```

The [document builder](../scripts/build_document_tasks.py) calls each selected package's builder. The [expansion builder](../scripts/build_expansion_tasks.py) also accepts `--generate`, which rewrites selected package source/configuration from its catalog before building; use it only when those generated definitions are intended to change. Omitting `--task` expands these operations to the script's entire cohort.

Task 82's worksite is independently maintained. Keep it outside unrelated batch regeneration and follow its [package documentation](../tasks/masonry_workbench/README.md) for any separately scoped work. Other bespoke tasks likewise retain their own builders and evidence workflows.

Use [scripts/task_registry.py](../scripts/task_registry.py) for current launchable IDs and aliases. After intended catalog changes, `python3 scripts/update_task_catalog.py` refreshes the design record. The [release design catalog](task_catalog.md) covers Tasks 1–100. Historical validation records retain their original scope and numbering.

## Render task previews

Rendering needs Isaac Sim and a working GPU. Capture only the affected task/layout first. The older task-preview renderer accepts its own alias set:

```bash
bash scripts/isaac_python.sh scripts/render_isaac_previews.py --task coffee --layout initial
```

It records source/image hashes, renderer settings and camera framing in the task's capture manifest. These are layout captures, not policy episodes. Once all configured layouts have valid captures, the Pillow-based [comparison assembler](../scripts/assemble_isaac_previews.py) accepts package folders, for example `python3 scripts/assemble_isaac_previews.py coffee_station`. The [overview assembler](../scripts/assemble_task_overview.py) builds its defined contact-sheet cohorts, not a universal execution summary for all registered tasks.

For document/expansion scenes, use the review capture tool:

```bash
python3 scripts/inspect_document_tasks.py --scope document --task 13 --dry-run
bash scripts/isaac_python.sh scripts/inspect_document_tasks.py \
  --scope document --task 13 --layout all --camera Overview TopDown
bash scripts/isaac_python.sh scripts/inspect_document_tasks.py \
  --scope expansion --task 96 --layout all --camera Overview TopDown
```

Each invocation writes a plan or capture manifest beneath a unique output directory. Capturing and visual review are separate steps. The [publication helper](../scripts/publish_task_previews.py) accepts selected tasks and reviewed capture manifests; `--check` validates published copies without requiring the original local outputs:

```bash
bash scripts/usd_python.sh scripts/publish_task_previews.py --task 13 --check
```

Preserve the distinction between static reference previews and images from recorded executions. Follow the task-specific recorder/publication path for Task 18 and Task 87 rather than replacing their physical evidence with generic reference captures.

For a static view with a smaller memory footprint, use the installed OpenUSD Storm libraries without starting Isaac Sim:

```bash
bash scripts/usd_imaging_python.sh scripts/render_usd_task_previews.py \
  --task 33 --output outputs/previews/drill_press_setup
```

This renders the current composed G1 scenes with the authored overview camera. Its manifest records every source-layer and image hash, renderer, camera framing and session-only lighting changes. Storm images show authored reference layouts; they are not RTX captures or physical rollouts.

## Furnished-background rendering and publication

The [background guide](../home_backgrounds/README.md) documents scene builders, material sources and the shared scope. Its [scope file](../home_backgrounds/task_scope.py) lists packages with independently maintained worksites and previews. Select one covered task for a capture or retry:

```bash
python3 home_backgrounds/render_backgrounds.py --task 98 --layout initial --dry-run
bash scripts/isaac_python.sh home_backgrounds/render_backgrounds.py --task 98 --layout initial
python3 home_backgrounds/publish_hd_previews.py --check
```

The renderer produces 3840 × 2160 images, child logs and manifests under `outputs/background_4k_review/`. With no task selection, it processes the shared background scope in separate task processes. A completed capture is still pending visual review. Publication requires reviewed manifests covering the full configured background scope, potentially supplied as multiple files:

```bash
python3 home_backgrounds/publish_hd_previews.py \
  --manifest /absolute/path/to/reviewed/manifest.json
```

Publication and `--check` require Pillow, not a GPU. The publisher checks scene/layer/texture hashes, image dimensions and provenance before updating the gallery. Individual published JPEGs retain capture dimensions; overview sheets are resized derivatives. Renderer upscaling and lossy encoding are documented in the manifests.

## Keep deliverables reproducible

Keep vendor licenses and hashes with their assets; see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Review source, configuration, reports and previews together when they change. Leave simulator installations, caches, `.env` files, logs and temporary outputs outside commits using the existing [.gitignore](../.gitignore).

Keep task evidence tied to its actual simulator, controller, initial state and source hashes. Report a new task or controller result only at the level actually validated.

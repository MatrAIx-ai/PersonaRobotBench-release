# Task packages

This directory contains the **100 release task packages, numbered 1–100, with 217 persona cases**. The [task index](../docs/tasks.md) lists their shared instructions, persona cases and package documentation. Registration describes available configurations; physical execution and persona success depend on each task's recorded evidence.

Each package keeps its configuration, scene layers, Python code, previews and evidence together. Shared helpers remain in [`scripts/`](../scripts/), furnished backgrounds in [`home_backgrounds/`](../home_backgrounds/README.md), and launchers at the repository root. Some packages share licensed robot assets, so keep the whole checkout together.

Run from the repository root; resolve current task IDs and aliases through the registry:

```bash
bash open_task.sh --task 18
bash run_task.sh --task 18 --persona A --mode inspect
python3 scripts/task_registry.py 18

# Direct task scripts use the package path.
bash scripts/usd_python.sh tasks/beverage_selection/validate.py
```

## Imported branch tasks

Task packages from [`Zongtan/task_20_21fork`](https://github.com/HHD000EXE/PersonaRobotBench/tree/Zongtan/task_20_21fork) were imported from commit [`8d52f977`](https://github.com/HHD000EXE/PersonaRobotBench/commit/8d52f977f2f2e4409ff908bef0d200ab1073c460). Their provisional configuration IDs 17 and 14 are now 20 and 21. Existing task definitions and persona cases were retained; importing them does not certify alignment with the original designs.

| ID / alias | Package | Implementation and remaining scope |
| --- | --- | --- |
| 20 / `supply` | [Supply rack arrangement](supply_rack/README.md) | Five cartons; A stands and uses the 1.05 m shelf, B uses a wheelchair and the 0.70 m shelf. The source design labels these users oppositely and describes one object. Historical Isaac Sim 5.1 reference fixtures passed; the manipulation attempt achieved **0/5 lifts**. Design alignment and successful manipulation remain unfinished. |
| 21 / `medication` | [Morning medication preparation](medication_prep/README.md) | Select fictional color-coded morning bottles and water/applesauce on a home counter. The original design describes a pharmacy and disease information from prior context; those inference requirements are not implemented here. Offline scene/scorer evidence is retained; learned policy success is unverified. |

These packages remain work in progress. Their historical reports and source snapshots document the pre-migration implementation; no new simulator run is implied by the directory or ID update. Each README identifies its actual instruction and scoring behavior.

## Backup packages

Only Tasks 1–100 are registered in this release; retired and unregistered designs are not included.

Task 87 remains [painter speaker volume](painter_speaker_volume/README.md). The former fastener-sorting implementation remains retired.

## Adding or updating tasks

Keep `tasks/` and the [release registry](../scripts/task_registry.py) limited to Tasks 1–100. Any future change to the release set must explicitly update the registry and its agreed task IDs. Update the [task index](../docs/tasks.md), applicable design records and links. Resolve task identifiers through the registry and locate their packages under `tasks/`. The [historical-path resolver](../scripts/repository_paths.py) reads pre-migration evidence paths without rewriting their recorded hashes. Preserve relative USD asset references when building scenes.

Branches created before the directory move should rebase on the new layout and adapt paths before merging. Do not reintroduce root-level task directories. Preserve each task's shared initial scene, instruction and persona semantics unless a separate task-design change is intended, and record the scope of validation in its README.

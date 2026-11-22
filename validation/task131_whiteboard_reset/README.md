# Task 131 whiteboard reset: check evidence

Physics check of [whiteboard_reset](../../tasks/whiteboard_reset/README.md) by Astra on 2026-10-08,
on Stampede3 rtx-small (RTX PRO 6000 Blackwell), with Isaac Sim 6.0 running in Apptainer.
The physics source was `1f95a41da8e8708f9debf470dae7551db51b6012`, a clean frozen snapshot from
the development branch, where the task was numbered 135. The check pipeline and benchmark adapter
live on the `infra_core` branch.
The scripted expert ran on train seeds 100–109 with the documented assisted base and grasp.

| User | Usable (goal, settling and physics fidelity) |
|---|---|
| A preserve action items | 10/10 |
| B preserve diagram | 10/10 |
| C preserve schedule | 10/10 |
| D preserve brainstorming | 10/10 |

| File | Contents |
|---|---|
| `physics_1f95a41/<episode>.json` | Scored `result.json` of each episode (the `episode.npz` recordings are not included) |
| `physics_1f95a41/run_info.json` | Batch provenance: commit, snapshot, GPU, driver, command |
| `phys_summary.txt` | `scripts/phys_summary.py` output for the batch |
| `kinematic_sweep_131_s100-102.jsonl` | No-physics sweep of the renumbered task 131. It is identical, field by field, to the checked task-135 sweep. |
| `review/*.jpg` | Seed-100 head, overview and detail frames used for the visual review |

How renumbering 135 → 131 was verified to preserve behavior:

- Seeded resets use a fixed random stream (`LAYOUT_STREAM = 135`), so seeds 100–109 give the
  layouts that were checked.
- `build_scene` regenerates all seven USD files and `config/runtime.json` byte-identically on
  `infra_core`. On `main` the only difference is the G1 reference path in `whiteboard_reset_g1.usda`
  (`../../shared_desk/assets/vendor/...`, the same asset bytes), because packages live under `tasks/`.
- Expert plans, seeded layouts for seeds 100–109, the planner context and every cross-user
  evaluation match the checked package.

The physics batch itself was not rerun after renumbering.

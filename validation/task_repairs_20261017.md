# Selected task repairs integrated on 2026-10-17

The repairs of **32, 37, 39, 40, 61, 62, 67 and 73** are integrated into the `tasks/` layout, with their required `persona_robot_bench` controllers and calibration. The full scene catalog remains in `scripts/task_registry.py`; the benchmark registry exposes these eight integrated tasks. Task 68/69's existing native controllers and saved completion evidence remain available through their task adapters.

This is a selective integration of task changes. Other task changes on the source branches, later unrelated behavior adapters, and unsuccessful Task 30/89 repair policies are not included. The [manifest](task_repairs_20261017/manifest.json) pins source commits, configuration hashes and validation provenance.

## Imported execution evidence

These counts are the source branches' **ten-seed physical checks**, not new runs on the merged checkout. Their raw batches remain on the original checking machines. The exact source report excerpts are retained alongside the manifest.

| Task | Source branch / repair | What was integrated | Upstream physical usable counts |
|---|---|---|---|
| 32 | `lixin/greeting-adapter`, `816b0729` | Native joint-driven wave, salute and heart gestures; measured-history adapter and evidence persistence | A/B/C: 10/10 each |
| 37 | `lixin/reapply`, `f983b8fc` | Reachable revised stand/target layout and regenerated scenes | A/B: 10/10 each |
| 39 | `lixin/reapply`, `f983b8fc` | Revised delivery layout and regenerated scenes | A/B: 10/10 each |
| 40 | `lixin/reapply`, `6653612d` | Low grocery cart, side-by-side shelves, revised object geometry and placements | A/B: 9/10 each |
| 61 | `yi/fix_task61-80`, `ff4cc1ee` | Revised desk layout, phone handover/regrasp, drawer placement and immediate closing | A: 9/10; B: 10/10 |
| 62 | `yi/fix_task61-80`, `719ebf58` | Revised entryway layout, left-hand flat umbrella carry, safe retreat and fresh episode controller state | A/B: 8/10 each |
| 67 | `yi/fix_task61-80`, `7dbc296c` | Reachable transfer layout, offset grasp, command-seeded IK and shaped turning targets | A/B: 10/10 each |
| 73 | `yi/fix_task61-80`, `ea51a835` | Cabinet approach/layout, recessed front panel, release lifts and B's right-hand knife pick | A: 3/10; B: 9/10 |

37/39/40's rates describe modified layouts; 37 and 39 already had successful episodes before those changes. Task 40 changes more than a minimal reach defect. 61/62/67/73 also contain the earlier task-local layout repairs needed by the successful controllers. Those configuration changes are explicit in the manifest and Git diff.

The controllers use the original benchmark's **assisted base, grasps and fixtures** where configured. Task 32's fixed-base gesture uses measured joints without assisted state writes. Task 67's orientation check excludes in-place turning within 2.5 cm of the two endpoints while retaining the 85% transport-distance and moving-time requirements; this evaluator change is confined to 67. Task 68/69's contact scoring is unchanged.

Known limits remain: 73 A has successful examples but only 3/10 usable; 62 B falls to 7/10 when dataset `no_drops` is required; 61 B can catch the drawer's inner plate (not covered by the static-collider check). These counts are not contact-free or fully autonomous manipulation certificates.

## Reproduction

Outside Isaac's Python environment, install the CPU dependency with `python -m pip install -r requirements-benchmark.txt`. From the repository root:

```bash
python -m persona_robot_bench tasks
python -m persona_robot_bench rollout --task 67 --personas A B --seeds 100 --out outputs/transport_cpu

# One task/persona per simulator process on a memory-constrained desktop.
# Set ISAACSIM_PYTHON to your installed Isaac Sim launcher.
python validation/task_repairs_20261017/memory_guard.py greeting_smoke \
  bash scripts/isaac_python.sh -m persona_robot_bench.sim.rollout \
  --task 32 --personas A --seeds 100 --headless --cpu-threads 4 \
  --out outputs/greeting_physics
```

The physics launcher disables unused viewport updates when headless with no cameras. Live tests are run serially, without CPU sweeps in parallel. Local resource guards stop a process tree at its configured RSS cap (5 GiB initially, 6.5 GiB for the second attempt) or when host available memory drops below its reserve (2.5 GiB initially, then 3 GiB). The limits and observed peaks are saved per attempt; neither cap is a task-scoring threshold. A resource stop is recorded separately from a task failure. Requesting cameras enables the ordinary rendering path and can require substantially more memory.

The CPU backend establishes geometry/control-flow consistency; it cannot supply the measured physics history required by Task 32. Synthetic reference trajectories remain evaluation fixtures and cannot establish physical success or enter dataset selection as real demonstrations. Use the ordinary task scene for these checks: old furnished backgrounds and reference images may show superseded layouts.

## Integration verification

Local verification results and retained episode artifacts are recorded in the manifest. Upstream success rates above remain separately attributed to their original sources.

- Package/layout checks retain 118 catalog tasks and 264 persona bindings.
- The CPU sweep of seed 100 reaches the native goal in all 14 cases of 37/39/40/61/62/67/73. Execution fidelity passes in 13/14; charging B is flagged for planned desk penetration (arm 2.8 cm, held object 3.8 cm). This is geometry/control-flow coverage, not 14 successful physical episodes.
- Task 32 A seed 100 completes physically, passes its native evaluator, fails the other personas, and passes the measured-history/no-assisted-state-write audit. Its [full episode](task_repairs_20261017/task32_A_100.npz) and [result](task_repairs_20261017/task32_A_100.result.json) are retained. The initial multi-persona process ended after that first saved completion; B/C are not counted as completed attempts.
- Subsequent isolated starts for 32 B and 61 B were stopped during startup by the memory guard, at 5.28 and 6.50 GiB process-tree RSS respectively; minimum host available memory was 5.11 and 3.97 GiB. Neither produced a completed episode. They are resource stops, not task failures or new qualifications. The provisional minimal-rendering setting used in those two starts was removed; the integrated launcher keeps the source renderer and limits worker threads to four.
- The three unchanged saved native completions (68 A/B and 69 A) still pass rescoring after the Task 67 evaluator change.

The regression suite and its exact counts are recorded in the manifest. This integration does not claim to have rerun the source branches' ten-seed physical batches on this desktop.

## Outstanding tasks from the requested list

| Task | Disposition | Reason |
|---|---|---|
| 14 table tennis | Replacement candidate | Main requires measured rallies and paddle contacts; the other branch implements a different serving task and does not verify this contract |
| 25 vacuum cleaning | Replacement already reported in branch notes; original package remains unresolved | No implemented suction/dirt-mass instrumentation and successful native policy |
| 30 modular disassembly | Replacement candidate under the current assisted-grasp stack | A/B 0/10; collar-supported rings are expelled when a held peg is repositioned, and B cannot grasp rings around the pegs |
| 33 part measurement | Replacement already reported in branch notes; original package remains unresolved | No calibrated reading/tool-contact execution evidence |
| 34 vegetable cooking | Replacement already reported in branch notes; original package remains unresolved | No heating/temperature instrumentation and successful native policy |
| 51 knife storage | Unresolved repair candidate; replacement is not yet required | Cutting-board stance and knife-flat orientation are unresolved; added drawer rails do not fix them |
| 89 carrying trips | Replacement recommended by the consolidated infra report | Latest bounded physical pilot A/B 0/2 each; paired pickup/carry and trip constraints still fail |

Thus **14, 25, 30, 33, 34 and 89** are the remaining replacement candidates. **51** still needs a focused repair or a replacement decision; its failure does not establish that the task itself is impossible. Task 73 is retained under the requested feasibility standard because both personas have successful physical examples.

The statement that 25/33/34 were replaced comes from the 2026-10-16 note in `lixin/greeting-adapter`; it references a team-chat decision. This integration does not invent replacement designs or overwrite those task IDs.

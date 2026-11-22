# Task 14 and Task 51 integration

| Public task | Package | Original ID | Historical physics evidence |
| ---: | --- | ---: | --- |
| 14 | [Whiteboard reset](../../tasks/whiteboard_reset/README.md) | 131 (checked as 135) | A/B/C/D each 10/10 usable, seeds 100–109 |
| 51 | [Stamp press operation](../../tasks/stamp_press_operation/README.md) | 110 | A/B each 10/10; two complete baseline traces and a no-action control are committed |

The [manifest](manifest.json) records the assignment, exact archived file hashes, source commits and physical result records. The previous domino and knife packages are byte-preserving moves from main `ba0d0bc9` into `retired_tasks/`. Source IDs 131 and 110 have no duplicate public registration. The current registry contains 111 tasks and 246 persona cases; two other standalone packages remain outside it.

Whiteboard retains layout stream 135 and imports the checked native `wipe_region` bridge from `infra_core` commit `fbd32b07`. [Runtime integration checks](whiteboard_runtime_checks.json) compare ten seeded layouts, plans, cross-persona scoring, malformed/synthetic runtime evidence rejection and USD calibration. The current CPU expert also completes A–D at seed 100 (4/4, geometry only; no physics). Its 40 original result JSON files remain under [the historical physics record](../task131_whiteboard_reset/README.md); raw episode arrays were not committed, so this update does not independently rescore those 40 trajectories. The controller uses the documented assisted grasp and fixed-base setup.

Stamp press integrates the native-contact adapter. [Current archive verification](../../tasks/stamp_press_operation/records/current_archive_verification.json) passes 56 checks, including complete source snapshots, artifact hashes, native contacts, full trace rescoring, cross-persona rejection, no-action rejection, video decode, frame counts and durations. The original reports and media are unchanged. This baseline pushes a passive spring-return mechanism using native fingertips; no grasp attachment drives the press.

Current offline package checks: [Whiteboard 52 checks](whiteboard_reset_checks.json), [Stamp press 230 checks](stamp_press_operation_checks.json). Scene previews include eight fresh OpenUSD Storm renders and two reviewed comparison sheets with exact source-layer hashes. Memory-guard measurements are retained beside their capture manifests; peak RSS was below 1 GB, with over 5 GB available host memory. Static previews and synthetic fixtures are not robot completions.

No new physical rollout was run. These tasks have historical completed examples under their recorded controllers; they are not newly qualified on current main. Full CPU and current catalog/layout check results are recorded in the manifest.

The [background publication check](background_publication_check.json) preserves 30 existing source-layer failures in ten unrelated packages; every differing source is unchanged from `ba0d0bc9`. The prior 129/130 smoke helper hash mismatch also remains outside this change. New Task 14/51 previews match their current sources.

Reproduce the offline integration without starting Isaac Sim:

```bash
python validation/task14_51_replacements_20261017/check_whiteboard_integration.py
PYTHONPATH=tasks python tasks/stamp_press_operation/validate.py --report outputs/stamp_checks.json
python scripts/validate_task_layout.py --usd
```

Use a Python environment with NumPy and OpenUSD for these commands. The complete stamp archive verifier additionally requires FFmpeg and FFprobe on PATH.

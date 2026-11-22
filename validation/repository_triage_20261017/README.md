# Repository reconciliation — 2026-10-17

The original heads of PRs [18](https://github.com/HHD000EXE/PersonaRobotBench/pull/18), [23](https://github.com/HHD000EXE/PersonaRobotBench/pull/23), [36](https://github.com/HHD000EXE/PersonaRobotBench/pull/36) and [37](https://github.com/HHD000EXE/PersonaRobotBench/pull/37) are preserved in the integration history. The current public catalog remains 111 tasks / 246 cases.

- PR18: eight active scene corrections, current benchmark registration/caches, rebuilt USD and 24 fresh static captures. Retired knife changes and obsolete benchmark scaffold were not reinstated. [Exact scope](pr18_integration.json).
- PR23: 18 recorded episodes audited, with archive/source checks and historical task identities preserved. [Audit](../astra_task_demos_integration_20261017.json).
- PR36/37: 19 recorded episodes audited; presentation layers and recorded sources remain distinct from current default tasks. [PR36 audit](../pr36_integration_20261017.json), [PR37 audit](../pr37_integration_20261017.json).

Integrated checks: 402 tests passed, 2 skipped, 577 subtests passed; all 363 initial/reference USD scenes compose. [Layout and link checks](integrated_layout_checks.json), [machine-readable summary](integration_summary.json).

For wetlab issues, the owner confirmed **one complete physical success per persona** as the acceptance rule. Native success/contact/process checks are retained. Issues 27, 31 and 33 are resolved from audited recorded physical batches; Task117 registration was merged into infra_core through PR38. No new physics rerun is implied for those batches. Task113 is deferred at the owner's request because its original artifacts are unavailable. Tasks114/116/118 and parent issue26 remain open while their complete physical evidence is pending. [Fresh115/119 result and package audits](wetlab_registered_results.json) verify their already-registered A/B10/10 batches; [GitHub states](original_prs_merged.json) confirm all four original PRs merged.

The first new Task116 B100 attempt reached 60 simulated seconds and was stopped safely when host available memory dropped below 3 GiB (process peak 5.11 GB). It is a diagnostic attempt, not a completion. A separate evidence-spooling fix is in progress. Physical runs use one simulator process, a 6.5 GiB process RSS ceiling and a 3 GiB host-memory reserve. The [guard](memory_guard.py) writes live resource receipts and terminates the process group before a configured limit is crossed further.

Earlier furnished images retain their original pixels and captured source hashes. Task READMEs label captures that predate the new geometry and link fresh task-local OpenUSD views. Static views are authored reference configurations, not robot rollouts.

Follow-up diagnostics: [Task114 B100](diagnostics/task114_B100_01.json) failed before seating; the new deck closed-loop repair is pending physics. [Task116 spooled B100](diagnostics/task116_B100_spooled_01.json) used about2.1GB RAM but its trace became invalid at60.1167s because no genuine robot contact preceded p1 preparation. Both are retained failures, not completions. Native validity conditions remain unchanged.

# Benchmark release scope — 2026-10-17

The release contains task IDs **1–100**, with **216 authored persona cases**.
Thirteen additional packages are outside this release and excluded from the public catalog, task selectors and default generators.

The task configurations, persona definitions, scenes and previews for the
released tasks are unchanged. Task 87 now imports identical shared helpers
from the released Task 51 package, so it does not require a backup package.
Backup scene references and direct package commands have been adapted to their
new paths. Historical media, raw evidence and captured source snapshots retain
their original bytes. This reorganization does not add physical success claims.

- [Checks](checks.json): 412 CPU tests passed, 2 skipped, 610 subtests passed.
- [Layout and bindings](layout_checks.json): 100 public packages, 13 backups,
  all 216 persona bindings and 363 composed initial/reference USD scenes.
- [Documentation links](document_links.json): no missing repository or current
  reader-facing physical link destinations.
- [Relocation inventory](relocation.json) and [preserved bytes](preservation.json).
- [Shared helper equivalence](shared_dependency.json), [background archive](background_backup.json)
  and [independent inventory audit](independent_audit.json).

No Isaac simulation was started for these checks. Previously deferred wetlab
issues and their isolated worktrees remain outside this change.

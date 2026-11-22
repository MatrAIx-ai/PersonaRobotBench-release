# Earlier task-slot snapshot and validation scope

This record describes main snapshot `ba0d0bc9`. For the latest Task 14 and 51 assignments, see [the subsequent integration record](../task14_51_replacements_20261017/README.md).

Six public slots use the implementations below. Their source numbers are removed from the public registry to avoid duplicate tasks. The previous six packages are preserved under `retired_tasks/`; all 170 original files match main commit `0c9f2200` byte for byte. [Manifest](manifest.json) records every archived file hash and task identity.

| Public ID | Package | Source design ID | Historical assisted physical successes, A/B |
| ---: | --- | ---: | --- |
| 14 | Domino cascade | 124 | No completed robot episode recorded |
| 25 | [Document camera](../../tasks/document_camera_setup/README.md) | 102 | Scripted: 10/10, 10/10 |
| 30 | [Socket tools](../../tasks/socket_set_preparation/README.md) | 107 | Scripted: 10/10, 10/10 |
| 33 | [Drill press](../../tasks/drill_press_setup/README.md) | 105 | Scripted: 9/10, 0/10; Astra Ultra: 5/10, 2/10 |
| 34 | [Inspection turntable](../../tasks/inspection_turntable_setup/README.md) | 106 | Scripted: 10/10, 0/10; Astra Ultra: 9/10, 1/10 |
| 89 | [Presentation kit](../../tasks/presentation_kit_preparation/README.md) | 103 | Scripted: 9/10, 10/10 |

The five setup packages include the repaired geometry, benchmark configuration, obstacle/fixture/camera data and runtime registration. Their randomized layouts retain the original `layout_id`. Package configuration and USD layers match source commit `6df85914` except for public ID metadata.

Historical results above come from the frozen [source report](source_TASKS.txt) and its [checking protocol](source_CHECKING.txt), copied byte for byte from `6df85914`. The report identifies each batch's actual source commit. Those controllers use an assisted base, near-contact attachment and fixture assists; raw episodes and videos were not committed. These counts establish recorded completed examples under that protocol. Tasks 33/34 B remain below the source's 8/10 reliability threshold. No new physical completion batch was run for this update.

Current verification includes [128 setup package checks plus 527 composition/metadata/semantic checks](expansion_checks.json), domino A/B/C causal positive/negative fixtures, and [current package, link, persona binding and full USD composition checks](layout_checks.json). Synthetic trajectories and reference layouts are not robot completions. CPU regression results and fresh preview resource measurements are recorded in the manifest.

Fresh task-local `usd_*` images use the current composed scenes and OpenUSD Storm, with the authored camera, a camera light and documented session-only light scaling. They are static reference renders, not Isaac RTX captures. Each `usd_capture_manifest.json` records source-layer and image hashes. Earlier Isaac images and capture manifests remain unchanged as historical evidence. Stale furnished images for these packages are excluded from the current gallery; their prior publication manifest is retained.

The full CPU regression passed **342 tests and 577 subtests**, with 2 optional tests skipped. The current layout check composed 370 scenes and validated all 249 persona bindings and 2,727 local links.

Known prior limits are retained in the manifest: historical 129/130 smoke/component records reference an older shared helper hash, and 30 retained furnished views have source-layer changes from earlier repairs. This update does not claim those older records match current main; all 19 new task-local captures match their current composed layers.

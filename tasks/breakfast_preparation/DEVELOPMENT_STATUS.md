# Breakfast selection development status

Task 17 selects muffin for A and thick cookie for B. Toast remains a distractor.

## Unified scoring and portable evidence

Verified on 2026-10-15. The live adapter, native recorder and independent replay
share `evaluate_episode(rows, persona)`. Formal success requires the complete
measured trajectory. `success` and `task_execution_verified` agree.

The shared regression suite passed 82 tests. All native persona runs passed;
no-op and wrong-choice controls failed as expected. Cross-persona replay accepts
each positive trajectory only for its intended persona. Every run in this task
uses identical measured initial object poses and identical frozen source hashes.

| Persona | Selected food | Maximum bottom lift | Airborne transport |
|---|---|---:|---:|
| A | muffin | 0.1053 m | 0.3155 m |
| B | cookie | 0.1006 m | 0.1993 m |

[records/manifest.json](records/manifest.json) indexes the committed full traces,
reports, source hashes, RTX images and successful rollout videos.
[validation_report.json](validation_report.json) summarizes results and test commands.

```bash
python3 -m scripts.manipulation_evidence verify --task 17
```

The verifier requires Python 3.10+ and the repository files, without Isaac, USD or
GPU dependencies. It checks artifact/source integrity and recomputes every result.
Numeric report comparisons allow only tiny cross-version floating-point roundoff;
acceptance decisions and check flags must agree exactly.

## Validation scope

The baseline uses fixed-base exact-state IK, native CPU PhysX and GPU RTX rendering.
Coverage is one authored initial layout with one successful run per profile and
two negative controls. Randomized robustness, visual-policy control and complete
robot/environment collision certification are outside this validation.

Earlier experiments remain in `tmp/breakfast-runtime-20261015/ and tmp/breakfast-selection-20261015/`.
This scoring/evidence work retains development recordings under
`tmp/unified-scoring-20261015/`; delivered evidence is self-contained in `records/`.

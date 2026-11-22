# Camera viewpoint development status

Task 19 picks up the camera for high/far A, low/near B and overhead C viewpoints.
Product and studio props remain fixed.

## Unified scoring and portable evidence

Verified on 2026-10-15. The live adapter, native recorder and independent replay
share `evaluate_episode(rows, persona)`. Formal success requires the complete
measured trajectory. `success` and `task_execution_verified` agree.

The shared regression suite passed 82 tests. All native persona runs passed;
no-op and wrong-choice controls failed as expected. Cross-persona replay accepts
each positive trajectory only for its intended persona. Every run in this task
uses identical measured initial object poses and identical frozen source hashes.

| Persona | Distance | Elevation | Final stable hold |
|---|---:|---:|---:|
| A | 0.551 m | 50.26 degrees | 4.142 s |
| B | 0.250 m | 14.93 degrees | 3.725 s |
| C | 0.224 m | 87.95 degrees | 3.642 s |

[records/manifest.json](records/manifest.json) indexes the committed full traces,
reports, source hashes, RTX images and successful rollout videos.
[validation_report.json](validation_report.json) summarizes results and test commands.

```bash
python3 -m scripts.manipulation_evidence verify --task 19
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

Earlier experiments remain in `tmp/photo-camera-selection-20261015/`.
This scoring/evidence work retains development recordings under
`tmp/unified-scoring-20261015/`; delivered evidence is self-contained in `records/`.

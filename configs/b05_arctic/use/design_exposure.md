# Design exposure for the ARCTIC 402 and 403 subaction contracts

Written 2026-11-05 ET, when the contracts were frozen and before any physics run or model request on these clips.

**Reviewer: nobody yet.** The board asks for 审核并冻结 and marks the criteria 待审核. These files are frozen without review, and that gap stays open until a named person reviews them.

## What the author saw of the query clips before freezing

- Printed from the source Parquet for `s01/box_use_01` and `s01/capsulemachine_use_01`: fps, frame count, first-frame object and wrist state, object and wrist position ranges, and the hinge angle sampled once per second.
- Source hinge excursions: 402 = 2.1357 rad, 403 = 1.7798 rad. These are diagnostics only and enter no threshold. They appear in this note and not in the mounted contract files.
- One rendered replay frame of 403, `visual_qc/frame_000391.jpg`, used to identify the moving part.
- Hand joint trajectories, contact fields and the rest of the rendered frames were not read.

## What else informed the design

- Asset geometry: the object URDF joint limits (0 to pi) and collision hulls, including where each moving part sits relative to the base hull.
- The 401 report and its traces (`deliverable/5_v2d/19_arctic_401_2026-11-05.md`): the mounted hand opened the box lid to 0.103 rad by a thumb hook, and the box settles after a drop of about 0.125 m.
- B06 `scripts/arctic_articulation_cycle.py` and B07 `arctic47_task_contracts_v2.json`, both unmerged, as precedents for form. B07's contact values and its 60 deg are reused with the justification in each contract; neither contract's evidence is inherited.
- Recorded hinge excursions of support takes that exclude the query, from B07's `arctic_independent_hinge_v368.json`. `s01/box_use_02` (490) and `s01/capsulemachine_use_02` (483) belong to B07 and are among them.

## Known weakness of the threshold choice

The author knew the query excursions while choosing pi/3, so the choice is not blind to them. The value is defined from the asset range, and every support take exceeds it. Feasibility on this fixture was not known when it was frozen.

## Corrections made on 2026-11-05 ET, after Astra attempts 1 and 2

**Reviewer: still nobody.** Nobody has reviewed the contract before or after these corrections.

**Why.** A review of the first freeze (`deliverable/5_v2d/19_arctic_review_2026-11-05.md`) found text the model was told to be false or misleading. The lead session allowed one more attempt per clip, attempt 3, because all four earlier trials ended `EXECUTION_FAILED` through defects in this batch's route, not through a completed model outcome. It asked for these corrections first. Attempts 1 and 2 stay on record unchanged. They ran from commits `eed0a6cf9` and `17678e96b`, on the contract text frozen in `942249f13`.

**What changed. These are corrections of text and names only; every threshold value and every computed check is the same.**

1. Model task text. "A grasp, a lift or continued contact at the end is not required" and "leave it open" are gone. Below the lid's balance angle that statement is physically false: gravity torque is zero at 1.406 rad (box) and 1.552 rad (capsule machine), the threshold is 1.047 rad, and the hinge has no friction, so a lid released below balance falls closed. The new text says the final-window requirement is on the moving part's state, hand contact during the final window is allowed, and the moving part is free to move under gravity. The balance angles and any plan are not given to the model, and they appear only in this unmounted note.
2. `max_base_tilt_rad` is now `max_base_rotation_rad`, value 0.26 rad, with a one-line meaning shown to the model. It always measured total rotation of the base over the episode, including yaw on the table. The check `base_tilt_within_limit` is now `base_rotation_within_limit`, and the metric `base_tilt_max_rad` is now `base_rotation_max_rad`, with the same computation. The rationale no longer implies that the grab limit measures this quantity: the grab limit measures hand-object rotation drift in the final window, and this check reuses only its number.
3. The pinch quality gate is declared not part of the outcome for this subaction: a pinch is not what opening by contact does, and both scripted positives are PASS with quality FAIL. It stays recorded as a diagnostic. **This is a declared waiver for a reviewer to accept or reject.**

**What was seen of attempts 1 and 2 before these corrections.**

- The author of the corrections read the 402 and 403 report, the review, the code, the contracts, and the prompt text that attempt 2 of 403 received. The report and review give per-trial numbers: 402 attempt 2 peaked at 0.282 rad and ended closed, and the box was pushed 0.24 m across the table. 403 attempt 2 ended open at 1.310 rad and failed only the base limit (peak 0.3335 rad, final yaw -0.324 rad, final tilt 0.001 rad).
- The author of the corrections did not read the raw traces, model responses or rendered frames of those attempts.
- The lead session read the report and the review, and set these corrections from them. Anything further it read is not known to this note.
- The author of the original contracts and report wrote those per-trial numbers from the raw traces, and inspected the attempt 2 contact sheets.

**Consequence for reading attempt 3.** It is not a blind repeat. The prompt changed after two of the failure modes were known: the task now says the lid can fall under gravity, and it now names the check that 403 attempt 2 failed. No plan or winning action sequence was added. Attempts 1 and 2 ran on the old text, so they are not comparable with attempt 3 as repeats of the same prompt.

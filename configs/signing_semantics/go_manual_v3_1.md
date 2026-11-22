# GO-MANUAL-FORWARD-3.1 — scoped robot lexical manual form

This criterion operationalizes the **bilateral, single, general forward GO manual variant** documented by Lifeprint. It does not certify ASL fluency, grammar, source persona, all directional/slang GO variants, or benchmark-wide linguistic validity. Scoped lexical task success and benchmark acceptance are separate outputs. No owner waiver is used.

Independent basis: the cached primary GO page, its three teaching photographs, and primary video `ZEyH-t5ALCs` (3.003 seconds, 30000/1001 fps). The page describes a single quick forward index-tip arc, distinguishes doubled ATTEND, and distinguishes rolling Signed English. The video was actually viewed at 10fps: preparation about 0.7–0.95s, upright ready pose about 0.95–1.35s, main forward/down stroke about 1.35–1.65s, hold to about 2.2s, then recovery. Annotation uncertainty is at least 0.1s, with only one independent demonstrator. Static middle images show some bilateral offset; exact synchrony is not demanded. WLASL query303 is a different SignSchool recording (`sources/independence.json`); no query trajectories are used.

No additional mandatory mouth/face cue is specified for this isolated lexical definition. The page explicitly cautions against universally requiring mouthing. This does not imply that nonmanual cues are irrelevant to ASL generally.

Every listed term is required with AND:

| Manual term | Measured implementation |
|---|---|
| Both index fingers extended | Each measured PP→MP→DP→tip chain curvature ≤25° |
| Other three fingers folded toward palm | Each curvature ≥60° AND distal tip projection ≤0.5 measured hand spans relative to its PP |
| Thumb flexed and opposed across curled fingers | All thumb links measured; tip within central radial/distal/palmar region, near middle/ring bone segments ≤0.35 span, distal thumb points ulnarly, curvature ≥30°. Curvature alone cannot pass. |
| Upright ready pose, palms forward | Both index up components ≥0.8 and palm forward ≥0.5, with six stable 30fps frames and ≤0.02 shoulder-width movement |
| Forward/down nonzero curved path | Forward displacement ≥0.15 shoulder widths, downward ≥0.1, chord sagitta ≥0.025; lateral range ≤0.5 forward displacement |
| Single orientation stroke | For each hand count exactly one UP→FORWARD, no FORWARD→UP; independent index and palm reverse angles ≤20° |
| Correct final orientation | Index forward ≥0.85, absolute up ≤0.5, palm up ≤−0.5 |
| Short stroke, final hold | 0.2–1.25 seconds measured motion, ≥3 final 30fps intervals of hold |
| Bilateral coordination | Onsets within0.15s, endpoints within0.2s, positive displacement ratio ≤2 |
| Maintain shape | At least95% of the complete lexical interval and motion samples; no selecting a convenient best subinterval |

Thresholds are engineering definitions for this declared robot task, not population-derived human recognition tolerances. Existing25°/60° and0.15-width thresholds were retained. The robot timing allowance is deliberately slower than the primary human stroke: its1.25s maximum accommodates the declared1.8rad/s wrist limit and cubic target interpolation. Body speed remains0.8rad/s, fingers1.8rad/s; model budget remains2 decisions,12 actions,20 simulation seconds. These values were set before any model trial. No changes weaken a failed model criterion.

Segmentation is deterministic. Find the first bilateral stable ready pose; include all subsequently re-formed sign shapes through the last bilateral full shape. Movement is the first-to-last measured moving frame, not action text or declared phase names. Orientation counting additionally scans every formed-hand frame before that endpoint, including any pre-ready stroke. UP and FORWARD cones are disjoint; two consecutive frames confirm a transition. The20° reverse-angle limit is below a complete cone-to-cone return and above small numerical/noisy pose changes. It is independent of world-space fingertip translation.

The coordinator supplied a feature-level counterexample with two complete orientation strokes while forward arm translation canceled backward tip movement. v3.0.1 incorrectly returned PASS. That exact false-PASS evidence is retained; v3.1 rejects it, and tests cover the exact example, noisy single arcs, boundary flicker, and pre-ready repeated strokes. Existing physical traces are posthoc rescored under the correction. A fresh scripted arm-motion/orientation-repeat control measures two UP→FORWARD transitions and one return-up per hand, and fails. Its global tip motion is not perfectly compensation-monotonic; the exact isolated compensation attack is the retained CPU counterexample, not falsely called a physical reproduction.

Thumb calibration uses measured geometry, not commanded flexion. The original final abduction-minus calibration pose has thumb curvature but tip-to-folded-bone distance about0.404 spans and is rejected; it is not called a positive. The separate positive uses a physically folded/opposed pose with distance about0.125 spans, plus all other spatial predicates. Independent left/right close views are required because an oblique view can make one thumb appear upright or occluded.

Physical gates are unchanged: positive joint delta≥0.1rad, tracking error≤0.2rad, no-op drift≤0.03rad. Real confusion controls include open thumb, open fingers, wrong palm, backward, slow and repeated motions. Scripted positives prove observation/actuation/checker behavior only; the independent source establishes the definition. Fixed pelvis, disabled gravity/self-collision and authored wrist mounts are disclosed. Surface contact, human recognizability, source environment and source persona are not inferred.

`semantic_contract_v3.json` contains exact thresholds, source/calibration hashes, checker/driver hashes and budgets. The prospective runner rejects changed bindings or a missing validated control gate. New model trials must use a fresh directory and the frozen contract. Failed trials remain preserved and cannot be retroactively relabeled after a criterion revision.

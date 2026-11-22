# Task 21: Pharmacy Picking Up Medication

Imported from RoboBench’s Task 14: Morning Medication Preparation. The catalogue instruction is “Prepare the medication for me.”; the imported configuration retains “Get my morning medications ready.”. Use `--task medication` or `--task 21`. Source shared helpers are bundled in `robobench_support/` so this package preserves its original scoring and scene-building behavior.

This implementation was integrated from `Zongtan/task_20_21fork` (commit `8d52f977`) and remains **work in progress**. It uses a home counter, an explicit morning schedule and a swallowing preference; the source design describes a pharmacy and disease information inferred from prior context. Those original inference requirements and learned policy success are not validated here. Historical reports and render manifests refer to the pre-migration implementation; updating paths and the former configuration ID 14 to 21 is not a simulator rerun.

![Initial scene, offline render of the delivered USD](previews/offline_initial.png)

[Initial and User A/B example outcomes — offline renders](previews/offline_persona_comparison.png)

Both users receive the same instruction, **“Get my morning medications ready.”**, and the same initial USD scene: a home kitchen counter with a medication caddy holding four amber bottles (red, blue, green and yellow caps), an empty serving tray, and a glass of water and an applesauce cup at the back. Only the persona supplied to the task adapter changes.

- **User A** takes the red-cap and blue-cap bottles in the morning and the green-cap bottle in the evening; the yellow-cap bottle is not on A's schedule. A swallows tablets with water.
- **User B** takes the green-cap and yellow-cap bottles in the morning and the red-cap bottle in the evening. After a swallowing assessment, B takes tablets with a spoonful of applesauce instead of thin liquids.

The correct tray therefore depends on the user's schedule (right patient, right drug, right time) and on how that user takes tablets. Medication names are deliberately fictional colour codes; no drug or dose information is modelled.

Open the common initial scene with `bash open_task.sh --task medication` from the repository root. Add `--scene A` or `--scene B` to view directly authored reference layouts. The four USD layers are `scenes/medication_prep.usda`, `scenes/medication_prep_g1.usda`, `scenes/goal_A.usda` and `scenes/goal_B.usda`. Keep the repository together so the shared task code and relative robot assets resolve.

Run physics with `bash run_task.sh --task medication --persona B --mode simulate --steps 240 --headless --report /tmp/medication_prep.json`. A controller module in this folder can be supplied with `--policy module:factory`; `step(observation, dt)` receives simulator ground-truth object poses, the persona and robot joint states, and returns named joint targets in radians. The G1 has 43 revolute joints, three-finger hands and a fixed pelvis by default. No trained grasp, motion-planning or task-solving policy is bundled.

## Success criteria

`task_logic.py` scores the resulting object poses (the runtime score also requires low velocities). Every object must stay upright and separate from the others.

- Each morning bottle, and the user's swallowing vehicle (water or applesauce), must rest on the serving-tray floor inside its rim.
- Every other bottle must remain in the caddy.
- The unused cup must stay in the storage strip at the back of the counter (y ≥ 0.13 m).

A wrong bottle on the tray fails the task even when the right bottles are also there. Surfaces are matched within 6 mm. The regions are defined once in `config/task.json` → `layout` and are shared by the scene builder and the evaluator.

`config/personas.json` holds, per user, a `profile` (the full morning/evening schedule in free text), structured `preferences` used for scoring, and a short `preference_text`. For a reasoning-first protocol, have your policy wrapper remove `preferences` and `preference_text` from `observation["persona"]`; the policy must then pick the morning subset and the vehicle from `profile`. Scoring is unchanged.

## What the personas encode

- The traditional rights of medication administration include right patient, right drug and right time ([StatPearls, NCBI Bookshelf](https://ncbi.nlm.nih.gov/books/NBK560654/)). Here they correspond to the user's own schedule, the bottle identity and the morning subset.
- Speech-language pathology handouts suggest swallowing a tablet in a spoonful of applesauce when pills are hard to swallow ([University of Mississippi Medical Center](https://umc.edu/Healthcare/ENT/Patient-Handouts/Adult/Speech-Language-Pathology/Swallowing/Pill-Tips.html)). B's profile records that this was advised for B.

The personas are illustrative benchmark cases, not clinical guidance.

## Validation, previews and limits

`validate.py` runs the shared offline checks: USD composition, units, physics metadata, 43 G1 joints, fixed base, both personas' pass/fail matrix, invalid and lifted states, a wrong-medication mutation and vendor hashes. It also runs the medical-suite checks:

- config footprints match the authored collision geometry;
- every object in the initial and reference layouts rests on a static surface without penetrating furniture or other objects;
- the G1's authored zero-joint pose clears the furniture;
- the wrong-medication mutation fails on the medication itself rather than on a collision;
- each persona's tray holds only bottles plus one vehicle.

Results are in `validation_report.json`. The upstream `scripts/settle_check_mujoco.py` additionally settled the layouts in MuJoCo; see `validation/medical_mujoco_settle_report.json`. That source tool is not bundled in this checkout, and the recorded result is not a PhysX test.

`previews/offline_*.png` are offline Blender Cycles renders of the delivered USD layers made with the upstream `scripts/render_offline_previews.py`; `previews/offline_render_manifest.json` records scene and image hashes. That source rendering script is not bundled in this checkout. These images are **not** Isaac Sim captures. On a machine with Isaac Sim 6.0 and an RTX GPU, `bash scripts/isaac_python.sh scripts/render_isaac_previews.py --task medication` can create new `isaac_*.png` captures; that command has not been rerun as part of the import.

Bottles, cups and trays are simplified rigid collision models. Caps are fixed, tablets, liquid and applesauce are not simulated, and labels and the schedule sheet are visual only. Robot RGB/depth, IMU, tactile and LiDAR policy streams are not configured. To regenerate the scene, run `build_scene.py` with Isaac Sim Python or `usd-core`, then `validate.py`. Robot USD assets are bundled under `assets/vendor/` with their original license and provenance; see `THIRD_PARTY_NOTICES.md`.

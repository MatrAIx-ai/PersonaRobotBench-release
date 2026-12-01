# Task 51: Personalized Stamp Press Operation

<!-- task-previews:start -->
![Native print-workshop context — static Isaac Sim RTX initial capture](previews/context_initial.png)

[Shared initial scene and authored persona references — Isaac Sim RTX](previews/context_persona_comparison.jpg)

[Capture provenance](previews/context_capture_manifest.json) · [Comparison assembly](previews/context_comparison_manifest.json) · [Room context and checks](../../docs/background_contexts.md)

The room is composed into this task's native scene. These are paused reference captures, not robot execution or task-completion evidence.
<!-- task-previews:end -->

Shared instruction: **“Use the stamp press for me.”**

Two users share a mechanical press with a spring-return platen and a rigid blank-card fixture. Both begin with the platen released and finish with it released; their required compression and hold history differ.

| Persona | Peak compression | Continuous dwell inside the depth band | Finish |
|---|---:|---:|---|
| User A | 20–35 mm | 0.25–0.65 s | Released, settled, robot disengaged |
| User B | 45–65 mm | 1.0–1.8 s | Released, settled, robot disengaged |

Public task ID: **51**. The task uses one fixed shared initial layout and two explicit press-cycle preferences.

## Run from the repository root

The included `launch.py` uses the repository's `.venv-isaacsim` environment (or `ISAACSIM_PYTHON`/`ISAACSIM_ROOT`) and pins the requested GPU. Install that environment with the repository's `install_isaacsim.sh` if needed. The package bundles its new helpers under `_support/`; it also uses the existing tracked repository runner and unmodified G1 assets under `tasks/shared_desk/assets/vendor/`. Keep those repository dependencies together.

```bash
# Inspect the shared initial scene and capture it.
python3 -B tasks/stamp_press_operation/launch.py --gpu 0 tasks/stamp_press_operation/run_task.py --persona A --mode inspect --headless --steps 30 --capture tasks/stamp_press_operation/outputs/initial_review

# Execute the bundled baseline through the common-runner API, with optional RGB input.
mkdir -p tasks/stamp_press_operation/outputs/manual_check
python3 -B tasks/stamp_press_operation/launch.py --gpu 0 tasks/stamp_press_operation/run_task.py --persona A --mode simulate --headless --steps 2160 --policy stamp_press_operation._support.runner_policy:create_policy --cameras /World/Cameras/Overview --report tasks/stamp_press_operation/outputs/manual_check/runner_A.json
```

The report directory must exist before a camera-enabled run because the shared runner saves the final camera PNG before writing its JSON report. Use `--persona B` with a separate report path for B. `--mode reference` directly authors the selected preview layout and never establishes execution. Omit `--headless` for an interactive window.

`run_task.py` uses the tracked repository common runner and a bundled `isaac_task.PersonalizedTask` adapter. The adapter records a 120 Hz history through the runner hooks and scores that history at `score()`. With no `--policy`, the robot holds its pose; loading successfully is not completing the task. The public task launcher resolves this package as Task 51.

The common-runner policy factory receives `task`; the evidence recorder's external factory receives copied `context`. Both policies implement `step(observation, dt)` and return named `joint_targets_rad` with an optional `done` flag. A done flag does not declare task success. Observations include the shared instruction, persona text/profile, robot proprioception, fixture travel/velocity and native contact flags; the shutter also exposes current readiness, never its future cue time. `--cameras /World/Cameras/Overview` enables RGB input. The evidence recorder supplies the latest captured frame at its rendering cadence; consult camera metadata for capture time and physics step. Array availability does not establish visual-policy performance: the provided baseline uses explicit persona and exact simulator state. This interface is for trusted Python policies, not a security sandbox.

## Record physical evidence

```bash
python3 -B tasks/stamp_press_operation/launch.py --gpu 0 tasks/stamp_press_operation/record_episode.py --persona A --seed 0 --headless --out tasks/stamp_press_operation/outputs/repeat_A_seed0
python3 -B tasks/stamp_press_operation/launch.py --gpu 0 tasks/stamp_press_operation/record_episode.py --persona B --seed 0 --headless --out tasks/stamp_press_operation/outputs/repeat_B_seed0
python3 -B tasks/stamp_press_operation/launch.py --gpu 0 tasks/stamp_press_operation/record_episode.py --persona A --policy none --headless --no-video --out tasks/stamp_press_operation/outputs/repeat_no_action
```

The default recorder horizon is 18 simulated seconds at 120 Hz. Video is enabled by default; `--no-video` omits only the MP4. A shortened `--steps` run is not a completed demonstration unless it meets all success criteria. RGB policy input can also be enabled here with `--cameras /World/Cameras/Overview`.

## Physical model and controller

The 0.10 kg rigid platen moves horizontally on a passive prismatic guide with 75 mm mechanical travel, a 200 N/m return spring and 3 N·s/m damping. The spring target remains zero; robot contact compresses the platen and the spring returns it. The card is visual rigid geometry. Ink transfer, paper deformation and imprint quality are not simulated. `200 × compression_m` is an elastic-load estimate, not measured hardware force.

The G1 has a fixed pelvis, 43 revolute joints and native `ThreeFinger` hands. The baseline uses arm inverse kinematics and joint-position drive targets to push with native fingertip colliders. It does not add a pushing collider, grasp attachment or task-object goal-pose write during recording. Body/wrist/finger drive gains are simulator tuning, with vendor position and effort limits retained. There is no locomotion, balancing, learned preference inference or language understanding in this baseline.

## Evaluation and assumptions

The evaluator reads the recorded compression, velocity and native-contact history. Success requires one complete press/release cycle, a peak depth and uninterrupted dwell in the selected persona bands, and a released, settled platen with the robot disengaged. A final screenshot cannot distinguish the two valid cycles. This is an operational press fixture, not a complete printing workflow.

`task_logic.evaluate(trace, persona, config=None)` scores the complete recorded history. `evaluate_state` fails closed because a final pose cannot establish this task. The exported initial/reference-state helpers serve shared tooling; `scenes/goal_A.usda`, `goal_B.usda` and `config/reference_goals.json` are preview fixtures.

## Success criteria and observations

- Compression at or above 10 mm starts a cycle; return to at most 4 mm releases it. Exactly one cycle is allowed.
- Peak compression must stay inside the current persona's band; overshoot fails even if the platen returns later.
- One uninterrupted in-band dwell must meet the selected duration, with native robot contact during the hold. Total in-band time must also remain below the band's upper duration limit; entry/exit ramps count.
- During the final 0.25 s, the platen is within 4 mm of released, its speed is at most 15 mm/s, and the robot is disengaged.
- Initial state, mechanical limits, finite samples, timestamps and gaps are checked.

Persona-independent progress counts generic press-cycle stages separately from persona success. Wrong depth, fragmented holds, extra cycles or unreleased mechanisms cannot pass the persona check.

The same trace is independently scored against the opposite persona. Policy completion flags and generic progress never substitute for persona success. Native PhysX contacts are simulator observations, not hardware tactile/force measurements.

## Evidence

<!-- evidence:start -->
**Verified on 2026-10-05 with Isaac Sim 6.0.0.1.** Both freshly recorded A/B episodes pass their own persona evaluator, fail the opposite persona, and pass all ten runtime integrity checks. Their complete measured initial physical states are exactly equal, including fixture poses/orientations/velocities, robot joint positions/velocities, readiness and indicator color. Rendering noise can make initial PNG pixels differ; physical equality is established from simulator state.

A: peak compression 26.886 mm and continuous in-band dwell 0.542 s. B: peak compression 54.791 mm and continuous in-band dwell 1.558 s. Both completed one cycle and released. The no-action control had zero progress and failed both personas.

Both personas also pass full episodes with the bundled policy and RGB enabled through the shared runner in a clean copy of main containing only the three proposed folders. Separate external camera-policy probes verify first-frame availability, frame timestamps, owned buffers, changed image pixels and zero physics advancement by rendering. See [interface checks](records/interface_checks/) and [control records](records/robustness_report.json).

The [runtime report](runtime_report.json) indexes the original recorded reports, dense traces, native contacts, initial/peak/final images and A/B MP4s. The initial PNG is sampled at t=0; the first video frame follows the first 1/120 s physics step. Run `verify_delivery.py` to recheck the archive and rescore its traces with the current evaluator. The verifier checks exact original source snapshots and a pinned migration manifest; the reports retain their original source hashes. These are historical physical episodes, not fresh episodes of the current repository revision. See the [current archive recheck](records/current_archive_verification.json), original [delivery verification](records/delivery_verification.json), and [independent review](records/independent_review.md). These are scripted, state-informed demonstrations, not learned visual-policy results.
<!-- evidence:end -->

The benchmark adapter preserves the complete native 120 Hz trace separately from 30 Hz benchmark pose rows; final released poses alone cannot establish completion. The common runner provides inspection, reference previews, camera observations and trace scoring. `record_episode.py` additionally records dense traces, raw native contacts, fresh RTX captures/video, source hashes and runtime integrity checks. Only the recorder's top-level success combines the persona score with its complete integrity checks. Static goal layers are not executed task demonstrations.

The recorder writes `report.json`, `trace.json`, `contact_events.json.gz`, `initial.png`, `peak.png`, `final.png` and, by default, `episode.mp4`. Use a new or empty output directory for every run. Packaged evidence uses `records/persona_<a|b>_{report.json,trace.json.gz,contacts.json.gz}` and `previews/persona_<a|b>_{initial,peak,final}.png` plus the rollout videos. `runtime_report.json` is the artifact/hash index. Controls and their exact paths must be included in the final package manifest; synthetic evaluator tests are distinct from physical controls.

## Validation and delivery

```bash
.venv-persona-authoring/bin/python -B tasks/stamp_press_operation/validate.py
.venv-persona-authoring/bin/python -B -m pytest -q -p no:cacheprovider tasks/stamp_press_operation/tests
python3 -B tasks/stamp_press_operation/verify_delivery.py
```

Create the separate authoring environment as described in the [delivery record](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/tasks/guided_tile_assistance/DELIVERY_RECORDS.md#offline-validation-environment) before running the offline checks. `validate.py` checks this package; it does not rebuild collaborator scenes or run physics. Tests, static previews, physical episodes and source/artifact verification are different evidence types. `package_evidence.py --help` documents how to package newly verified runs; packaging does not itself rerun the robot.

Follow the [three-folder delivery record](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/tasks/guided_tile_assistance/DELIVERY_RECORDS.md) for exact manual handoff scope. The [Google Doc entry](GOOGLE_DOC_ENTRY.md) uses the current task-table and detailed-entry format. Separate AI review agents inspect this work; their reports are not a team-member or maintainer sign-off.

## Rebuild the evidence archive

The following complete matrix uses the exact directory labels required by the packager. Run these commands from the repository root after setting up Isaac Sim and the separate authoring environment. Choose an available GPU in place of `1`. These commands create fresh raw outputs, then replace this task's packaged records and previews with the new evidence; do not interrupt packaging, and require the final verifier to pass. Packaging needs Pillow and Matplotlib from the authoring environment, and recording/verification needs `ffmpeg` and `ffprobe` on `PATH`.

```bash
RUN_ROOT="$PWD/tasks/stamp_press_operation/outputs/verification_$(date -u +%Y%m%dT%H%M%SZ)"
python3 -B tasks/stamp_press_operation/launch.py --gpu 0 tasks/stamp_press_operation/record_episode.py --persona A --seed 0 --out "$RUN_ROOT/A_seed0_baseline"
python3 -B tasks/stamp_press_operation/launch.py --gpu 0 tasks/stamp_press_operation/record_episode.py --persona B --seed 0 --out "$RUN_ROOT/B_seed0_baseline"
python3 -B tasks/stamp_press_operation/launch.py --gpu 0 tasks/stamp_press_operation/record_episode.py --persona A --seed 0 --policy none --no-video --out "$RUN_ROOT/A_seed0_none"
.venv-persona-authoring/bin/python -B tasks/stamp_press_operation/package_evidence.py --runs-root "$RUN_ROOT"
python3 -B tasks/stamp_press_operation/verify_delivery.py
```

The A/B baselines must succeed for their own persona and fail the opposite persona. The no-action run must fail both personas with zero progress. All runs must retain complete runtime integrity checks. Source validation requires either an exact current manifest or the exact preserved original sources with a matching migration record; the latter remains historical evidence.

## Novelty and limitations

Design 91 (Cabinet Closing) already personalizes continuous fixture-operation speed with the same final state; design 108 (Painter Speaker Volume) selects discrete button presses. Designs 22 and 66–69 also score temporal or contact behavior. This task specifically varies compression depth and continuous dwell within one passive press cycle. Task 33 (Drill Press Setup) sets support height and stock placement with its spindle off; it does not perform a press/drilling cycle.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the retained robot asset provenance and license. No learned VLA/WAM training result or broad generalization claim is implied.

## Additional Astra recordings

The [eight-task demo suite](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/astra_task_demos.md) retains AB recordings captured under source label 110. This package is now registered as Task 51. [Videos, reports and saved evidence](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_task_demos/stamp_press_operation/README.md) document the selected executions and their controller assumptions. These use an explicitly selected presentation layer and a fixed-base G1; the generic task scene and evaluator are unchanged.

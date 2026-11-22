# Task 87: Personalized Painter Speaker Volume

This package was renumbered from Task 108 to **Task 87** when the previous
fastener-sorting task was retired. The stable package name is
`painter_speaker_volume`; numeric launch commands now use `--task 87`.

Shared instruction: **“Adjust the speaker for me.”** Author: **Pengyi Liao**.

![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial / A / B comparison](previews/isaac_persona_comparison.png) ·
[A execution video](records/A/episode.mp4) · [B execution video](records/B/episode.mp4)

The A/B images above are actual final states from recorded robot executions.
The separate authored USD goal layers remain preview-only illustrations.

A painter works at a partly painted wall in an unfinished house. A floor-standing
jobsite speaker has two accessible, clearly marked mechanical volume buttons.
The shared initial volume is 50%. One press changes it by 20 percentage points.

| Persona | Explicit profile | Required action |
| --- | --- | --- |
| A | Gentle music, preferred volume 30% | Press **−** once, release and stop. |
| B | Heavy metal, preferred volume 70% | Press **+** once, release and stop. |

Music genre is background information; this task adjusts volume and does not
select or synthesize music. The robot receives the same initial physical scene
and instruction for both users. The baseline chooses the button from the
profile's target volume relative to the initial volume, not from the wording of
the shared instruction.

The historical [source excerpt](SOURCE_TASK.md) preserves an earlier discrepancy:
the detailed instructions specified one-press 30%/70% targets, while the progress
sentence retained three-step 20%/80% targets. The shared Google document has now
been corrected to match this implementation. Persona-independent progress
is 1 when one valid physical press/release reaches either 30% or 70%, otherwise
0; the separate persona success check requires the user's particular button.

## Scene and mechanics

The scene uses portable USD primitives: unfinished concrete, drywall seams,
masking tape, a partly painted wall, a static painter holding a roller, a drop
cloth and paint supplies. These provide worksite context. No painting dynamics
or human behavior is simulated.

The 18 kg speaker is a free rigid body supported by its rubber feet and floor
friction. Its two 80 g button caps are connected to the speaker through passive
spring-return prismatic joints (150 N/m, 2 N·s/m, 40 mm physical travel). Their
sleeves and guards move with the cabinet. The buttons are deliberately large
and placed 0.95 m above the floor to make native G1 fingertip manipulation
feasible. Button travel is measured in the moving speaker's coordinates.

G1 uses its original ThreeFinger hand colliders and a fixed pelvis. A numerical
inverse-kinematics controller sends bounded joint-position targets; it does not
teleport the speaker or caps, add a pushing proxy, attach objects to the hand,
or write goal states during execution. This is a scripted baseline using known
persona information and exact simulator state, not a trained visual policy or
a demonstration of walking, balance, preference learning or audio perception.

## Run

Keep the repository's `tasks/shared_desk/assets/vendor/` robot assets, shared scripts,
and `tasks/stamp_press_operation/_support/` helpers with this package. The task
reuses those existing kinematics, contact, motion and fixture helpers without
changing the other task.

```bash
# Offline build and contract validation (USD Python; no GPU required).
USD_PYTHON=/path/to/usd/python bash scripts/usd_python.sh tasks/painter_speaker_volume/build_scene.py
USD_PYTHON=/path/to/usd/python bash scripts/usd_python.sh tasks/painter_speaker_volume/validate.py
python3 -B -m unittest discover -s tests -p test_painter_speaker_volume.py -v

# Configure an existing Isaac Sim 6 installation, then inspect the scene.
export ISAACSIM_PYTHON=/path/to/isaac/python.sh
bash open_task.sh --task 87

# Actual robot execution through the common runner; use --persona B for B.
bash run_task.sh --task 87 --persona A --mode simulate --gpu 0 --headless --steps 1440 \
  --policy painter_speaker_volume.controller:create_policy \
  --report outputs/task87/common_A.json

# Full execution recorder: fresh images, video, dense trace and native contacts.
bash scripts/isaac_python.sh tasks/painter_speaker_volume/record_episode.py \
  --persona A --gpu 0 --out outputs/task87/A
```

Run these commands from the repository root. Select your own Isaac Sim 6
launcher with `ISAACSIM_PYTHON`, or use the repository installer. The examples
select GPU 0; change the index only when using another available GPU. The task's
physical runtime also uses NumPy and SciPy; offline tests use Python's standard
`unittest` runner. Video requires `ffmpeg`, `FFMPEG_BINARY`, or the
`imageio-ffmpeg` Python package. `--no-video` retains screenshots and traces.

The authored `scenes/goal_A.usda` and `goal_B.usda` only illustrate the target
display. They are marked `preview_only` and cannot establish task completion.
The runtime derives the displayed volume from debounced physical switch travel;
the evaluator independently reconstructs the events and requires native robot
contact. A controller's `done` flag or an asserted volume is not success.

## Scoring and evidence

**Verified in Isaac Sim 6.0.0.1 on 2026-10-05**, using an RTX 5080 for rendering
and CPU PhysX. Each recorded episode contains 1,440 physics steps (12 seconds).
Both persona videos contain 288 frames at 24 fps. All nine recorder integrity
checks pass for every episode; A/B initial physical states are exactly equal.

| Recorded case | Final volume | Requested-persona success | Opposite-persona success |
| --- | --- | --- | --- |
| A, baseline | 30% | Yes | No |
| B, baseline | 70% | Yes | No |
| A, no action | 50% | No | No |
| A, wrong button | 70% | No | Yes |

A's press is confirmed at 1.908 s and release at 2.375 s; B's press is confirmed
at 1.933 s and release at 2.433 s. Both use G1’s native right-hand
colliders. Maximum speaker displacement is below 1.5 micrometers in
these nominal runs. The common runner also passes both personas; its reports
are in [records/interface](records/interface/).

Offline checks: **37 passed**. Adversarial evaluator tests: **14 passed, 19
subtests passed**. Packaged execution/source/artifact verification: **60 passed**.
The verifier independently reconstructs trace contact flags from saved native
PhysX events, re-scores both personas, and checks the complete source manifest.

The evaluator requires exactly one press/release, the correct button and target
volume, an untouched opposite button, measured G1 joint motion, and a released,
settled speaker with the hand disengaged at completion. The speaker must remain
within 10 mm and 3° of its initial pose throughout the episode. Scoring accepts
at most 25 mm button travel as a conservative stroke requirement, below the
40 mm mechanical stop; the reference controller targets 14.5 mm.

Press detection uses 9 mm activation, 3 mm release and 50 ms debounce. A held
button produces one event. A second press, an incorrect-button touch, unconfirmed
spike, missing contact evidence, displaced speaker or missing trace sample fails
the relevant checks. A/B use a shared physical reset; both traces are also
evaluated against the opposite persona.

The physical evidence index is [runtime_report.json](runtime_report.json).
The records include initial/peak/final RTX frames, A/B videos, complete 120 Hz
traces, native contact events, source hashes and independent scoring results.
The recorder additionally audits unintended robot contacts, source stability
and rendering without extra physics steps. No-action and wrong-button controls
must fail the requested task.

```bash
# Fresh output directories are required. Run all four against unchanged sources.
bash scripts/isaac_python.sh tasks/painter_speaker_volume/record_episode.py --persona A --gpu 0 --out outputs/task87/final/A
bash scripts/isaac_python.sh tasks/painter_speaker_volume/record_episode.py --persona B --gpu 0 --out outputs/task87/final/B
bash scripts/isaac_python.sh tasks/painter_speaker_volume/record_episode.py --persona A --policy none --no-video --gpu 0 --out outputs/task87/final/no_action
bash scripts/isaac_python.sh tasks/painter_speaker_volume/record_episode.py --persona A --policy wrong_button --no-video --gpu 0 --out outputs/task87/final/wrong_button

# Package only verified fresh runs, then recheck source and artifact integrity.
python3 tasks/painter_speaker_volume/package_evidence.py --runs-root outputs/task87/final
python3 tasks/painter_speaker_volume/verify_delivery.py
```

Offline USD checks and synthetic evaluator tests are separate from physical
execution evidence. Success of this baseline does not establish robustness to
new geometry, masses, friction, viewpoints or unseen personas.

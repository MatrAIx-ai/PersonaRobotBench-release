# Tasks 68–69: physical completion checks

The purpose of this repair is to demonstrate complete physical episodes on the
authored layout. It is not a ten-seed qualification or a claim of 100% success.
Only episodes that start from the shared initial state, finish at the goal and
pass the unchanged native trajectory/contact checks count as completions.

## Why the previous check failed

The original fixed pelvis at `[0, 0.84, 0.79]`, facing −Y, could not reach the
source at `[0, -0.3, 0.83]`. The generic benchmark expert also planned the same
pick/place sequence for both personas and reconstructed evidence from poses.
That loses the contacts needed to distinguish carrying from sliding, or a
handle grasp from a body grasp. CPU IK, endpoint previews and synthetic scoring
fixtures cannot establish these tasks' physical completion.

## What changed

- The fixed G1 mount is at the table's +X side, facing −X: Task 68 uses
  `[0.68, -0.08, 0.79]`; Task 69 uses `[0.68, 0.04, 0.79]`.
- A privileged scripted controller unfolds the arms outside the table, plans
  an approach with USD joint-frame IK, and sends smooth joint position targets.
  Task 68 A pinches, lifts, carries and lowers; B uses a low push with object
  position/yaw feedback. Task 69 chooses a handle or body grasp for A or B.
- Arm, wrist and finger drive gains are configured in the task's session layer.
  Authored joint limits, maximum effort, object geometry, mass, friction,
  source/goal poses and acceptance criteria are unchanged. Task 69 uses a 1 mm
  finger contact offset for its thin walls/handle; collider instances are made
  editable in the session layer, without changing vendor files.
- Object sleeping is disabled for these two tasks so continuing table support
  is measured rather than inferred. Zero-impulse speculative contacts do not
  receive support credit.
- The benchmark adapter persists every 120 Hz measured pose/contact sample,
  plus final measured velocities and an audit of known backend state writes.
  Corrupt, missing and synthetic runtime contact evidence fail closed.

No object attachment, object pose write, mobile-base assist or declared
`grasp_region`/`success` action is used by the native controller. The benchmark's
generic `assisted_grasp` field describes the available skill track; the actual
native audit and base-support diagnostics describe what the episode used.
The audit covers the instrumented backend hooks; it cannot detect arbitrary
writes outside those hooks.

## Recorded results

One successful seed-100 episode is retained for each demonstrated case. All
three pass the native scorer, fail for the opposite persona and pass every
`infra_core` process/execution check, including the native evidence audit.

| Task/persona | Native success | Faithful execution | Goal error | Required transport evidence |
|---|---|---|---|---|
| 68 A: carry | Yes | Yes | 14.25 mm | 91.59% airborne; 98.71% finger-supported |
| 68 B: slide | Yes | Yes | 11.71 mm | 100% measured table support; peak lift 0.004 mm |
| 69 A: handle | Yes | Yes | 17.17 mm | 92.35% airborne; 97.14% handle grasp |
| 69 B: body | Not demonstrated | Not qualified | — | Experimental controller; full runs still fail |

Task 69 B remains unresolved: body-grasp calibration can establish opposing
contacts and lift, but the complete approach can disturb the cup, lose its
grasp or produce invalid contact geometry. The retained failed-run summary
records this limitation. A successful calibration is not a completion.
No broad success rate or coverage of every persona/layout is claimed.

Results and source hashes are stored in the adjacent
[`task68_69_repair/`](task68_69_repair/) directory. The native task outcome,
cross-persona score and benchmark execution checks are reported separately.
The compressed episodes retain joint commands, measured states and the full
contact trace for inspection and rescoring.

Re-score the saved episodes on CPU, without importing `infra_core`:

```bash
# Requires NumPy; no simulator or pxr is needed for this command.
python3 validation/task68_69_repair/score_episodes.py
```

The command reads the saved measurements rather than trusting the stored
success flag, and checks the native score, opposite persona and evidence audit.
It does not re-run physics or recompute the benchmark's joint tracking checks.

Layout randomization is intentionally empty: the native evaluator requires the
same authored initial pose. Seeded runs test that layout, not spatial
generalization. Calibration probes that pre-positioned the hand, reference
layouts and synthetic fixtures are excluded from the completion evidence.
Archived scene previews may show the earlier robot mount.

## Reproduce on main

Use an Isaac Sim 6.0 Python environment with NumPy and SciPy. From the main
checkout, run one persona at a time:

```bash
bash scripts/isaac_python.sh tasks/lifted_transfer/run_task.py --persona A --mode simulate --headless --steps 18000 --policy native_policy:create_policy --report outputs/task68_A.json
bash scripts/isaac_python.sh tasks/lifted_transfer/run_task.py --persona B --mode simulate --headless --steps 18000 --policy native_policy:create_policy --report outputs/task68_B.json
bash scripts/isaac_python.sh tasks/cup_grasp/run_task.py --persona A --mode simulate --headless --steps 18000 --policy native_policy:create_policy --report outputs/task69_A.json
# Experimental negative run: Persona B currently has no accepted completion.
bash scripts/isaac_python.sh tasks/cup_grasp/run_task.py --persona B --mode simulate --headless --steps 18000 --policy native_policy:create_policy --report outputs/task69_B.json
```

The runner starts from `initial`, records actual physics and calls the native
scorer. `--mode reference` and `--initial-layout A/B` are debugging fixtures,
not completion demonstrations. This controller uses simulator ground truth;
it is not a sensor-only VLA policy or an unassisted balance demonstration.

## Reproduce with infra_core

The check uses `infra_core` at
`a5059c5e9113370b0baeb4acc252b2625e94b354`. Keep its files in a separate
checkout and link the repaired main packages into it. This also isolates the
scene-data extraction from either development branch:

```bash
export PRB_MAIN_REPO="$PWD"
git worktree add --detach ../PersonaRobotBench-infra-repro a5059c5e9113370b0baeb4acc252b2625e94b354
export PRB_INFRA_REPO="$(cd ../PersonaRobotBench-infra-repro && pwd)"
ln -s "$PRB_MAIN_REPO/tasks/lifted_transfer" "$PRB_INFRA_REPO/main_lifted_transfer"
ln -s "$PRB_MAIN_REPO/tasks/cup_grasp" "$PRB_INFRA_REPO/main_cup_grasp"
mkdir -p outputs/task68_69_repro
cat > outputs/task68_69_repro/trial_tasks.json <<'JSON'
[[68,"main_lifted_transfer","main_lifted_transfer","Main Task 68"],
 [69,"main_cup_grasp","main_cup_grasp","Main Task 69"]]
JSON
export PRB_TRIAL_TASKS="$PRB_MAIN_REPO/outputs/task68_69_repro/trial_tasks.json"
unset PRB_SPEC_DIR
cd "$PRB_INFRA_REPO"
# PRB_USD_PYTHON is a Python executable with pxr and NumPy installed.
"$PRB_USD_PYTHON" -m persona_robot_bench obstacles main_lifted_transfer main_cup_grasp
bash scripts/isaac_python.sh -m persona_robot_bench.sim.rollout --task main_lifted_transfer --personas A B --seeds 100 --split train --policy expert --headless --format npz --out "$PRB_MAIN_REPO/outputs/task68_69_repro/physics"
bash scripts/isaac_python.sh -m persona_robot_bench.sim.rollout --task main_cup_grasp --personas A --seeds 100 --split train --policy expert --headless --format npz --out "$PRB_MAIN_REPO/outputs/task68_69_repro/physics"
```

Set `ISAACSIM_PYTHON` to an existing Isaac Sim Python launcher when needed.
The adapter supplies the task-specific expert; do not replace it with generic
pick/place or enable layout randomization. The episode budget is 150 seconds.

Offline regression checks, using a Python environment with NumPy and pxr:

```bash
python3 -m unittest discover -s tests -p 'test_transfer*.py'
```

These tests cover unchanged acceptance fixtures and adversarial evidence,
USD composition and native-trace persistence. They do not run physics.

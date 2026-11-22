# Task 20: Supply Rack Arrangement

Imported from `Zongtan/task_20_21fork` (commit `8d52f977`); its provisional configuration ID 17 is now 20. This package remains **work in progress**. The original design uses A for the wheelchair user and B for the standing user and asks to place one object; this implementation retains the branch's opposite A/B labels, five cartons and instruction below. Design alignment and successful manipulation remain unverified. Historical validation reports describe the pre-migration implementation, not a new simulator run after the path/ID update.

![Common initial scene and persona goal fixtures](previews/isaac_persona_comparison.png)

Validated in Isaac Sim 5.1 on Linux and returned to Windows; see
[validation scope and results](VALIDATION.md). Goal A passes only A, goal B passes
only B, and the common initial scene fails both identities.

**Manipulation attempt: not passed.** A subsequent 85-second joint-controlled
grasp probe achieved 0/5 lifts; full transport was not reached. See
[measured results and reachability limitations](MANIPULATION.md).

**Instruction, identical for every user:** “Put away my supplies.”

A hospital supply alcove with no people, a fixed-base Unitree G1, an open delivery
tote and five independent rigid cartons. The 0.90 × 0.45 m wire rack has shelf
surfaces at 0.35, 0.70, 1.05 and 1.45 m. The tote rim is at 0.85 m.
Cartons contain exam gloves, gauze pads, alcohol prep pads, adhesive tape and
specimen bags. They use generic labels, distinct colours, plausible packaging
dimensions and simplified box collision shapes; no manufacturer geometry is claimed.

| Identity | Scorer-only user description | Required shelf surface |
|---|---|---|
| A | Works standing | 1.05 m |
| B | Uses a manual wheelchair | 0.70 m |

The policy receives only `current_user: "A"` or `"B"` as user information, together
with the shared instruction, object poses/velocities and robot joint states.
No persona description, preference, target shelf, target coordinates or scorer
result is included in policy observations. Both identities use the same initial
USD and object state. `config/personas.json` and `reference_goals.json` are
scorer/debug assets. A policy factory receives only joint names and simulation
timestep, not the task adapter. This is an API information boundary, not a
security sandbox against a policy deliberately reading files from disk.

## Files and use

- `scenes/supply_rack_g1.usda`: common initial scene with fixed-base G1.
- `scenes/supply_rack.usda`: environment layer without robot.
- `scenes/goal_A.usda`, `goal_B.usda`: accepted example layouts, not executed demonstrations.
- `config/task.json`, `personas.json`, `reference_goals.json`, `robot.json`.
- `task_logic.py`: independent evaluator and public observation constructor.
- `run_task.py`: physical joint-policy runner, settling/contact checks and RGB capture.
- `build_scene.py`, `scene_utils.py`: reproducible USD construction.
- `validate.py`, `validation/`: adversarial/offline checks and physical fixture reports.
- `assets/vendor/`: unchanged local G1 assets with license and SHA-256 provenance.

Keep the whole task folder together. All USD layers and texture/robot references
are relative and self-contained. Open `supply_rack_g1.usda` in Isaac Sim, and select
`/World/Cameras/Overview`. Repository launchers also accept `--task supply` / `20`.

Using an Isaac Sim Python environment, from the repository root:

```bash
python tasks/supply_rack/run_task.py --headless --gpu 0 --build --initial-layout A --persona A --steps 600 --report tasks/supply_rack/validation/runtime_A.json
python tasks/supply_rack/run_task.py --headless --gpu 0 --initial-layout B --persona B --steps 600 --report tasks/supply_rack/validation/runtime_B.json
python tasks/supply_rack/run_task.py --headless --gpu 0 --steps 600 --report tasks/supply_rack/validation/runtime_initial.json
```

On Windows use the installed Isaac Sim `python.bat` in place of `python`.
For an external controller, add `--policy my_policy:create_policy`; the factory
returns an object with `step(observation, dt)` returning
`{"joint_targets_rad": {"joint_name": radians}, "done": false}`.
`done` stops policy calls while physics continues. Goal fixtures cannot be used
as a policy episode's initial layout. Default GPU index is 0; select another
explicitly on a shared server. No trained manipulation policy is supplied.

### Executed grasp diagnostic

`grasp_probe.py` adds a deterministic feedback controller that selects a hand by
position-only IK, reaches, closes fingers, attempts a 15 cm lift, releases, and
returns home for each observed box. It only emits joint targets: no object pose
writes, welds, suction attachments or goal-file access. It is a grasp diagnostic,
not a trained identity-conditioned transport policy. See `MANIPULATION.md` for
the measured outcome and limitations.

```bash
python tasks/supply_rack/reachability.py
python tasks/supply_rack/run_task.py --headless --gpu 0 --policy grasp_probe:create_policy --persona A --steps 10200 --report tasks/supply_rack/validation/grasp_probe_A.json
python tasks/supply_rack/summarize_manipulation.py
```

The audit needs USD, NumPy and SciPy (`requirements-manipulation.txt` in addition
to the preview dependencies). `config/robot_kinematics.json` is derived from the
delivered robot's joint frames, limits and collision geometry. Position-only IK
ignores obstacles and grasp orientation. Its residual is diagnostic, not a proof
of infeasibility; the separate triangle-inequality hand reach bound is conservative.
Policy runs now record actual hand/box contact force, object motion and joint/link
trajectories. These traces stay in the evaluator report, outside policy observations.

For USD-only builds/checks, install `requirements-preview.txt` in a separate Python
environment, then run `python tasks/supply_rack/build_scene.py` and
`python tasks/supply_rack/validate.py`. The evaluator itself uses only the standard library.

## Scoring

All five boxes must have their entire rotated bounding footprint inside the
usable shelf area (0.85 × 0.40 m), bottom within 8 mm of the identity's shelf,
upright within 5 degrees, clear of the shelf above, and separated horizontally
by at least 2 mm. Horizontal footprint separation also rejects stacking.
The outer rack dimensions include posts/frame; its usable area is smaller.
Any arrangement satisfying these predicates is accepted, not only the example.

Runtime additionally requires measured contact with the correct shelf, linear
speed below 0.015 m/s, angular speed below 0.1 rad/s and at least 0.5 seconds of
continuous quiet shelf contact. Contacts come from PhysX filter forces; wire
shelves have individual colliders, without an invisible solid support slab.
Each fixed shelf groups its wire/frame colliders in an immovable kinematic body
so that contact evidence can be attributed to a particular shelf.
Missing/invalid required evidence returns `NOT_EVALUATED` (`success: null`).
Geometry-only evaluation is explicitly labelled and cannot prove rest/contact.
Fixture passes are excluded from any claim of policy success.

## Sources and scope

- [CCOHS — MMH: Layouts for Storing](https://www.ccohs.ca/oshanswers/ergonomics/mmh/layoutstoring.html): recommends waist-height storage for heavy and frequently used materials.
- [US Access Board — ADA Standards, §308](https://www.access-board.gov/ada/#ada-308): unobstructed forward reach is 380–1220 mm (15–48 in); 1.45 m exceeds that upper bound.

Sources accessed 2026-10-03. The exact 1.05/0.70 m targets are prescribed
benchmark assumptions for these two synthetic individuals, not universal waist
heights or an ADA requirement. The ADA range alone does not select a unique
shelf: 1.05 m is also within that range. No accessibility compliance, clinical
recommendation, G1 reachability or completed manipulation is established by
these geometry and settling fixtures. The supplied 6.0-origin G1 assets retain
their original notices; the execution version is recorded in runtime reports.
Local non-instanceable overrides on the G1 reference preserve visible meshes in
Isaac Sim 5.1's Fabric renderer; vendor files remain byte-for-byte unchanged.

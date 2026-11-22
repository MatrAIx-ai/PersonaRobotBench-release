# Manipulation attempt: not passed

Executed on 2026-10-03 (America/New_York) on `cscidl01.cs.uga.edu`,
Isaac Sim 5.1.0.0 / RTX A5000 GPU 3 / CPU PhysX. The **unchanged common initial
USD** was used, with the pelvis fixed at (-0.22, -0.65, 0.79) m.

**Result: 0/5 successful lifts; full transport was not reached.** The final state
fails both A and B scorers. This is one physical episode with identity A, scored
against both identities, not two independent persona episodes or a success-rate
estimate. The grasp diagnostic does not use the identity label.

## What actually ran

`grasp_probe:create_policy` uses observed box positions and USD-derived robot
kinematics to choose a hand, approach, close its fingers, attempt a 15 cm lift,
release and return home. Both arms are considered in each IK solve; the left
arm was selected in all five cases. Each attempt lasts 16 simulated seconds,
followed by final settling: **10,200 physics steps at 1/120 s = 85 seconds**.
There were 9,605 policy calls. Only joint position targets were commanded;
no carton pose writes, object attachments, suction, or disabled collisions were
used. Reports contain all five completed attempts and measured hand/box forces.

This is a deterministic feedback grasp probe with ground-truth object poses,
not a learned visual policy or a complete persona-aware pick-and-place planner.
No target shelf or reference goal is passed to this controller. Because no
grasp/lift succeeded, placement trajectories were not executed or validated.

| Box | Best position-only audit IK residual | Maximum upward motion during entire episode | Stable lift |
|---|---:|---:|---|
| Exam gloves | 17.6 cm | <0.001 mm | No |
| Gauze pads | 2.2 cm | 1.79 mm | No |
| Alcohol prep pads | 26.9 cm | <0.001 mm | No |
| Adhesive tape | 17.7 cm | 0 mm | No |
| Specimen bags | 10.1 cm | <0.001 mm | No |

The gauze box received incidental hand contact during other-object motion
(whole-episode peak 38.62 N; total displacement at most 8.28 mm). Its own
grasp attempt did not lift it. Contact alone is not grasp success. The other
four boxes had zero measured hand contact force during this episode.

## Reachability and diagnosis

The audit uses a nominal grasp proxy 11 cm along the palm's local X axis.
It considers the three waist and seven arm joints with their USD limits, using
12 deterministic multistart solves per hand. It ignores obstacles and grasp
orientation, so an IK solution would still not certify a valid grasp. A numerical
residual is **not** a global infeasibility proof. The executed probe uses four
starts per hand on the current observed object positions.

A separate triangle-inequality bound sums joint-frame translation lengths and
the maximum collision-geometry radius for each hand link. Even with unrestricted
joint rotations, all nominal hand collision geometry stays within **0.9443 m**
of the fixed pelvis. The closest point on the initial alcohol-prep box is
**0.9626 m** away: a **1.83 cm gap outside that conservative geometric sphere**.
This proves a nominal direct hand/box geometry gap at the initial position;
it does not include PhysX contact skins, certify every manipulation strategy
impossible, or rule out moving the cart/box indirectly before grasping.

The numerical FK was compared against measured palm poses throughout the
simulation: maximum discrepancy **5.99e-7 m**. The closest executed gauze grasp
proxy remained 17.2 cm from its center, despite the optimistic 2.2 cm IK residual.
Thus collision/actuation/path constraints also need investigation; these runs
do not isolate which caused the tracking shortfall. The probe has no
collision-aware trajectory planner or optimized dexterous grasp orientation.

The earlier goal fixtures remain valid geometry/stability examples, but **the
current scene must not be advertised as an end-to-end manipulation-validated
benchmark**. A practical next revision should bring the tote into a verified
shared workspace, check both shelf heights with carried-box clearance, then
validate grasp orientations and collision-aware transport. Keep the same revised
initial scene and instruction for both personas. No scene geometry was changed
by this attempt.

## Evidence and reproduction

- `validation/grasp_probe_A.json`: full episode, initial/final object states,
  contact maxima, 10 Hz joint/link/object trace and both scorer results.
- `validation/manipulation_summary.json`: extracted results and FK verification.
- `validation/reachability.json`: per-hand numerical IK and conservative bounds.
- `config/robot_kinematics.json`: USD-derived model; no persona/goal information.
- `grasp_probe.py`, `reachability.py`, `summarize_manipulation.py`: reproducible code.

```bash
python tasks/supply_rack/reachability.py
python tasks/supply_rack/run_task.py --headless --gpu 3 --policy grasp_probe:create_policy --persona A --steps 10200 --report tasks/supply_rack/validation/grasp_probe_A.json
python tasks/supply_rack/summarize_manipulation.py
```

On the tested server, use its existing
`/home/myid/zl00705/envs/sonic-isaac/bin/python` with
`LD_LIBRARY_PATH=/home/myid/zl00705/envs/sonic-isaac/lib`.
The returned scene still passes the 124 offline fixture/scorer checks.

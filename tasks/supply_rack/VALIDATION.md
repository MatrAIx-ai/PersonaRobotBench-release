# Validation — 2026-10-03 (America/New_York)

Update: an additional 85-second grasp probe achieved no successful lifts and
failed both persona scorers. Full transport was not reached. See
[manipulation report](MANIPULATION.md). The fixture passes below remain valid
but do not establish end-to-end solvability.

Built and physically checked on `cscidl01.cs.uga.edu` using its existing
Isaac Sim **5.1.0.0**, NVIDIA RTX A5000, CPU PhysX and GPU 3 for the final runs.
The final USD layers, label textures, three RGB captures and reports were copied
back to the Windows workspace. Transfer archive SHA-256 was verified on both ends:
`f27ddd2eb5a571087623bfcb0093db8bbb96162c3d0b2087872bdd79de8dbc74`.

| Initial layout | Score as A | Score as B | Physics steps |
|---|---|---|---|
| Common initial scene | FAIL | FAIL | 600 |
| Goal A, 1.05 m | PASS | FAIL | 600 |
| Goal B, 0.70 m | FAIL | PASS | 600 |

Each final run uses 1/120 s physics steps (5 s). Goal checks include actual
per-shelf contact, velocity thresholds, continuous settling, uprightness,
containment and absence of stacking. Full per-box state and failed predicates
are in `validation/runtime_{initial,A,B}.json`. Robot base poses and all 43 joint
positions are also recorded. These are fixture checks with no task-solving policy.

The returned package passed **124 offline checks** on Windows using a dedicated
Python 3.12 environment with usd-core 26.8. They include both own/cross-persona
goals, initial states, alternative valid arrangements, overhang, tipping,
stacking, prohibited shelves, missing/nonfinite state, motion, missing contact,
insufficient rest, identity-only observations, wire colliders/heights, composed
USD units, local references, robot joints and vendor asset hashes.

The repository validation also passed after integration: 1640 task checks and
1279 repository checks at that run. Historical previews for other tasks retain
their original provenance; they were not rerendered.

G1 visual instance overrides address a Fabric rendering incompatibility between
the retained 6.0-origin asset and the available 5.1 runtime. The rack's four
kinematic compound bodies allow contact attribution to individual shelves.
No invisible support planes were added. Final previews use actual Isaac RGB
captures after settling, with no scene-content image editing.

The main Windows Anaconda environment could not load USD DLLs. A separate
Python 3.12 environment worked for offline construction/validation; Isaac physics
and rendering were performed remotely. Native Isaac Sim 6.0 and Windows Isaac
execution were not tested. Manipulation reachability, a learned identity-to-layout
policy and successful box-moving episodes remain outside this validation.

See `README.md` for reproducible commands. This server's existing runtime required
its `lib` directory in `LD_LIBRARY_PATH` to resolve `libGLU.so.1`; no system-wide
installation or environment replacement was performed.

# Task 2 — Personalized Household Glass Organization

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/glass_organization_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/glass_organization_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/glass_organization_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/glass_organization_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#glass_organization)

From the repository root: `bash open_task.sh --task 2 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

The shared instruction is **“Put away the glass.”** The initial scene is identical for both users. User A prefers the glass in the cabinet; User B prefers it on the front cup platform of the tree-shaped drying rack. Both storage fixtures stand on a continuous countertop. The rack has a weighted wood base, a metal trunk, and three branching cup holders.

![Scene rendered in Isaac Sim](previews/isaac_initial.png)

## Run

From the repository root:

```bash
bash open_task.sh --task glass
bash open_task.sh --task glass --scene A
bash run_task.sh --task glass --persona B --mode simulate --steps 1200 --report outputs/glass_B.json
```

`goal_A.usda` and `goal_B.usda` directly author example final layouts; they are not robot executions. `plan_task.py` emits an oracle high-level pick/place target, while `smoke_policy.py` only verifies named joint actions.

## Success

The glass must be upright, fully supported in the persona-selected region, and settled below the runtime velocity thresholds. Cabinet and rack use different shelf heights and locations, so one persona’s correct state fails the other persona. The drinking glass is a simplified rigid-body model; breakage and liquid are not simulated.

The external policy interface is `factory(task) -> controller`, with `controller.step(observation, dt)` returning `{"joint_targets_rad": {joint_name: radians}, "done": false}`. Exact object poses are observed, but reference goal coordinates are not.

Run `python plan_task.py --persona A` for the abstract oracle plan and `python validate.py` for offline checks.

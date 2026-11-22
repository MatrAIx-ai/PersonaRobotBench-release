# Task 3 — Personalized Lift Table Setup

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/lift_table_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/lift_table_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/lift_table_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/lift_table_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#lift_table)

From the repository root: `bash open_task.sh --task 3 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

The shared instruction is **“Set up the lift table.”** The initial table height is identical for both users. User A is 1.55 m tall and prefers a 0.72 m surface; User B is 1.90 m tall and prefers a 1.08 m surface.

Two rectangular telescoping legs support the rounded tabletop. Their inner sleeves and mounting brackets move with the tabletop, remain below its underside, and overlap the stationary outer sleeves throughout the configured height range. Telescoping sleeve meshes are visual; the prismatic joint constrains the motion without self-collision.

![Scene rendered in Isaac Sim](previews/isaac_initial.png)

## Run

```bash
bash open_task.sh --task lift
bash open_task.sh --task lift --scene B
bash run_task.sh --task lift --persona A --mode simulate --steps 1200 --report outputs/lift_A.json
```

For manual motor control directly from the terminal:

```bash
# Raise the table to 1.08 m; the window stays open.
bash run_task.sh --task lift --mode simulate --persona B --table-height 1.08
# Or lower it to 0.72 m in a new run.
bash run_task.sh --task lift --mode simulate --persona A --table-height 0.72
```

`--table-height` commands the motor after physics starts. Its allowed range is 0.68–1.12 m;
this is manual actuator control, not robot button pressing.

To change the height in an already-running simulation, start `bash run_task.sh --task lift --mode simulate`.
In Isaac Sim, open **Window → Script Editor**, then use the editor's **File → Open**
to load `tasks/lift_table/set_height.py` and click **Run**. Opening the file avoids clipboard
paste problems. Change `TARGET_HEIGHT_M` to `0.72` to lower the table or `1.08` to raise it,
then run again while the simulation is playing. This changes only the session's motor target.

## Success

The tabletop surface must be within 2 cm of the persona target, remain centered within 1 cm, remain level, stay inside the 0.68–1.12 m mechanical range, and settle below the runtime velocity thresholds.

The tabletop is a rigid body constrained to vertical travel by a position-driven prismatic joint. The up/down panel is visual and collidable, but no button sensor is modeled; a controller can command the joint drive or extend the adapter with button semantics. Reference layouts author the corresponding actuator setpoint and are not robot demonstrations.

`plan_task.py` exposes an oracle target for controller development. Policy observations include the current user height preference and tabletop pose, but not reference-goal coordinates.

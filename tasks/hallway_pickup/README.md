# Task 92: Personalized Shared-Hallway Pickup

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/hallway_pickup_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/hallway_pickup_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/hallway_pickup_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/hallway_pickup_B.jpg) · [Persona C](../../home_backgrounds/previews/4k/hallway_pickup_C.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#hallway_pickup)

From the repository root: `bash open_task.sh --task 92 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Put my things away.”** The initial scene and instruction are identical for every user.

- **A:** Put the car key fob and the sunglasses case in the left basket and leave the other four items where they are (User A drives to work; the left basket is theirs).
- **B:** Put the earbuds case and the running cap in the middle basket and leave the other four items where they are (User B runs every morning; the middle basket is theirs).
- **C:** Put the paperback and the reading-glasses case in the right basket and leave the other four items where they are (User C is reading for a book club; the right basket is theirs).

Success needs the trajectory recorded by the Isaac Sim harness: the other users' things must stay untouched throughout the episode, not only end up outside the baskets.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/hallway_pickup/build_scene.py
bash scripts/usd_python.sh tasks/hallway_pickup/validate.py
bash open_task.sh --task 92
bash open_task.sh --task 92 --scene B
bash open_task.sh --task 92 --scene C
bash run_task.sh --task 92 --persona A --mode simulate --headless --steps 240
```

`hallway` is an alias for task 92. The shared initial stage is `scenes/hallway_pickup_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored reference layouts, not executed robot demonstrations. The scenes reference the licensed G1 copy in `../shared_desk/assets/vendor/`; keep the repository together.

## Evaluation and assumptions

Three users. The baskets belong to A (left), B (middle) and C (right). Ownership of the items is not labelled in the observation; the persona text gives the reason (driver, runner, reader).

Final state: the user's two items are inside their basket, and everyone else's four items are outside all baskets and still resting on the dresser top. Recorded trajectory: those four items never move more than 2 cm or turn more than 10 degrees from where the episode started.

Progress is persona-independent: the number of items resting in their owner's basket, capped at two, divided by two.

The Isaac Sim harness (`scripts/process_task_isaac.py`, via `run_task.sh ... --mode simulate`) records every object pose, every fixture joint value, the pelvis pose and both palm poses at 30 Hz. `scripts/process_task_logic.py` validates the recording (increasing timestamps with gaps of at most 0.25 s, plausible speeds, a start at the shared initial state, an end at the scored final state) and applies the user's rules in `config/process_criteria.json`. `config/trajectory_fixtures.json` holds one synthetic kinematic trajectory per user for offline checks; these trajectories are not robot demonstrations.

Success requires all of the selected user's criteria:

**A, final state**
- `key_fob` is fully inside `left_basket`
- `sunglasses_case` is fully inside `left_basket`
- `earbuds_case` is in none of `left_basket`, `middle_basket`, `right_basket`
- `running_cap` is in none of `left_basket`, `middle_basket`, `right_basket`
- `paperback` is in none of `left_basket`, `middle_basket`, `right_basket`
- `reading_glasses_case` is in none of `left_basket`, `middle_basket`, `right_basket`
- `earbuds_case` rests on `dresser_top`
- `running_cap` rests on `dresser_top`
- `paperback` rests on `dresser_top`
- `reading_glasses_case` rests on `dresser_top`

**B, final state**
- `key_fob` is in none of `left_basket`, `middle_basket`, `right_basket`
- `sunglasses_case` is in none of `left_basket`, `middle_basket`, `right_basket`
- `earbuds_case` is fully inside `middle_basket`
- `running_cap` is fully inside `middle_basket`
- `paperback` is in none of `left_basket`, `middle_basket`, `right_basket`
- `reading_glasses_case` is in none of `left_basket`, `middle_basket`, `right_basket`
- `key_fob` rests on `dresser_top`
- `sunglasses_case` rests on `dresser_top`
- `paperback` rests on `dresser_top`
- `reading_glasses_case` rests on `dresser_top`

**C, final state**
- `key_fob` is in none of `left_basket`, `middle_basket`, `right_basket`
- `sunglasses_case` is in none of `left_basket`, `middle_basket`, `right_basket`
- `earbuds_case` is in none of `left_basket`, `middle_basket`, `right_basket`
- `running_cap` is in none of `left_basket`, `middle_basket`, `right_basket`
- `paperback` is fully inside `right_basket`
- `reading_glasses_case` is fully inside `right_basket`
- `key_fob` rests on `dresser_top`
- `sunglasses_case` rests on `dresser_top`
- `earbuds_case` rests on `dresser_top`
- `running_cap` rests on `dresser_top`

**Recorded trajectory**
- A: `others_things_untouched`: `earbuds_case`, `running_cap`, `paperback`, `reading_glasses_case` stay within 2 cm and 10 deg
- B: `others_things_untouched`: `key_fob`, `sunglasses_case`, `paperback`, `reading_glasses_case` stay within 2 cm and 10 deg
- C: `others_things_untouched`: `key_fob`, `sunglasses_case`, `earbuds_case`, `running_cap` stay within 2 cm and 10 deg

Runtime scoring also requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. Metres and Z-up are used throughout; the robot starts facing +Y toward the hallway dresser; left=-X and right=+X; baskets: left = User A, middle = User B, right = User C.

## Validation

- `validate.py`: 205 offline checks pass. They cover USD composition, the G1 (43 joints), physics metadata, reference layouts against every user, the initial scene, and negative cases, plus the recorded-trajectory evaluation on the synthetic fixtures: each user's fixture passes only that user; missing, short, out-of-order, teleporting, wrongly started or mismatched recordings fail.
- Isaac Sim physics (Isaac Sim 6.0.0.1): every user's reference layout keeps passing the final-state checks after 480 physics steps, and the initial scene fails every user. See `runtime_report.json`.
- Physical reachability and successful robot execution remain unvalidated; no trained controller is included.

See `THIRD_PARTY_NOTICES.md` for the G1 asset license and provenance.

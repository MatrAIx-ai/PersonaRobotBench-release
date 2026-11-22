# Persona Cafe

A shared Isaac Sim room containing **six existing tasks and 12 persona cases**, with one Unitree G1. Coffee and tea preparation occupy the back bar, tray loading and mug pickup use the service area, and dining setup uses the window table. A task set selects related stations for independent episodes in the same room.

![Persona Cafe overview](previews/overview.jpg)

[Interior view](previews/interior.jpg) · [Station manifest](config.json) · [Composed USD scene](cafe.usda) · [Builder](build.py)

## Open and interact

Run from the repository root after [installing Isaac Sim 6](../../docs/running_tasks.md):

```bash
bash run_scene_set.sh --station coffee --persona A
```

The **Persona Cafe | task episodes** panel selects a station and persona. Click **Start / reset selected task** to begin an episode, use **Station / Room / Interior / Robot** to change views, and **Evaluate current state** to read the native task checks. A station can also be selected by its original task number, for example `--station 79`.

The panel also provides a joint selector, target angle in radians and **Apply target** control for manually moving G1 through PhysX. Targets are limited to the joint's authored range. Manual control is disabled while a supplied policy or `--motion-check` controls the robot. A supplied `--instruction-file` locks task/persona selection to its validated binding.

Each reset restores the room and task objects and places the robot's fixed mount at the selected station before physics starts. There is one robot and one physics scene. Walking between stations, carrying an object from one task into another, and automatic restaurant-service sequencing are not implemented.

| Station | Original task | Persona A | Persona B |
|---|---|---|---|
| `coffee` | [5: Coffee station](../../tasks/coffee_station/README.md) | Mug near machine; sugar left; spoon beside sugar | Mug farther away; sugar right; spoon beside mug |
| `tea` | [79: Tea service](../../tasks/tea_service/README.md) | Teapot and two small cups for gongfu tea | Teapot, mug, milk and sugar for English tea |
| `glasses` | [2: Glass organization](../../tasks/glass_organization/README.md) | Store the glass in the cabinet | Store the glass on the open rack |
| `tray` | [26: Serving tray loading](../../tasks/serving_tray_loading/README.md) | Balance weight around the tray center | Put frequently used items toward the front with retrieval space |
| `handover` | [11: Mug handover](../../tasks/mug_handover/README.md) | Left receiving pad, handle facing left | Right receiving pad, handle facing right |
| `dining` | [9: Dining table](../../tasks/dining_table/README.md) | Chopsticks and spoon; drink on right | Fork and knife; drink on left |

A/B are task-local preference cases, not a shared person's identity across all six tasks. The handover task uses receiving pads as a proxy for human hands.

## Task sets

| `--task-set` | Stations | Scope |
|---|---|---|
| `barista_setup` | `coffee`, `tea`, `glasses` | Prepare the drinks area |
| `guest_service` | `tray`, `handover`, `dining` | Prepare a guest's service area |
| `full_cafe` | All six | Inspect or run every station |

Restrict the viewer's task selector to a set:

```bash
bash run_scene_set.sh --task-set guest_service --station handover --persona B
```

With `--check-all`, the runner executes each station in the selected set, reopening and resetting the scene between episodes. Every station receives its own score; a set is not scored as a continuous multistep activity.

## Room, materials and physics

The room measures **10.4 × 8.4 × 3.1 m**, with a back bar, central service area, window dining table and garden-facing lounge. Its solid floor, walls and added furniture have collision geometry. The retained task fixtures and objects keep their original support heights, geometry and physical properties; the shared room replaces their separate surrounding backgrounds.

The south and east walls are architectural cutaways for viewing, with invisible physical boundaries retained. The ceiling appears in interior, station and robot-camera views and is hidden in the room overview; its collision remains active in every view. The neutral studio plane and base below the room are visual presentation geometry, not navigable surfaces. Decorative leaves, signs, lights and the garden image are visual elements. A background image is not used as a physical wall or work surface.

The pickup station includes a static clothed guest. Its appearance replaces the original block-style body and forearm visuals while retaining the task's original receiving palms and collision geometry. It has no human animation, human control policy or verified human-hand transfer.

Wood, floor and marble materials reuse the repository's **4096-pixel Poly Haven CC0 PBR maps** and 4K HDR lighting. [Texture sources and licenses](../../home_backgrounds/hd_texture_sources.json) record the existing assets. Signs use authored 2048/1536-pixel graphics. Texture resolution and rendered preview dimensions are separate settings. With `--width 1920 --height 1080`, room/station previews are **1920 × 1080**, while robot-camera previews are **1440 × 1080** to preserve the sensor's 4:3 framing. Policy sensor inputs remain 640 × 480.

The [manifest](config.json) lists each source scene and retained subtree. USD references place those fixtures and props under `/World/Stations/<Station>`. No source task package is rewritten. The runtime transforms measured object poses back into the original task coordinate frame before calling its existing evaluator.

Scores combine the **native final-state conditions** with measured object speeds below **0.015 m/s** and **0.1 rad/s**. The report labels this `native_final_state_and_stationarity`. These checks do not prove that the robot performed a valid grasp, transferred an object to a real hand, navigated safely, or completed an entire cafe service. The standalone tasks and their existing evidence remain available separately.

## Connect a policy or MatrAIx instruction

Without `--instruction-file`, the runner exports the selected task's authored persona case and compiles it through `persona_bridge`. This is a benchmark preference baseline, not a persona inferred from sensors.

An external policy uses the same public factory contract as the [standalone policy interface](../../docs/persona_policy_interface.md#run-through-the-public-policy-interface):

```python
def create_policy(context):
    # context: task ID/folder, personalized instruction, named joints, physics_dt
    return YourPolicy(context)


class YourPolicy:
    def step(self, observation, dt):
        # observation: instruction, raw_instruction, RGB, measured joints, timestamps
        # Decode your model output into absolute named joint positions in radians.
        return {"joint_targets_rad": {}, "done": False}
```

The policy receives RGB, measured robot joints and compiled text. Hidden persona records, goal poses, object ground truth and scores are excluded from this API. The Python plugin runs in the same process; this boundary is not a security sandbox.

Check that interface using the bundled inspection policy:

```bash
bash run_scene_set.sh --station coffee --persona A --headless --steps 240 \
  --policy examples.persona_bridge.inspect_policy:create_policy \
  --camera head --policy-interval 12 \
  --report outputs/cafe/coffee_policy_interface.json
```

`--camera head` supplies **640 × 480** RGB from an approximate wide-angle camera attached to G1's `d435_link`, aimed at the selected workspace with a 2.5 cm optical offset. The cafe manifest specifies a **10.5 mm focal length and 24 × 18 mm aperture**, giving approximately **97.6° horizontal × 81.2° vertical** field of view so the workspace fits in the sensor image. This camera follows the robot; its intrinsics and extrinsics are an approximate simulation setup, not a calibrated match to a real camera or a model's training camera. `--camera station` supplies the external station view instead. Their public camera keys are `head` and `station` respectively.

Physics and `policy.step(observation, dt)` run at **120 Hz**, with `dt = 1/120 s`. `--policy-interval` controls fresh RGB sampling: the default `1` captures every tick; `12` captures at **10 Hz**; `4` captures at **30 Hz**. Cached frames retain their original timestamps. Choose a sampling interval compatible with your checkpoint and keep inference scheduling, action-chunk playback, joint limits and command rates in the policy/controller. The scene runner does not automatically load a GR00T or other VLA checkpoint.

For an external compiled instruction, the task ID and selected persona must match. This reproducible example writes the authored baseline to a file:

```bash
python3 -m persona_bridge export-case --task 5 --case A \
  --output outputs/cafe/coffee_profile.json
python3 -m persona_bridge compile --task 5 \
  --profile outputs/cafe/coffee_profile.json \
  --output outputs/cafe/coffee_instruction.json
bash run_scene_set.sh --station coffee --persona A --headless --steps 240 \
  --instruction-file outputs/cafe/coffee_instruction.json \
  --policy examples.persona_bridge.inspect_policy:create_policy --camera head \
  --report outputs/cafe/coffee_compiled_interface.json
```

Replace the profile with supplied MatrAIx output using the existing [profile formats and explicit mappings](../../docs/persona_policy_interface.md#profile-and-evidence-formats). The runner revalidates the compiled preferences against the chosen task/persona. One instruction file binds one station and cannot be used with `--check-all`; it does not query the MatrAIx network automatically.

## Build and check

Rebuild the shared USD using a Python installation with `pxr`; the launcher discovers an existing USD/Isaac installation. Checked-in signage is reused, while regenerating signs requires Pillow.

```bash
bash scripts/usd_python.sh scene_sets/cafe/build.py
bash scripts/usd_python.sh scripts/validate_scene_set.py \
  --report outputs/cafe/composition.json

# Manifest, source paths and instruction bindings; no simulator or GPU.
bash run_scene_set.sh --validate-only --task-set full_cafe --persona A
bash run_scene_set.sh --validate-only --task-set full_cafe --persona B
python3 -m unittest discover -s tests -p test_scene_sets.py
```

CPU regression checks cover all 12 persona cases: correct, wrong-persona and initial states retain their native scores after translation and rotation. They also check the public sensor boundary and instruction binding. CPU checks do not establish successful physical execution.

The bundled [sensor-contract diagnostic](validation/sensor_policy.py) checks the actual public input at every station and saves one RGB image and metadata record per station under `outputs/cafe_validation/sensors/`:

```bash
bash run_scene_set.sh --headless --check-all --steps 12 --camera head \
  --policy scene_sets.cafe.validation.sensor_policy:create_policy \
  --report outputs/cafe_validation/policy_interface.json
```

It checks 640 × 480 RGB, all 43 named joints, the physics timestep and the input whitelist. It sends no new joint targets and performs no model inference; G1 holds its initial targets.

Run a short physical and actuator diagnostic for every station and export actual Isaac RGB views:

```bash
bash run_scene_set.sh --headless --check-all --task-set full_cafe \
  --persona A --steps 240 --motion-check \
  --capture outputs/cafe/previews_A --width 1920 --height 1080 \
  --report outputs/cafe/physics_A.json

bash run_scene_set.sh --headless --check-all --task-set full_cafe \
  --persona B --steps 240 --motion-check \
  --report outputs/cafe/physics_B.json
```

`--motion-check` issues a small scripted shoulder command to test physical actuation; it is not model inference or a task-solving policy. Reports separate reset errors, measured joint motion, physics steps, native scores and camera metadata. The default 240 steps represent two seconds of simulation per station. Exported views include `overview.jpg`, `interior.jpg`, each station and its robot-camera view. GPU checks require a working Isaac Sim 6/RTX installation.

To add a station, define its scene placement and task-set membership in the manifest, preserve its native fixture geometry, and extend the [runtime adapter](../runtime.py) and transformed-score tests for that task's actual state and trajectory requirements. Merely including another task's USD in the room does not make its execution or scoring supported.

## Validation evidence and views

The [validation summary](../../validation/scene_set_cafe.json) links the checked scene and its detailed evidence. Composition, physical actuation and the public policy interface are reported separately:

| Evidence | What it checks |
|---|---|
| [Scene composition](validation/composition.json) | 92 CPU checks for references, one shared G1, physics scene, object colliders, placement and native-score parity |
| [Persona A physics](validation/physics_A.json) | Per-station resets, measured joint movement, object state and native final-state scores |
| [Persona B physics](validation/physics_B.json) | The same physical diagnostics for the other persona case |
| [Policy interface](validation/policy_interface.json) | Public factory execution using actual robot RGB and measured joints |
| [Head-camera framing](validation/camera_framing.json) | 60 object/layout bounds across initial and A/B reference arrangements fit the wide camera |

The recorded Isaac Sim 6 checks on an RTX 4070 Laptop GPU passed all **12 physical episodes** and **six public sensor-interface checks**. Each physical episode ran 240 ticks at 120 Hz, retained its fixed base, and measured about 0.120 rad of commanded shoulder motion. The largest prop displacement across the room was 1.001 mm. The 92 composition checks and 60 camera-framing checks also passed.

The physical runs use the labelled scripted motion diagnostic. They do not demonstrate learned-policy task completion. The [framing validator](validation/check_camera_framing.py) can be repeated without starting Isaac:

```bash
bash scripts/usd_python.sh scene_sets/cafe/validation/check_camera_framing.py \
  --runtime-report scene_sets/cafe/validation/policy_interface.json
```

[![Cafe station views](previews/stations.jpg)](previews/stations.jpg)

| View | Images |
|---|---|
| Room | [Overview](previews/overview.jpg) · [Interior](previews/interior.jpg) |
| Coffee | [Station](previews/coffee.jpg) · [Robot camera](previews/coffee_robot.jpg) |
| Tea | [Station](previews/tea.jpg) · [Robot camera](previews/tea_robot.jpg) |
| Glass return | [Station](previews/glasses.jpg) · [Robot camera](previews/glasses_robot.jpg) |
| Serving tray | [Station](previews/tray.jpg) · [Robot camera](previews/tray_robot.jpg) |
| Mug pickup | [Station](previews/handover.jpg) · [Robot camera](previews/handover_robot.jpg) |
| Dining | [Station](previews/dining.jpg) · [Robot camera](previews/dining_robot.jpg) |

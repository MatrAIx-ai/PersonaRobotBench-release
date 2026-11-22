# Persona-to-policy interface

`persona_bridge` turns supplied persona evidence into a task instruction and connects that instruction to the benchmark's policy interface. Its default compiler uses explicit preferences, declared attribute mappings, or a simple rule over supplied accepted/rejected history. It is not a trained preference-inference model or a sensor-based persona estimator.

The intended path is:

```text
MatrAIx profile / supplied user evidence
    -> preference compiler (optional external resolver)
    -> personalized instruction + measured RGB/proprioception
    -> existing GR00T policy -> explicit embodiment action decoder -> G1
    -> original benchmark scorer
```

MatrAIx user simulation is an upstream option: this package reads its profile formats but does not launch a MatrAIx simulator or generate conversations. The bundled profiles and benchmark history examples are authored data.

The executed GR00T N1.6 example follows the same public policy contract. Other VLA families use the [same contract](#run-through-the-public-policy-interface); a policy supplies only the model-specific hooks behind it.

## Quickstart: compile a beverage preference

Run commands from the repository root. The examples use `python` from an activated Python environment; use `python3` instead if that is your interpreter's name. There is no separately published `persona_bridge` pip package. JSON ingestion, compilation, the CLI, and HTTP serving use the standard library. YAML additionally needs PyYAML; the optional GR00T adapter needs NumPy and your separately configured GR00T SDK or client. Physical execution needs the repository's Isaac Sim environment.

If you need YAML or the GR00T helpers, install the small optional dependencies in your chosen environment:

```bash
python -m pip install -r persona_bridge/requirements-optional.txt
```

```bash
python -m persona_bridge compile \
  --task 18 \
  --profile examples/persona_bridge/matraix_beverage.json \
  --output outputs/persona_bridge/beverage_A.json
```

The shared instruction is `Get me a bottle of something to drink from the fridge.` The compiled instruction is:

> Get me a bottle of something to drink from the fridge. Choose the sugar-free sparkling water bottle and place it upright on the receiving pad.

The result has `status: "ready"` and an evaluation binding to Task 18, case A. Output directories are created automatically. The example's beverage choice comes from its explicit `task_preferences`, not its `Omnivore` dimension.

Use `--raw-instruction "..."` to replace the instruction supplied to the compiler. This override is recorded and does not change the selected task's scorer.

## Profile and evidence formats

[profiles.py](../persona_bridge/profiles.py) accepts one profile in JSON, safe YAML, or a JSONL file containing exactly one nonempty record.

| Input | Example shape | Normalized attributes |
| --- | --- | --- |
| MatrAIx native dimensions | `{"dimensions": {"lstyle_diet_type": "Vegan"}}` | Original dimension IDs and values |
| MatrAIx decoded sampler row | `{"lstyle_diet_type": "Vegan"}` | Top-level attribute IDs and values |
| Legacy grouped profile | `{"psychology": {"big_five": {"openness": "High"}}}` | Namespaced IDs such as `psychology.big_five.openness` |
| APB profile | `{"attributes": {"region": {"value": "Western Europe", "label": "Region", "category": "Demographics"}}}` | Value, optional label/category, and source path |
| Already normalized profile | `{"attributes": [{"id": "...", "value": "...", "source_path": "..."}]}` | Preserved attribute records |

`normalize_profile(mapping)` returns `persona_id`, `source_format`, a deterministically sorted `attributes` list, and `task_preferences`, with supplied provenance/metadata preserved. Each attribute carries its `source_path`. Inputs are not mutated. Null/blank attributes are omitted as unknown; zero and false are retained. Malformed values and nonfinite numbers are rejected. Loading a whole benchmark A/B catalog as one person is rejected; select a case with `export-case` instead.

**`task_preferences` is this repository's extension, not a native MatrAIx field.** It can accompany native `dimensions`:

```json
{
  "persona_id": "demo-lin",
  "dimensions": {"lstyle_diet_type": "Omnivore"},
  "task_preferences": {
    "18": {
      "preferences": {"beverage": "sparkling_water"},
      "preference_text": "I prefer sugar-free sparkling water.",
      "evidence_source": "authored_demo_task_preference"
    }
  }
}
```

A task record supplies a nonempty structured/prose `preferences`, a `preference_text`, or a nonempty `history` list of `{"observed_behavior": "...", "accepted": true}` records. Use one canonical task ID per record. Task aliases are accepted by the compiler, but two keys resolving to the same task are an error.

Only the selected task's preferences and matching declared mappings enter the default instruction. Unused demographics and personality attributes are not appended to the robot prompt. No preference is guessed from age, region, personality, or another unrelated dimension.

### Use a native dimension through an explicit mapping

```bash
python -m persona_bridge compile \
  --task 75 \
  --profile examples/persona_bridge/matraix_vegan.json \
  --mappings examples/persona_bridge/diet_mapping.json \
  --output outputs/persona_bridge/lunch_B.json
```

This uses MatrAIx's native `lstyle_diet_type: "Vegan"` category. The [mapping file](../examples/persona_bridge/diet_mapping.json) manually translates that category into Task 75's fixed menu choices and destinations, including closing the lunch-box lid. It matches Task 75 case B. These menu decisions are an authored semantic mapping, not values already contained in the MatrAIx dimension or conclusions learned by this package.

Mapping files use `schema_version: "1.0"` and a `mappings` list. Each rule has `task`, `attribute`, and `values`, where each exact categorical value maps to a task-preference record. Matching is task-scoped and exact; there is no fuzzy category conversion. This rule does not establish a drink choice for Task 18.

## Export existing cases and handle unknown preferences

```bash
python -m persona_bridge catalog

python -m persona_bridge export-case --task 18 --case B \
  --output outputs/persona_bridge/drink_B_profile.json
python -m persona_bridge compile --task 18 \
  --profile outputs/persona_bridge/drink_B_profile.json \
  --output outputs/persona_bridge/drink_B.json

python -m persona_bridge export-case --task 87 --case A \
  --output outputs/persona_bridge/speaker_A_profile.json
python -m persona_bridge export-case --task 91 --case A \
  --output outputs/persona_bridge/door_A_profile.json

python -m persona_bridge export-case --task 121 --case B \
  --output outputs/persona_bridge/page_B_history.json
python -m persona_bridge compile --task 121 \
  --profile outputs/persona_bridge/page_B_history.json \
  --output outputs/persona_bridge/page_B.json
```

The same commands accept registered task numbers, aliases, or package folders. `catalog` lists available case IDs. Task 87's flat volume settings are exported as structured preferences; Task 91 retains its supplied closing-speed constraint. For generic structured records, matching authored text can preserve details in the instruction; otherwise the compiler renders the supplied fields. Numeric constraints also remain in `resolved_preferences` and `constraints`.

For Tasks 121–130, `export-case` exports only the authored synthetic history and labels it `legacy_authored_synthetic_history`; it omits the case's answer `preference_text`. The default history rule requires exactly one distinct accepted choice with no rejection of that same choice. Repeated examples are not learned preference inference, and these histories are not recorded robot-user interactions. Ambiguous or contradictory histories require clarification.

Exported identities are namespaced, for example `task-18/case-A`. Case A in two different tasks does not identify the same person.

The compiler returns a JSON envelope:

The machine-readable contract is [instruction.schema.json](../persona_bridge/instruction.schema.json).

| Field | Meaning |
| --- | --- |
| `status` | `ready` or `needs_clarification` |
| `raw_instruction`, `personalized_instruction` | Input instruction and compiled text; compiled text is null when clarification is needed |
| `resolved_preferences`, `constraints` | Supplied/resolved requirements, with evidence references |
| `evidence`, `provenance` | Source records, mappings or resolver output, hashes, and compiler method |
| `clarification_questions` | Missing-information or conflict messages |
| `evaluation_binding` | Existing task/case compatibility, or `unbound` |

Without a task-relevant preference or mapping, native dimensions alone produce `needs_clarification`. The CLI still writes this result and exits with code 2; `ready` exits with code 0. Resolve the missing evidence and compile again. Conflicting explicit values, conflicting statements, and histories mixed with explicit preferences also require an explicit resolution.

A new preference such as Task 18 `beverage: "still_water"` can compile to a ready instruction while its binding remains `unbound`. The current scored runner rejects unbound instructions. Matching an existing case is a compatibility check, not evidence used to fill missing preferences or proof that a robot can satisfy them.

## Python and HTTP APIs

```python
from persona_bridge import load_profile, load_task, personalize_instruction

task = load_task(18)
compiled = personalize_instruction(
    task.instruction,
    load_profile("examples/persona_bridge/matraix_beverage.json"),
    task=task,
)
if compiled["status"] == "ready":
    print(compiled["personalized_instruction"])
else:
    print(compiled["clarification_questions"])
```

The Python API also accepts a raw profile dictionary, `mappings=...`, and an optional trusted `resolver=callable`. `load_task`, `task_catalog`, and `export_case` are available from the same package.

Start the local compilation service in one terminal:

```bash
python -m persona_bridge serve --host 127.0.0.1 --port 8765
```

From another terminal at the repository root:

```bash
python - <<'PY' | curl --silent --show-error \
  http://127.0.0.1:8765/v1/personalize \
  --header 'Content-Type: application/json' --data-binary @-
import json
from pathlib import Path
profile = json.loads(Path("examples/persona_bridge/matraix_beverage.json").read_text())
print(json.dumps({"task": 18, "persona": profile}))
PY
```

`POST /v1/personalize` accepts `task`, `persona`, optional `raw_instruction`, and optional `mappings`. It returns the same compilation envelope. Clarification is an HTTP 200 result whose `status` must be checked; malformed requests return 400. `GET /health` and `GET /v1/tasks` provide health and task discovery. This stateless service does not load a model or start a robot, and exposes no remote resolver-selection endpoint. It is a local development server without authentication.

## Run through the public policy interface

Standalone tasks and the [shared Persona Cafe](../scene_sets/cafe/README.md#connect-a-policy-or-matraix-instruction) use this public factory and observation contract. The cafe runner accepts `--policy module:factory` and `--camera head|station`; it compiles the selected authored persona automatically unless an external `--instruction-file` is supplied. Its scene guide specifies camera calibration and sampling, reset behavior and supported tasks.

Use the compiled Task 18 A file from the quickstart:

```bash
bash run_task.sh --task 18 --persona A --mode simulate \
  --instruction-file outputs/persona_bridge/beverage_A.json \
  --policy examples.persona_bridge.inspect_policy:create_policy \
  --cameras /World/Cameras/Overview \
  --initial-layout initial --headless --steps 2 \
  --report outputs/persona_bridge/beverage_interface.json
```

This requires Isaac Sim and a working renderer. [inspect_policy](../examples/persona_bridge/inspect_policy.py) prints the instruction and observation keys, emits no joint targets, and finishes its policy calls. It checks wiring only and does not attempt the task; physics still runs for the step budget.

Before simulator startup, the runner requires a ready instruction, matching task and `--persona`, a policy factory, RGB cameras, and the common initial layout. It rechecks the resolved preferences against the selected case. For the vegan example use Task 75 and `--persona B`; changing only a file's case label does not establish a match. The existing task definitions and scoring remain in use, including trajectory-sensitive checks. Task 82 was not modified.

With `--instruction-file`, the factory receives a frozen `PublicPolicyContext`:

```text
task_id: int
folder: str
instruction: str                 # compiled instruction
joint_names: tuple[str, ...]
physics_dt: float
```

It does **not** receive the full simulator task. Its returned object implements `step(observation, dt)`, where each observation contains:

| Key | Content |
| --- | --- |
| `instruction`, `raw_instruction` | Compiled and input text |
| `robot` | Measured joint names/positions and available whitelisted velocity/base proprioception |
| `cameras` | Requested camera names to uint8 `H × W × 3` RGB frames |
| `time_s` | Episode time in seconds |
| `camera_metadata` | Available camera `time_s`, `physics_step`, and `frame_index`; missing timestamps are not invented |

Standalone camera keys are lowercase final prim components: `/World/Cameras/Overview` becomes `overview`. The cafe runner uses `head` or `station` for its selected camera. Hidden profiles, selected case IDs, reference goals, object-pose dictionaries, and scorer outputs are excluded from this policy API. The full compilation envelope is retained in the run report, not passed to the factory. This is an API boundary against accidental oracle access, **not a sandbox**: trusted Python policy/resolver code runs in the same process and can still access files or imports. Legacy runs without `--instruction-file` keep their existing interface.

The policy command is `{"joint_targets_rad": {"joint_name": absolute_radians}, "done": false}`. Setting `done` stops policy calls while remaining physics steps continue. It does not declare benchmark success.

## Connect an existing GR00T policy

[gr00t.py](../persona_bridge/gr00t.py) targets the nested GR00T API. It neither downloads weights nor chooses an embodiment. Supply a loaded policy or compatible remote client with `get_modality_config()` and `get_action(observation)`.

### Already prepared observations

When your robot stack already prepares observations for its checkpoint:

```python
from persona_bridge.gr00t import inject_personalized_instruction

# policy and prepared_obs come from your existing checkpoint/robot integration.
model_obs = inject_personalized_instruction(prepared_obs, compiled, policy)
action_chunk, info = policy.get_action(model_obs)
# Send the chunk through your checkpoint's embodiment-specific action decoder.
```

The helper validates batch size one, temporal lengths and dtypes, then builds only these checkpoint input modalities:

| Modality | Required shape |
| --- | --- |
| `video[checkpoint_video_key]` | NumPy uint8 `[1, T_video, H, W, 3]` |
| `state[checkpoint_state_key]` | NumPy float32 `[1, T_state, D]`, finite |
| `language[checkpoint_language_key]` | `[[personalized_instruction]]` |

Keys and temporal `delta_indices` come from the actual checkpoint configuration. This bridge currently requires exactly one language key with `delta_indices=[0]`. It does not assume `annotation.human.task_description` or add an unsupported `persona` field. Input image/state arrays are shared without mutation. This helper cannot verify that externally prepared historical arrays came from correctly timed measurements; your preparation code owns that evidence. Optional `state_dims={...}` adds dimension checks.

### Build observations from measured frames and robot state

`Gr00tObservationAdapter` records actual samples. Its required mappings are:

- `camera_map`: checkpoint video key to public camera name, for example `{"ego_view": "overview"}` only if that camera's view/calibration is appropriate for the checkpoint.
- `state_map`: checkpoint state key to an ordered sequence of robot joint names, or a callable `callback(public_observation) -> numeric_vector` for calibrated state conversion.
- `sample_dt_s`: the checkpoint's observation sampling period. Optional `state_dims` checks each numeric vector's size.

Mappings must cover the checkpoint keys exactly. End-effector state keys require appropriate calibrated kinematics; a joint-angle vector cannot be substituted merely because its length fits. The adapter does not compute missing sensors or kinematics.

Call `record(observation, timestamp_s=...)` on simulator ticks and `build(compiled)` when needed. Negative delta indices count **policy samples**, not simulator ticks: `[-20, 0]` at 30 Hz requires real measurements separated by 20/30 seconds. History is neither padded nor fabricated. Missing sampling ticks raise an error; early ticks are ignored. Supplied camera timestamps are checked for synchronization, but absent timestamps cannot be verified.

`Gr00tPolicyAdapter(policy, observation_adapter, action_decoder=..., control_dt_s=..., execute_steps=...)` combines sampling, inference, and playback. Call `set_instruction(compiled)` before `step(observation, dt)`. It accepts `get_action` returning `(action_dict, info)` or an action dictionary. Each checkpoint action array must be finite float32 `[1, T_action, D_action]` with consecutive action indices starting at zero.

The required decoder contract is:

```text
action_decoder(action_chunk, public_observation)
    -> sequence of T_action nonempty {known_joint_name: absolute_radians} mappings
```

The decoder owns action interpretation, relative/absolute conversion, IK or whole-body control, limits, and embodiment conversion. The wrapper checks finite targets and known joint names, not feasibility or physical safety. `execute_steps` chooses how many decoded actions to execute before another inference; it does not change the predicted horizon. Playback uses `control_dt_s` and holds previous targets between control ticks. Sampling and control boundaries must land on simulator ticks; no interpolation is performed.

During history warm-up the wrapper emits no new targets and sets `waiting_for_history`. A clarification result prevents inference and sets `needs_clarification`. Replacing the instruction or calling `replan()` discards queued actions; `reset()` also clears episode history. These flags describe command generation, not a guarantee that the physical robot is stationary.

### GR00T runner factory

Provide an importable module in the repository or Isaac Python environment, for example `your_adapter.py`, with `create_setup(context)` returning this dictionary contract:

| Key | Value |
| --- | --- |
| `policy` | Your loaded matching GR00T policy or client |
| `camera_map`, `state_map` | Explicit mappings described above |
| `sample_dt_s`, `control_dt_s` | Observation and decoded-action periods in seconds |
| `action_decoder` | The required decoder callable |
| `state_dims` | Optional state dimensions |
| `execute_steps` | Optional chunk prefix length; default 1 |
| `timestamp_tolerance_s` | Optional synchronization tolerance; default `1e-6` |

Then use the included factory:

```bash
PERSONA_BRIDGE_GR00T_SETUP=your_adapter:create_setup \
bash run_task.sh --task 18 --persona A --mode simulate \
  --instruction-file outputs/persona_bridge/beverage_A.json \
  --policy examples.persona_bridge.gr00t_runner_policy:create_policy \
  --cameras /World/Cameras/Overview \
  --initial-layout initial --headless --steps 2400 \
  --report outputs/persona_bridge/beverage_gr00t.json
```

This command becomes runnable after you supply the checkpoint integration; `your_adapter` is not bundled. The setup callable receives the same public context, not a simulator task. The factory initializes instruction conditioning from the first public observation. The Isaac launcher clears `PYTHONPATH`, so a module available only through that variable will not be found.

For upstream GR00T N1.7, the base checkpoint's `REAL_G1` interface and the `UNITREE_G1_SONIC` whole-body workflow are different contracts. REAL_G1 uses wrist/end-effector and other state/action representations; SONIC predicts latent motion tokens requiring its corresponding controller. A configuration or the label “G1” alone does not establish checkpoint support, camera compatibility, action compatibility, or successful execution in these scenes. Neither representation can be sent directly to this benchmark's `joint_targets_rad` interface.

Language injection itself requires no model training. Whether a checkpoint can follow the resulting preference and perform the task still depends on its learned skills and embodiment match. New skills, unfamiliar scenes, or a different action representation may require demonstrations and post-training. Exact speed, contact, order, and other trajectory constraints need suitable planning/control and measurement; retaining them in text does not enforce them.

## Optional preference resolver

The default compiler is deterministic. A researcher can add inference through the Python `resolver` argument or CLI `--resolver your_module:resolve`. The callable receives:

```text
{
  schema_version,
  task: {id, folder},
  raw_instruction,
  evidence: [supplied task records, matched mappings, normalized attributes]
}
```

Each input evidence item has an ID, such as `task-preference`, `mapping-0`, or `attribute-0`. Return a preference record plus a nonempty `evidence_ids` list referring to those input IDs. For example, a resolver using the beverage example's existing statement may return:

```json
{
  "preferences": {"beverage": "sparkling_water"},
  "evidence_ids": ["task-preference"]
}
```

The callable is not given case catalogs, scorer goals, or reference layouts. It may not return fabricated `history`. Its output is merged with existing evidence, so conflicts are not silently overwritten. Output is marked `model_inference_unverified` with compiler `external_resolver_unverified`; valid citations establish that IDs exist, not that the inference is correct. Irrelevant demographics still do not justify physical preferences. Real sensor-based preference inference, user dialogue collection, and a trained resolver are separate components to implement and evaluate.

The current scored route tests robot execution for a compatible compiled preference case. It does not measure resolver accuracy against a separate hidden user label. That requires an independent inference-evaluation protocol; selecting a scoring case from the resolver's own output would not establish correct persona inference.

## Coverage and upstream references

The current catalog contains **111 registered tasks and 246 local cases**. To check their export, compilation, and evaluation binding:

```bash
python -m persona_bridge validate-catalog \
  --output outputs/persona_bridge/catalog_compilation.json
```

This count describes compilation coverage, not successful physical episodes, learned personalization, or GR00T performance. Unregistered package folders are not included. The report's scope is instruction compilation and evaluation binding only; it does not run a simulator.

The [original interface validation record](../validation/persona_bridge_report.json) records 85 passing CPU checks: 78 bridge checks plus 7 existing runner/rendering-dispatch regression checks. It includes all 256 case compilations/bindings, preflight across all 115 registered tasks, HTTP requests, fake-model input/action flow, and mocked runner execution. That record covers the initial interface change; subsequent [real GR00T inference](../validation/local_gr00t_probe.json) and [fixed-base motion recording](../validation/local_gr00t_video.json) have their own evidence and source hashes. The motion recording does not establish task success. Task 82's package files were preserved.

```bash
python -m unittest discover -s tests -p 'test_persona_bridge_*.py'
python -m examples.persona_bridge.fake_gr00t
```

The format and integration assumptions were checked against these pinned upstream sources:

- MatrAIx commit `3633d8d`: [native diet dimension and categories](https://github.com/MatrAIx-ai/MatrAIx-Persona-8B/blob/3633d8dab149a9482a71b024418a49ae828cc941/persona/schema/dimensions.json#L12729), [example dimensions profile](https://github.com/MatrAIx-ai/MatrAIx-Persona-8B/blob/3633d8dab149a9482a71b024418a49ae828cc941/persona/datasets/matraix-persona-dev-sample/persona_0042.yaml#L5), and [external LLM simulated-user role](https://github.com/MatrAIx-ai/MatrAIx-Persona-8B/blob/3633d8dab149a9482a71b024418a49ae828cc941/docs/environment/agents.md#L41).
- Isaac-GR00T commit `51d4c89f`: [N1.7 release/interface](https://github.com/NVIDIA/Isaac-GR00T/blob/51d4c89f72fda44cbf77285c6a8114b52676b8a1/README.md#L50), [checkpoint language selection](https://github.com/NVIDIA/Isaac-GR00T/blob/51d4c89f72fda44cbf77285c6a8114b52676b8a1/gr00t/policy/gr00t_policy.py#L168), [action decoding](https://github.com/NVIDIA/Isaac-GR00T/blob/51d4c89f72fda44cbf77285c6a8114b52676b8a1/gr00t/policy/gr00t_policy.py#L380), and [SONIC workflow](https://github.com/NVIDIA/Isaac-GR00T/blob/51d4c89f72fda44cbf77285c6a8114b52676b8a1/README.md#L432).

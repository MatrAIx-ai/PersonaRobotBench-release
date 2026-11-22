# Task 45: Personalized Tool Pegboard Setup

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/tool_pegboard_setup_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/tool_pegboard_setup_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/tool_pegboard_setup_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/tool_pegboard_setup_B.jpg) · [Persona C](../../home_backgrounds/previews/4k/tool_pegboard_setup_C.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#tool_pegboard_setup)

From the repository root: `bash open_task.sh --task 45 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Tool Pegboard Setup initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and all three persona outcomes](previews/isaac_persona_comparison.png)

All three users start from the same USD scene and receive the exact instruction **“Set up my tool board.”** The persona supplied to the task adapter changes the goal:

- **User A:** Arrange the tools from left to right in the configured order of use and place frequently used tools on the user's dominant-hand side.
- **User B:** Place heavier tools lower than lighter tools, and orient pointed ends away from the user and inside the board edges.
- **User C:** Keep all tools in a compact area without overlap while retaining enough clearance to remove each tool independently.

Movable objects: five hooks plus `hammer`, `wrench`, `pliers`, `screwdriver`, and `tape_measure`. Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and `metrics.progress` in [0, 1]. For every persona, all hooks must be installed on the board, each tool must use its assigned unique hook, all tools must hang aligned with their hooks and remain inside the board edges, and no tools may overlap. At runtime, all objects must also be stationary.

**User A**

- tools follow the configured left-to-right workflow order
- frequently used tools are on the user's dominant-hand side

**User B**

- heavier tools are lower than lighter tools
- the pointed ends of the pliers and screwdriver face away from the user
- pointed tips remain inside the pegboard boundary

**User C**

- the combined tool footprint is at most 0.82 m wide and 0.78 m high
- every tool pair retains at least 0.035 m planar removal clearance

`progress` is the fraction of the current persona's evaluator predicates that are satisfied; it reaches 1 only for a complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task pegboard
bash open_task.sh --task pegboard --scene A
bash open_task.sh --task pegboard --scene B
bash open_task.sh --task pegboard --scene C
bash run_task.sh --task pegboard --persona A --mode simulate --steps 240 --report outputs/pegboard_A.json
```

Task number `45` is an alias for `pegboard`. Directly open `scenes/tool_pegboard_setup_g1.usda` for the common initial scene, `scenes/tool_pegboard_setup.usda` for the environment without G1, and `scenes/goal_A.usda`, `goal_B.usda`, or `goal_C.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives the active persona, exact hook and tool poses, hook assignments, tool masses, usage frequency, workflow ranks, pointed-end axes, and G1 joint state. Its `step(observation, dt)` returns named joint-position targets in radians. Gravity is disabled for the hooks and tools to model pegboard retention after placement; insertion, latching, and contact sensing are not simulated. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the five USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and physics-settled A/B/C goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations. The captures and settling tests were produced with Isaac Sim 5.1.0.0, while the package targets Isaac Sim 6.0 and retains a 5.1-compatible runner.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.

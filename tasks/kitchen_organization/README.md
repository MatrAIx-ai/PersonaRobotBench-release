# Task 6: Personalized Kitchen Organization

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/kitchen_organization_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/kitchen_organization_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/kitchen_organization_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/kitchen_organization_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#kitchen_organization)

From the repository root: `bash open_task.sh --task 6 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Kitchen initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same kitchen USD scene and receive the exact instruction **“Organize my kitchen counter.”** The persona supplied to the task adapter changes the goal:

- **User A:** Put the spatula and ladle upright in the holder next to the stove. Arrange spices left to right as Basil, Cumin, Paprika.
- **User B:** Put the spatula and ladle horizontally in the open drawer. Arrange spices left to right from most to least used: Paprika, Basil, Cumin.

The jars’ names and frequency ranks are in `config/task.json` and the policy observation. The initial scene contains both utensils on the counter, all three spices in a staging row, an empty holder, and an empty open drawer. Neither persona is encoded into the initial USD.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task kitchen
bash open_task.sh --task kitchen --scene A
bash open_task.sh --task kitchen --scene B
bash run_task.sh --task kitchen --persona A --mode simulate --steps 240 --report outputs/kitchen_A.json
```

Task number `6` is an alias for `kitchen`. Directly open `scenes/kitchen_organization_g1.usda` for the common initial scene, `scenes/kitchen_organization.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, object labels and frequency ranks, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. The objects have rigid-body mass and collision; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

The evaluator checks that **both** utensils are in the preferred storage fixture with the correct orientation and support height, all three spices are upright on the rack, and their left-to-right order follows the current persona. It also rejects overlapping objects. The runtime score additionally requires movable objects to settle. The drawer is already open and fixed; opening it is outside this task version. Colored labels help distinguish the simplified rigid spice jars; granular spices and cooking are not simulated. The scene cameras support viewing and RGB capture, but robot sensor streams are not configured.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.

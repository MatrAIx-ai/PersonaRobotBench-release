# Shared task scenes

Scene sets place selected existing tasks in a common physical environment. The task packages remain under [`tasks/`](../tasks/README.md), with their original instructions, persona cases and scoring rules.

| Scene | Tasks | Persona cases | Guide |
|---|---|---|---|
| Persona Cafe | 2, 5, 9, 11, 26, 79 | 12 | [Launch, interact, connect a policy and reproduce checks](cafe/README.md) |

![Persona Cafe](cafe/previews/overview.jpg)

After [installing Isaac Sim](../docs/running_tasks.md), run from the repository root:

```bash
bash run_scene_set.sh --station coffee --persona A
```

The cafe provides one G1, six stations and three task sets. Each station runs as an independent episode; switching stations resets the room and places the robot's fixed mount at the new station. Continuous navigation and carrying objects between tasks are not implemented.

Each scene directory contains its manifest, builder, composed USD, previews and validation evidence. The shared [runtime](runtime.py) maps measured state back into the source task frame for scoring. Adding a station requires explicit runtime and evaluator support; a USD reference alone does not provide a working task.

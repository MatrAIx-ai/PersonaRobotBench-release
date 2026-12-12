# Task100 v2 scene previews

[Full-resolution PNG](overview.png) · [Preview JPG](overview.jpg) · [Individual images](scenes/) · [Source selection](selection.json) · [Build manifest](manifest.json) · [Capture provenance](capture-provenance.json)

![All 100 tasks with their own furnished initial scenes](overview.jpg)

The 10×10 grid covers the 100 registered tasks in ID order and all 217 task-local persona cases. It uses the same 100 WebP images as the [website gallery](https://matraix-ai.github.io/PersonaRobotBench-website/#tasks). Open the 6400×4840 PNG to inspect individual task titles. The JPG is 3200×2420.

Each tile is a static initial-scene render. The OpenUSD Storm captures use the authored room contexts, restored source textures and render-session material adapters for the original G1 finish and linear surface textures. [Capture provenance](capture-provenance.json) records the asset revision, scene and texture checksums, renderer and final image hashes.

## Rebuild the grid

From the full checkout, with Pillow and DejaVu Sans installed:

```bash
python3 scripts/build_task_overview_100.py
```

The script verifies task IDs, folder bindings and source image hashes, then assembles the grid on CPU. It writes the PNG, JPG and build manifest. The manifest logs tile geometry, source hashes and output hashes. Its `source_main` points to the source asset revision.

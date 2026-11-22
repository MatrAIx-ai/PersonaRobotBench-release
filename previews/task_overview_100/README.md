# Overview of all 100 release tasks

[Full-resolution PNG](overview.png) · [README preview JPG](overview.jpg) · [Source selection](selection.json) · [Build manifest](manifest.json)

![All 100 tasks with their own scene backgrounds](overview.jpg)

The **10×10 grid** covers registered task IDs **1–100**, in ascending row order, with **217 task-local persona cases**. Each tile uses that task's own scene or background: **85 published furnished initial views** and **15 independently maintained native scenes**. Replaced task slots use the current registered package. No backup tasks above 100 are included.

The PNG is 6400×4840 pixels; the lighter JPG is 3200×2420 pixels. Open the PNG to inspect individual tasks and labels. Titles follow the task configs, with the repeated “Personalized” prefix omitted for space; full titles and source files are preserved in the manifest.

## What the images show

These are **static reference previews**, not robot rollouts or completion evidence. Existing gallery captures can predate current geometry edits. The selection records renderer, exact source image hash, background scene, crop, and capture/source-version audit for every tile.

99 images are Isaac Sim captures; Task 21 uses a Blender Cycles render. Tasks 14, 25, 30, 33, 34, 51 and 89 have freshly captured native room contexts, including meeting, document, workshop and inspection environments. These visual layers are loaded by the native runtime as well as the renderer, without changing task physics or cameras. See [background contexts and runtime checks](../../docs/background_contexts.md). The other independently maintained native scenes retain their authored environments.

All images retain their source aspect ratio. Furnished previews use the same normalized workspace crop as the existing 20-task showcase; native previews use their full frame with letterboxing when needed. Labels are added only to this overview; the grid generator does not alter the source captures.

## Rebuild

Run from the full benchmark repository root with Pillow and DejaVu Sans fonts available:

```bash
python3 scripts/build_task_overview_100.py
```

The script checks IDs 1–100, current folder bindings and all source hashes before drawing. It produces the PNG, JPG and `manifest.json` sequentially on CPU. No simulator, GPU or model API is used. `selection.json` controls the per-task source and crop; update its expected hash when replacing a source preview.

The manifest includes task IDs, names, persona counts, tile geometry, renderers, source hashes and output hashes. `source_main` is the benchmark snapshot used to prepare the source selection, rather than the generated-artifact commit.

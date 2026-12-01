# Furnished task backgrounds

The **85 packages in this shared background scope** have furnished initial and configured persona layers. The original task scenes are composed underneath visual room scenery appropriate to a home, office, studio, service area or workshop. Added furnishings are visual only; task objects and physics remain in their original layers.

Packages with independently maintained previews use their task-local scene images. Open these tasks without `--home`; [task_scope.py](task_scope.py) records the scope, and the [task index](../docs/tasks.md) links their previews.

The [historical furnished overview](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/backup_tasks/home_backgrounds/previews/4k/overview.jpg) includes backup designs. The [backup background archive](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/backup_tasks/home_backgrounds/README.md) retains their scenes, original images and capture records.

The [4K gallery and task index](previews/4k/README.md) links all **269 3840 × 2160 images**. Open the [HTML gallery](previews/4k/index.html) locally for search and side-by-side persona views. Each covered package README also embeds its initial background preview.

## Open a furnished task

Task packages now live in [`../tasks/`](../tasks/). Background layers and gallery links use that location. The [directory relocation record](task_directory_relocation.json) verifies that the USD edits only changed asset paths; the published images and capture-time source hashes were retained. No backgrounds were rerendered during this move. The previously changed beverage-selection robot layer still differs from its original capture hash and is reported as such by the publication check.

From the repository root:

```bash
bash open_task.sh --task 13 --home
bash open_task.sh --task 46 --home --scene B
bash open_task.sh --task 96 --home --scene C
bash run_task.sh --task 100 --home --persona A --mode inspect
```

The furnished viewer accepts any task number or alias covered by this package. Each `<folder>_home_initial.usda` or `<folder>_home_<persona>.usda` includes the matching original task layout and robot. `--home` also works with `run_task.sh` for policy rollouts. Static preview images show authored initial/reference layouts; they do not establish successful physical task execution.

## Resolution and provenance

Individual published views are encoded from actual Isaac Sim RTX RGB captures as JPEG quality 95 with 4:4:4 sampling, without resizing, cropping or retouching. JPEG encoding is lossy. Original lossless PNGs remain in ignored local `outputs/background_4k_review/` directories. The [publication manifest](previews/4k/manifest.json) records original and published image hashes, renderer and camera settings, reviewed source layers, external texture hashes, and the encoding operation. Labeled overview/contact sheets are explicitly resized derivatives.

Renderer settings are recorded per image. DLSS Quality reconstructs the 4K output inside the renderer for 269 retained views; these are not native-resolution ray samples. Published individual images are not resized after capture.

Floor, wood and stone surfaces use 4K PBR maps; the window image is 8K and HDR lighting is 4K. The upgraded assets are listed in [hd_texture_sources.json](hd_texture_sources.json), including their original licenses and resolutions. Wall paint uses procedural solid colors. Retained older assets are recorded separately in [texture_sources.json](texture_sources.json). Texture quality and output image dimensions are recorded independently.

## Rebuild and validate

The original builders are `build_home_rooms.py`, `build_kitchen_home.py`, `make_home_layouts.py` and `build_new_task_rooms.py`. `build_missing_backgrounds.py` covers the remaining in-scope packages; `upgrade_background_materials.py` applies the shared HD materials. Rendering and publication are separate so only visually reviewed captures become published previews.

```bash
bash scripts/usd_python.sh home_backgrounds/validate_backgrounds.py
bash scripts/isaac_python.sh home_backgrounds/render_backgrounds.py
python3 home_backgrounds/publish_hd_previews.py --manifest outputs/background_4k_review/<run>/manifest.json
python3 home_backgrounds/publish_hd_previews.py --check
```

Publication and publication checks require Python with Pillow; they do not launch Isaac Sim or require a GPU.

The render command processes all tasks in this background scope sequentially, starting a fresh Isaac Sim process for each task's 3–4 layouts. Images, child logs/checkpoints, and an aggregate manifest are kept beneath one unique output directory. A one-task command such as `--task 98` runs that package directly; `--layout initial` or a configured persona selects individual views for a retry. Capturing never marks a view visually reviewed, and publication requires the completed visual review. `--dry-run` writes a complete plan without launching the simulator.

The default backend copies the viewport's RGB buffer after at least 30 render warmup frames. Grid, axes, selection highlights and HUD overlays are hidden, and the timeline remains paused. Each image records its actual backend and renderer settings; `--capture-backend replicator` retains the alternate Replicator path for reproducing earlier captures.

The [background composition and clearance report](../validation/home_backgrounds_report.json) checks the delivered scene layers. Publication validates all source-image, scene, composed-layer and texture hashes before writing files. The [publication report](../validation/background_4k_publication_report.json) can be regenerated from a clone without local capture outputs. It checks all image dimensions/hashes, source dependencies, package coverage, and README/gallery links.

## Historical previews

Older images remain available for comparison: [original twelve furnished layouts](previews/all_tasks_home.png), [original initial contact sheet](previews/all_twelve_home_contact_sheet.png), [original capture record](previews/all_twelve_render_manifest.json), and [tasks 46–65 capture record](previews/new_tasks_home_manifest.json). These predate the upgraded backgrounds and 4K capture set; use the current gallery above for the delivered backgrounds.

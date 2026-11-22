# Reproduce Task 82

From the repository root, use the existing USD and Isaac Sim launchers:

```bash
bash tasks/masonry_workbench/run_worksite.sh build
bash tasks/masonry_workbench/run_worksite.sh preview
bash tasks/masonry_workbench/run_worksite.sh physics
```

The script uses the same installation discovery as `scripts/usd_python.sh` and
`scripts/isaac_python.sh`. Set `USD_PYTHON` to a Python with `pxr` when needed;
set `ISAACSIM_PYTHON` to your Isaac Python executable or launcher, or set
`ISAACSIM_ROOT` to an Isaac Sim binary installation. Without `TASK82_GPU`, Isaac
uses its normal GPU selection. Set `TASK82_GPU` to a physical GPU index to pin a
run to that single GPU. An Isaac installation and NVIDIA GPU are required for
preview, physics and GUI runs; offline building only needs USD Python.

## Configured dual-5080 installation

Project: `/home/test/pengyi/PersonaRobotBench`

Runtime and assets stay under `/home/test/pengyi`. The Isaac Sim environment is
separate from the small USD authoring environment. No driver replacement or
system-wide Python installation is required.

From the Mac:

```bash
ssh dual-5080
cd /home/test/pengyi/PersonaRobotBench
export USD_PYTHON=/home/test/pengyi/venvs/usd/bin/python
export ISAACSIM_PYTHON=/home/test/pengyi/scripts/isaac_python.sh
export TASK82_GPU=1
bash tasks/masonry_workbench/run_worksite.sh build
bash tasks/masonry_workbench/run_worksite.sh preview
bash tasks/masonry_workbench/run_worksite.sh physics
```

`preview` renders the shared initial scene and both persona references, using
Overview and TopDown cameras. Each run writes a new manifest and gallery under
`outputs/task82_worksite/`. `physics` simulates 240 steps from each of the three
authored layouts and writes reports and screenshots under
`outputs/task82_physics/`. These are settling checks, not a task-solving policy.

The example above selects physical GPU 1. Set `TASK82_GPU=0` to select the
other GPU explicitly. GUI inspection requires a desktop session on dual-5080:

```bash
bash tasks/masonry_workbench/run_worksite.sh gui
```

The package's `previews/` contains the reviewed RGB renders copied back from
Isaac Sim. Generated scene files are in `scenes/`, and all custom construction
geometry is reproduced by `worksite_scene.py`. G1 remains a relative reference
to `tasks/shared_desk/assets/vendor/`; keep that directory with this package.

The static worker, installed wall tiles and construction supplies communicate
the setting. The movable objects and evaluation remain the original two tiles,
trowel and material box, with adjusted coordinates for the smaller bench.

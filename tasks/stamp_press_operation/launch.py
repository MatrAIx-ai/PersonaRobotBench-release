"""Launch a Python entry point in the repository's Isaac Sim environment with one pinned GPU.

GPU selection happens before SimulationApp construction (PERSONABENCH_GPU). Arguments
after the script are passed verbatim to that script. The common launcher for every task
is scripts/isaac_python.sh (ISAACSIM_PYTHON / ISAACSIM_ROOT / .venv-isaacsim); use this
helper when a specific device index is required on a shared machine.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("script", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be non-negative")
    script = args.script.resolve()
    if not script.is_file():
        parser.error(f"Script does not exist: {script}")
    configured_python = os.environ.get("ISAACSIM_PYTHON")
    configured_root = os.environ.get("ISAACSIM_ROOT")
    python = (Path(configured_python).expanduser().absolute() if configured_python else
              Path(configured_root).expanduser().resolve() / "python.sh" if configured_root else
              ROOT / ".venv-isaacsim/bin/python")
    if not python.is_file():
        parser.error("Run bash install_isaacsim.sh, or set ISAACSIM_PYTHON / ISAACSIM_ROOT.")
    if os.environ.get("PERSONABENCH_ISAAC_LAUNCH") != "1":
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PERSONABENCH_ISAAC_LAUNCH"] = "1"
        env["PERSONABENCH_GPU"] = str(args.gpu)
        # The isolated installation is used under the user's installation request.
        # NVIDIA's license is available in the installed isaacsim package.
        env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        os.execve(str(python), [str(python), "-B", str(Path(__file__).resolve()),
                               "--gpu", str(args.gpu), str(script), *args.arguments], env)
    from isaacsim import SimulationApp
    SimulationApp.DEFAULT_LAUNCHER_CONFIG.update(
        active_gpu=args.gpu, physics_gpu=args.gpu, multi_gpu=False,
        enable_crashreporter=False,
    )
    sys.path[:0] = [str(ROOT), str(ROOT / "tasks")]
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *args.arguments]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()

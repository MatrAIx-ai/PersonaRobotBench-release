#!/usr/bin/env python3
"""Check prerequisites or replay one V2D dual Sharpa sequence in Isaac Sim 6."""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_robot_bench.bridges.video_to_data.adapter import V2DAdapter
from persona_robot_bench.bridges.isaac.adapter import IsaacAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2d-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--object-urdf", type=Path, help="Complete source URDF for an articulated object")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--steps", type=int, help="Optional frame cap; default replays the complete sequence")
    args = parser.parse_args()
    adapter = V2DAdapter(args.v2d_root, args.python)
    if args.motion:
        result = IsaacAdapter(adapter).replay(args.motion, args.output, args.steps, args.object_urdf)
    else:
        # Inspect the selected runtime, not whichever interpreter launches this script.
        probe = adapter.run([adapter.python, "-c", "import importlib.util; assert importlib.util.find_spec('isaacsim'); print('Isaac package located; startup not tested')"],
                            args.output / "isaac_import.log", timeout=60)
        result = {"status": "PARTIAL" if probe["returncode"] == 0 else "FAIL",
                  "probe": probe, "docker_available": bool(shutil.which("docker")),
                  "retargeted_sequences": [], "isaac_loaded": False, "replay_succeeded": False,
                  "reason": "Prerequisite probe only; no retargeted motion supplied"}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Validate and attempt the single acquired ARCTIC sequence using native V2D.

Run with the loader venv. A source-data check is never reported as retarget or
Isaac success. Each attempt writes to a fresh directory and preserves raw data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np


def inspect(hmd: Path) -> dict:
    ds = hmd / "arctic"
    prefix = ds / "dataset/s7/box_grab_01"
    hand_file = prefix.with_suffix(".mano.npy")
    object_file = prefix.with_suffix(".object.npy")
    # The selected file comes from a pinned, documented author source. Original
    # ARCTIC stores the nested hand dictionary in a NumPy object array.
    hands = np.load(hand_file, allow_pickle=True).item()
    obj = np.load(object_file, allow_pickle=False)
    n = len(obj)
    assert obj.shape == (n, 7) and n > 1 and np.isfinite(obj).all()
    fields = {}
    for side in ("left", "right"):
        fields[side] = {}
        for name, shape in (("rot", (n, 3)), ("pose", (n, 45)),
                            ("trans", (n, 3)), ("shape", (10,))):
            value = np.asarray(hands[side][name])
            assert value.shape == shape and np.isfinite(value).all(), (side, name)
            fields[side][name] = {"shape": list(value.shape), "finite": True}
        fitting_error = np.asarray(hands[side]["fitting_err"])
        assert len(fitting_error) == n and np.isfinite(fitting_error).all()
        fields[side]["fitting_err"] = {"shape": list(fitting_error.shape), "finite": True}
    urdf = ds / "object_assets/urdfs/arctic/box.urdf"
    model = mujoco.MjModel.from_xml_path(str(urdf))
    data = mujoco.MjData(model)
    jid, bid = model.joint("rotation").id, model.body("top").id
    qindex = model.jnt_qposadr[jid]
    # Exercise object FK over the full source sequence, not just URDF parsing.
    positions = []
    for angle in obj[:, 0]:
        data.qpos[qindex] = float(angle)
        mujoco.mj_forward(model, data)
        assert np.isfinite(data.xpos).all() and np.isfinite(data.xmat).all()
        positions.append(data.xpos[bid].tolist())
    models = [hmd / "mano/models" / f"MANO_{side}.pkl" for side in ("LEFT", "RIGHT")]
    return {
        "sample_id": "s7/box_grab_01", "source_subject_id": "s7",
        "semantic_action": "grab", "object": "box", "frames": n,
        "hand_fields": fields, "object_shape": list(obj.shape),
        "source_files": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in (hand_file, object_file)],
        "source_parameters": "PASS", "object_urdf_and_full_sequence_fk": "PASS",
        "mujoco_version": mujoco.__version__, "object_fk_frames": len(positions),
        "object_top_body": int(bid), "object_rotation_joint": int(jid),
        "missing_mano_models": [str(p) for p in models if not p.is_file()],
        "body_motion": "not included in this author-distributed example",
        "human_fk": "NOT_RUN", "retarget": "NOT_RUN", "isaac_replay": "NOT_RUN",
    }


def run(command: list[str], log: Path, cwd: Path) -> dict:
    with log.open("w") as out:
        out.write("command_json=" + json.dumps(command) + "\n")
        out.flush()
        completed = subprocess.run(command, cwd=cwd, stdout=out, stderr=subprocess.STDOUT)
    return {"command": command, "returncode": completed.returncode, "log": str(log)}


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hmd", type=Path, default=repo / "data/v2d/direct3d_first/human_motion_data")
    parser.add_argument("--v2d-root", type=Path, default=repo.parent / "video_to_data")
    parser.add_argument("--loader-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--retarget-python", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--load", action="store_true")
    parser.add_argument("--retarget", action="store_true")
    parser.add_argument("--device", default="cpu", help="Retarget tensor device; IK itself runs on CPU")
    args = parser.parse_args()
    if args.retarget and (not args.load or not args.retarget_python):
        parser.error("--retarget requires --load and --retarget-python")
    hmd = args.hmd.resolve()
    args.v2d_root = args.v2d_root.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output or (repo / "data/v2d/direct3d_first/attempts" / stamp)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = inspect(hmd)
    result["timestamp_utc"] = stamp
    result["v2d_revision"] = subprocess.check_output(
        ["git", "-C", str(args.v2d_root), "rev-parse", "HEAD"], text=True).strip()
    result["output"] = str(output.resolve())
    commands = [str(args.loader_python.absolute()), "-m", "v2d.task_library_loader.lib.arctic_loader",
                "--dataset_root", str(hmd / "arctic/dataset"),
                "--object_model_root", str(hmd / "arctic/object_assets/urdfs/arctic"),
                "--mesh_dir", str(hmd / "arctic/object_assets/meshes/arctic"),
                "--mano_model_dir", str(hmd / "mano"),
                "--output_dir", str(output / "arctic_loaded"),
                "--sequence_id", "dataset_s7_box_grab_01", "--max_sequences", "1", "--save"]
    result["native_loader_command"] = commands
    if args.load:
        record = run(commands, output / "loader.log", args.v2d_root / "reconstruction")
        partitions = list((output / "arctic_loaded").rglob("*.parquet"))
        result["load_attempt"] = record
        result["human_fk"] = "PASS" if record["returncode"] == 0 and partitions else "FAIL"
        result["loaded_partitions"] = [str(p) for p in partitions]
        if result["human_fk"] == "PASS" and args.retarget:
            command = [str(args.retarget_python.absolute()),
                       str(args.v2d_root / "robotic_grounding/scripts/retarget/arctic_to_sharpa.py"),
                       "--input_dir", str(output / "arctic_loaded"),
                       "--output_dir", str(output / "processed"),
                       "--sequence_id", "dataset_s7_box_grab_01", "--max_sequences", "1",
                       "--device", args.device, "--save"]
            record = run(command, output / "retarget.log", args.v2d_root / "robotic_grounding")
            parts = list((output / "processed").rglob("*.parquet"))
            result["retarget_attempt"] = record
            # Artifact existence is necessary but actual IK/schema audit remains
            # required before declaring that a sequence is replay-ready.
            result["retarget"] = "PARTIAL_REQUIRES_AUDIT" if record["returncode"] == 0 and parts else "FAIL"
            result["retargeted_partitions"] = [str(p) for p in parts]
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 1 if result["human_fk"] == "FAIL" or result["retarget"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())

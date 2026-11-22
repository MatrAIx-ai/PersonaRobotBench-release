#!/usr/bin/env python3
"""Run fresh V2D IK from the released tissue-box human/object motion fields.

This is a native retargeting smoke test from an NVIDIA-reconstructed example,
not a new RGB reconstruction or a GRAB/ARCTIC result. Existing robot trajectories
are removed from the input and never fed to the solver.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from robotic_grounding.retarget.data_logger import ManoSharpaData, SHARPA_FIELDS


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def value_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2d-root", type=Path, default=repo.parent / "video_to_data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    assets = args.v2d_root / "robotic_grounding/source/robotic_grounding/robotic_grounding/assets"
    source_root = assets / "human_motion_data/ego_recon/processed"
    partition = source_root / "sequence_id=tissue_box_simple/robot_name=sharpa_wave"
    source_files = list(partition.glob("*.parquet"))
    assert len(source_files) == 1, source_files
    source_hash = sha256(source_files[0])
    source = ManoSharpaData.from_parquet(str(partition))
    values = source.to_dict()
    retained_before = {k: value_hash(v) for k, v in values.items()
                       if k.startswith("mano_") or k.startswith("object_")}
    removed = []
    for name, _, _, _ in SHARPA_FIELDS:
        values[name] = []
        removed.append(name)
    # These metadata describe the output embodiment, not source robot motion.
    values["mano_to_robot_scale"] = None
    mapped_paths = {}
    for field in ("object_mesh_paths", "object_urdf_paths"):
        old = values[field]
        values[field] = [str((source_root / Path(p).name).resolve()) for p in old]
        assert all(Path(p).is_file() for p in values[field]), values[field]
        mapped_paths[field] = {"source": old, "local": values[field]}
    n = len(values["mano_right_joints"])
    for side in ("left", "right"):
        for suffix, shape in (("joints", (n, 21, 3)), ("joints_wxyz", (n, 21, 4))):
            array = np.asarray(values[f"mano_{side}_{suffix}"])
            assert array.shape == shape and np.isfinite(array).all()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or repo / "data/v2d/direct3d_demo/attempts" / stamp
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    loaded_root, processed_root = output / "loaded", output / "processed"
    stripped = ManoSharpaData(**values)
    stripped.save_to_parquet(str(loaded_root), partition_cols=["sequence_id", "robot_name"])
    reread = ManoSharpaData.from_parquet(str(loaded_root))
    assert all(getattr(reread, name) == [] for name in removed)
    retained_after = {k: value_hash(v) for k, v in reread.to_dict().items()
                      if k in retained_before and k not in mapped_paths}
    assert all(retained_before[k] == v for k, v in retained_after.items())
    result = {
        "timestamp_utc": stamp, "source_dataset": "NVIDIA V2D Ego Reconstruction Retargeting Sample",
        "source_sequence": source.sequence_id, "user_id": None,
        "source_user_id_available": False,
        "source_type": "author-released previously reconstructed human/object motion",
        "source_file": str(source_files[0]), "source_sha256": source_hash,
        "license": "CC-BY-4.0", "source_datacard": str(source_root.parent / "datacard.md"),
        "v2d_revision": subprocess.check_output(["git", "-C", str(args.v2d_root), "rev-parse", "HEAD"], text=True).strip(),
        "source_frames": n, "fps": source.fps,
        "removed_robot_fields": removed, "removed_robot_fields_verified_empty": True,
        "human_object_values_preserved": True, "retained_field_hashes": retained_after,
        "asset_path_mapping": mapped_paths,
        "raw_rgb_reconstruction": "NOT_RUN", "body_reconstruction": "NOT_PRESENT",
        "robot_embodiment": "dual floating Sharpa Wave hands", "isaac_replay": "NOT_RUN",
        "output": str(output), "retarget": "RUNNING",
    }
    command = [sys.executable, str(args.v2d_root / "robotic_grounding/scripts/retarget/ego_recon_to_sharpa.py"),
               "--input_dir", str(loaded_root), "--output_dir", str(processed_root),
               "--sequence_id", source.sequence_id, "--max_sequences", "1", "--device", args.device,
               "--mano_to_robot_scale", "1.2", "--save"]
    result["command"] = command
    result_path = output / "result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(output), "frames": n, "retarget": "STARTED"}), flush=True)
    start = time.monotonic()
    with (output / "retarget.log").open("w") as log:
        log.write("command_json=" + json.dumps(command) + "\n")
        log.flush()
        proc = subprocess.run(command, cwd=args.v2d_root / "robotic_grounding", stdout=log, stderr=subprocess.STDOUT)
    result["elapsed_seconds"] = time.monotonic() - start
    result["returncode"] = proc.returncode
    result["retarget"] = "FAIL"
    if proc.returncode == 0:
        new = ManoSharpaData.from_parquet(str(processed_root))
        audit = {}
        for side in ("right", "left"):
            for field, shape in (("wrist_position", (n, 3)), ("wrist_wxyz", (n, 4)), ("finger_joints", (n, 22))):
                array = np.asarray(getattr(new, f"robot_{side}_{field}"))
                assert array.shape == shape and np.isfinite(array).all(), (side, field, array.shape)
            q = np.asarray(getattr(new, f"robot_{side}_wrist_wxyz"))
            assert np.allclose(np.linalg.norm(q, axis=-1), 1, atol=1e-4)
            iterations = np.asarray(getattr(new, f"robot_{side}_num_optimization_iterations"))
            assert iterations.shape == (n,) and (iterations > 0).all()
            audit[side] = {"frames": n, "finite_robot_values": True,
                           "unit_wrist_quaternions": True,
                           "total_ik_iterations": int(iterations.sum()),
                           "max_ik_iterations_per_frame": int(iterations.max())}
        assert new.object_root_position == source.object_root_position
        assert new.object_body_wxyz == source.object_body_wxyz
        assert sha256(source_files[0]) == source_hash
        result["retarget"] = "PASS"
        result["audit"] = audit
        result["source_file_unchanged"] = True
        result["object_motion_unchanged"] = True
        result["processed_files"] = [{"path": str(p), "sha256": sha256(p)} for p in processed_root.rglob("*.parquet")]
        result["limitations"] = ["IK target convergence and contact quality require separate review.",
                                 "This is a new retarget of released 3D data, not newly reconstructed RGB.",
                                 "There is no released persistent participant ID for this example."]
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("output", "retarget", "returncode", "elapsed_seconds")}, indent=2), flush=True)
    return 0 if result["retarget"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

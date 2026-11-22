"""Audit frozen model inputs against measured native robot trajectories."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from persona_robot_bench.gr00t_n17.policy import JOINT_GROUPS, wrist_state  # noqa: E402
from persona_robot_bench.kinematics import KinematicModel  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
out = args.out.resolve()
plan = json.loads((out / "plan.json").read_text())
rows = []
for slot in plan["slots"]:
    report = out / "episodes" / slot["slot_id"] / "report.json"
    if not report.exists():
        continue
    value = json.loads(report.read_text())
    if value.get("status") != "completed":
        continue
    directory = report.parent
    with np.load(directory / "robot_motion.npz", allow_pickle=False) as archive:
        names = archive["joint_names"].tolist()
        q = archive["joint_positions_rad"].copy()
        times = archive["time_s"].copy()
    model = KinematicModel.load(directory / "kinematics.json")
    errors = []
    checked = 0
    maximum_wrist_error = 0.0
    for i in range(value["model_inferences"]):
        # Derived from the successful native clock and frozen 30 Hz / eight-step prefix.
        derived_time = (20 + i * 8) / 30
        tick = round(derived_time / value["physics_dt"])
        if abs(times[tick] - derived_time) > 1e-8:
            errors.append({"call": i, "clock": "mismatch"})
        observation = {
            "robot": {"joint_names": names, "joint_positions_rad": q[tick].tolist()}
        }
        with np.load(
            directory / "policy/inferences" / f"sensors_{i:05d}.npz", allow_pickle=False
        ) as sensors:
            for group, joints in JOINT_GROUPS.items():
                if not np.array_equal(
                    sensors["state." + group][0, 0],
                    q[tick, [names.index(n) for n in joints]],
                ):
                    errors.append({"call": i, "joint_group": group})
            for side in ["left", "right"]:
                error = float(
                    np.max(
                        np.abs(
                            sensors[f"state.{side}_wrist_eef_9d"][0, 0]
                            - wrist_state(model, observation, side)
                        )
                    )
                )
                maximum_wrist_error = max(maximum_wrist_error, error)
                if error > 5e-7:
                    errors.append({"call": i, "wrist": side, "error": error})
        checked += 1
    rows.append(
        {
            "slot": directory.name,
            "checked_inferences": checked,
            "joint_state_match": "bit exact" if not errors else "mismatch",
            "maximum_wrist_reconstruction_error": maximum_wrist_error,
            "errors": errors,
        }
    )
result = {
    "scope": "independent read-only audit of completed model sensor states against measured robot trajectories",
    "clock_note": "Inference times here are explicitly derived from frozen sample/control periods and verified native clocks; these are not newly claimed sensor timestamps.",
    "episodes": len(rows),
    "inferences": sum(v["checked_inferences"] for v in rows),
    "passed": len(rows) == len(plan["slots"]) and all(not v["errors"] for v in rows),
    "audit_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "rows": rows,
}
(out / "sensor_feedback_audit.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: v for k, v in result.items() if k != "rows"}))

if not result["passed"]:
    raise SystemExit(1)

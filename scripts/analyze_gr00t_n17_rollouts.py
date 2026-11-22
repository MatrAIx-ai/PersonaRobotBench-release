"""Describe measured rollout tracking and failed native checks without rescoring."""

import argparse
import hashlib
import json
import statistics
import collections
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
out = args.out.resolve()
plan = json.loads((out / "plan.json").read_text())
rows = []
failed = collections.Counter()
for slot in plan["slots"]:
    d = out / "episodes" / slot["slot_id"]
    p = d / "report.json"
    if not p.exists():
        continue
    v = json.loads(p.read_text())
    if v.get("status") != "completed":
        continue
    with np.load(d / "robot_motion.npz", allow_pickle=False) as z:
        q = z["joint_positions_rad"]
        t = z["commanded_targets_rad"]
        row = {
            "slot": slot["slot_id"],
            "wall_elapsed_s": v["wall_elapsed_s"],
            "physical_steps": v["physics_steps"],
            "model_inferences": v["model_inferences"],
            "measured_joint_target_rmse_rad": float(np.sqrt(np.mean((q - t) ** 2))),
            "maximum_measured_joint_excursion_rad": float(np.max(np.ptp(q, axis=0))),
        }
    score = json.loads((d / "native_score.json").read_text())
    for key, value in score.get("checks", {}).items():
        if value is False:
            failed[key] += 1
    rows.append(row)
result = {
    "scope": "Read-only descriptive diagnostics; this is not a substitute success metric or a causal attribution of failures.",
    "episodes": len(rows),
    "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "wall_median_s": statistics.median(v["wall_elapsed_s"] for v in rows)
    if rows
    else None,
    "failed_native_check_counts": dict(failed.most_common()),
    "rows": rows,
}
(out / "rollout_diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
print(
    json.dumps(
        {
            k: v
            for k, v in result.items()
            if k not in ("rows", "failed_native_check_counts")
        }
    )
)

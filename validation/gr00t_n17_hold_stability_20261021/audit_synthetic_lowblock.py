"""Read-only evidence audit for exploratory prompt/control trials."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path('/dev/shm/personarobotbench_gr00t_20261019/repo')
sys.path.insert(0, str(ROOT))
from persona_robot_bench.gr00t_n17.policy import JOINT_GROUPS, wrist_state  # noqa: E402
from persona_robot_bench.kinematics import KinematicModel  # noqa: E402
from persona_robot_bench.gr00t_n17.wire import atomic_json, file_sha256  # noqa: E402


def audit(out):
    plan = json.loads((out / "plan.json").read_text())
    plan["trials"] = [t for t in plan["trials"] if not t.get("no_action",False)]
    rows = []
    for trial in plan["trials"]:
        trial = {"task": 2, "persona": "B", "seed": 100, "seconds": 30.0, "execute_steps": 8, "target_rate_rad_s": 2.0, **trial}
        d = out / "episodes" / trial["id"]
        v = json.loads((d / "report.json").read_text())
        errors = []
        for key, expected in [
            ("task_id", trial["task"]),
            ("persona", trial["persona"]),
            ("seed", trial["seed"]),
            ("seconds", trial["seconds"]),
            ("benchmark_commit", plan.get("benchmark_commit", plan.get("base_commit"))),
        ]:
            if v.get(key) != expected:
                errors.append("report identity: " + key)
        if v["policy_parameters"] != {
            "tool_y_deg": trial.get("tool_y_deg",0.0),
            "action_mode": trial.get("action_mode","joint"),
            "execute_steps": trial["execute_steps"],
            "target_rate_rad_s": trial["target_rate_rad_s"],
        }:
            errors.append("control parameters")
        if v.get("status") != "completed" or not v.get("model_actions_applied"):
            errors.append("not completed with actuation")
        if json.loads((d / "process_exit.json").read_text())["returncode"] != 0:
            errors.append("process exit")
        if abs(v["measured_physics_elapsed_s"] - trial["seconds"]) > 1e-6:
            errors.append("native clock")
        score = json.loads((d / "native_score.json").read_text())
        if score["success"] != v["native_task_success"]:
            errors.append("native score mismatch")
        for name, sha in v["evidence_sha256"].items():
            if file_sha256(d / name) != sha:
                errors.append("evidence hash: " + name)
        receipt = json.loads((d / "policy/inferences/model_receipt.json").read_text())
        if receipt["model_revision"] != "2fc962b973bccdd5d8ce4f67cc63b264d6886495":
            errors.append("model changed")
        with np.load(d / "overview_frames.npz", allow_pickle=False) as z:
            capture_times = z["time_s"]
            if abs(capture_times[0]) > 1e-8 or abs(capture_times[-1] - trial["seconds"]) > 1e-8 or not np.all(np.diff(capture_times) > 0):
                errors.append("observer timestamps")
        if "layout" in trial:
            layout = json.loads(Path(trial["layout"]).read_text())
            initial = json.loads((d / "initial_object_state.json").read_text())
            for name, position in layout["initial_positions"].items():
                if np.linalg.norm(np.asarray(initial[name]["position"]) - position) > .005:
                    errors.append("synthetic initial layout mismatch")
        model = KinematicModel.load(d / "kinematics.json")
        with np.load(d / "robot_motion.npz", allow_pickle=False) as z:
            names = z["joint_names"].tolist()
            q = z["joint_positions_rad"].copy()
            times = z["time_s"].copy()
            targets = z["commanded_targets_rad"].copy()
        active = [n for ns in JOINT_GROUPS.values() for n in ns]
        ids = [names.index(n) for n in active]
        maximum_rate = float(
            np.max(np.abs(np.diff(targets[:, ids], axis=0))) / v["physics_dt"]
        )
        if maximum_rate > trial["target_rate_rad_s"] + 1e-4:
            errors.append("target rate exceeded")
        worst_wrist = 0.0
        for i in range(v["model_inferences"]):
            folder = d / "policy/inferences"
            receipt = json.loads((folder / f"inference_{i:05d}.json").read_text())
            if receipt["instruction"] != trial["prompt"]:
                errors.append(f"prompt {i}")
            if receipt["inference_seed"] != (trial["seed"] + i) % (2**31):
                errors.append(f"seed {i}")
            for kind in ["sensors", "actions"]:
                if (
                    file_sha256(folder / receipt[kind + "_file"])
                    != receipt[kind + "_sha256"]
                ):
                    errors.append(f"{kind} hash {i}")
            derived_time = (20 + i * trial["execute_steps"]) / 30
            tick = round(derived_time / v["physics_dt"])
            if abs(times[tick] - derived_time) > 1e-8:
                errors.append(f"sample clock {i}")
            obs = {
                "robot": {"joint_names": names, "joint_positions_rad": q[tick].tolist()}
            }
            with np.load(
                folder / receipt["sensors_file"], allow_pickle=False
            ) as sensors:
                for group, ns in JOINT_GROUPS.items():
                    if not np.array_equal(
                        sensors["state." + group][0, 0],
                        q[tick, [names.index(n) for n in ns]],
                    ):
                        errors.append(f"joint input {i} {group}")
                for side in ["left", "right"]:
                    e = float(
                        np.max(
                            np.abs(
                                sensors[f"state.{side}_wrist_eef_9d"][0, 0]
                                - wrist_state(model, obs, side, trial.get("tool_y_deg",0.0))
                            )
                        )
                    )
                    worst_wrist = max(worst_wrist, e)
                    if e > 5e-7:
                        errors.append(f"wrist input {i} {side}")
        rows.append(
            {
                "trial": trial["id"],
                "inferences": v["model_inferences"],
                "maximum_commanded_rate_rad_s": maximum_rate,
                "maximum_wrist_reconstruction_error": worst_wrist,
                "errors": errors,
            }
        )
    result = {
        "scope": "Read-only prompt, seed, parameter, native-clock, evidence-hash and measured-input consistency audit; not training-frame calibration or a new success metric.",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "episodes": len(rows),
        "inferences": sum(x["inferences"] for x in rows),
        "passed": len(rows) == len(plan["trials"])
        and all(not x["errors"] for x in rows),
        "rows": rows,
    }
    atomic_json(out / "exploration_audit.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not audit(args.out.resolve())["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

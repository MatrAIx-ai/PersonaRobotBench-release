"""Exploratory simple-task prompt/control sweep; separate from frozen benchmark rates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from persona_bridge import load_task, export_case, personalize_instruction  # noqa: E402
from persona_bridge.runtime import load_compiled_instruction  # noqa: E402
from persona_robot_bench.gr00t_n17.wire import atomic_json, file_sha256  # noqa: E402

PROMPTS = {
    2: {
        "short": "Pick up the drinking glass and put it on the open rack.",
        "steps": "Find the drinking glass and the open rack. Reach for the glass, close your fingers around it, lift it, move it onto the rack, and release it upright.",
    },
    11: {
        "short": "Pick up the mug and place it upright on the right receiving pad with its handle pointing right.",
        "steps": "Find the mug and the receiving pad on the right. Grasp the mug, lift it clear of the table, move it onto the right pad, and release it upright with its handle pointing right.",
    },
}
VARIANTS = [
    ("short_h8_rate2_s30", "short", 8, 2.0, 30.0),
    ("steps_h8_rate2_s30", "steps", 8, 2.0, 30.0),
    ("short_h1_rate2_s30", "short", 1, 2.0, 30.0),
    ("short_h16_rate2_s30", "short", 16, 2.0, 30.0),
    ("short_h8_rate4_s30", "short", 8, 4.0, 30.0),
    ("short_h8_rate2_s60", "short", 8, 2.0, 60.0),
]


def create_plan(out):
    if (out / "plan.json").exists():
        plan = json.loads((out / "plan.json").read_text())
        for name, sha in plan["source_sha256"].items():
            if file_sha256(ROOT / name) != sha:
                raise ValueError("Frozen source changed: " + name)
        return plan
    out.mkdir(parents=True, exist_ok=True)
    trials = []
    for task_id in (2, 11):
        spec = load_task(task_id)
        compiled = personalize_instruction(
            spec.instruction, export_case(spec, "B"), task=spec
        )
        instruction = out / "instructions" / f"task{task_id:03d}_B.json"
        atomic_json(instruction, compiled)
        load_compiled_instruction(
            instruction,
            task_id=task_id,
            folder=spec.folder,
            persona="B",
            config_instruction=spec.instruction,
        )
        for kind, text in PROMPTS[task_id].items():
            p = out / "prompts" / f"task{task_id:03d}_B_{kind}.txt"
            p.parent.mkdir(exist_ok=True)
            p.write_text(text + "\n")
    for label, prompt, horizon, rate, seconds in VARIANTS:
        for task_id in (2, 11):
            instruction = out / "instructions" / f"task{task_id:03d}_B.json"
            prompt_path = out / "prompts" / f"task{task_id:03d}_B_{prompt}.txt"
            trials.append(
                {
                    "id": f"task{task_id:03d}_B_{label}_seed100",
                    "task": task_id,
                    "persona": "B",
                    "seed": 100,
                    "seconds": seconds,
                    "execute_steps": horizon,
                    "target_rate_rad_s": rate,
                    "instruction_file": str(instruction),
                    "instruction_sha256": file_sha256(instruction),
                    "prompt_file": str(prompt_path),
                    "prompt_sha256": file_sha256(prompt_path),
                    "prompt": prompt_path.read_text().strip(),
                }
            )
    source = [
        ROOT / "scripts/run_gr00t_n17_episode.py",
        ROOT / "scripts/sweep_gr00t_n17_simple.py",
        *sorted((ROOT / "persona_robot_bench/gr00t_n17").glob("*.py")),
    ]
    plan = {
        "scope": "Exploratory prompt/control hyperparameter search; not a replacement for the frozen 100-task benchmark. No fine-tuning, oracle inputs, scripted motion, scene changes or scorer threshold changes.",
        "benchmark_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "trials": trials,
        "source_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in source},
        "historical_baseline_commit": "d4b317d4d706ebc3de909bbcd1ddb5263a109ad5",
        "historical_baseline": {"task002_B": False, "task011_B": False},
    }
    atomic_json(out / "plan.json", plan)
    return plan


def report(out, plan):
    rows = []
    for trial in plan["trials"]:
        d = out / "episodes" / trial["id"]
        p = d / "report.json"
        v = json.loads(p.read_text()) if p.exists() else {}
        exit_path = d / "process_exit.json"
        code = (
            json.loads(exit_path.read_text())["returncode"]
            if exit_path.exists()
            else None
        )
        valid = (
            v.get("status") == "completed"
            and code == 0
            and v.get("benchmark_commit") == plan["benchmark_commit"]
            and v.get("physics_steps") == v.get("physics_steps_planned")
            and v.get("model_inferences", 0) > 0
        )
        score = json.loads((d / "native_score.json").read_text()) if valid else {}
        if valid:
            for filename, sha in v["evidence_sha256"].items():
                if file_sha256(d / filename) != sha:
                    raise ValueError("Evidence changed")
        rows.append(
            {
                **trial,
                "status": "completed"
                if valid
                else (
                    "infrastructure_error"
                    if code is not None
                    else v.get("status", "missing")
                ),
                "valid": valid,
                "success": score.get("success") if valid else None,
                "failed_checks": [
                    k for k, x in score.get("checks", {}).items() if x is False
                ],
                "native_metrics": score.get("metrics", {}),
                "inferences": v.get("model_inferences", 0),
                "wall_elapsed_s": v.get("wall_elapsed_s"),
                "error": v.get("error"),
                "process_returncode": code,
            }
        )
    complete = all(x["valid"] for x in rows)
    result = {
        "scope": plan["scope"],
        "benchmark_commit": plan["benchmark_commit"],
        "status": "complete" if complete else "incomplete",
        "completed": sum(x["valid"] for x in rows),
        "successes": sum(x["success"] is True for x in rows),
        "planned": len(rows),
        "rows": rows,
    }
    atomic_json(out / "summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--isaac-python", type=Path)
    p.add_argument("--gpus", default="3,5,6,7")
    p.add_argument("--urls", default="http://127.0.0.1:5578,http://127.0.0.1:5579")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    out = args.out.resolve()
    plan = create_plan(out)
    if args.report_only:
        return report(out, plan)
    if not args.isaac_python:
        p.error("--isaac-python is required")
    gpus = [int(x) for x in args.gpus.split(",")]
    urls = args.urls.split(",")

    def worker(index, gpu):
        for trial in plan["trials"][index :: len(gpus)]:
            d = out / "episodes" / trial["id"]
            if (d / "report.json").exists():
                v = json.loads((d / "report.json").read_text())
                if (
                    v.get("status") == "completed"
                    and (d / "process_exit.json").exists()
                    and json.loads((d / "process_exit.json").read_text())["returncode"]
                    == 0
                ):
                    continue
                d.rename(d.with_name(d.name + f"_attempt_{time.time_ns()}"))
            d.mkdir(parents=True, exist_ok=True)
            for key in ("instruction", "prompt"):
                if file_sha256(trial[key + "_file"]) != trial[key + "_sha256"]:
                    raise ValueError("Trial input changed")
            cmd = [
                str(args.isaac_python),
                str(ROOT / "scripts/run_gr00t_n17_episode.py"),
                "--task",
                str(trial["task"]),
                "--persona",
                trial["persona"],
                "--seed",
                str(trial["seed"]),
                "--seconds",
                str(trial["seconds"]),
                "--gpu",
                str(gpu),
                "--url",
                urls[index % len(urls)],
                "--instruction-file",
                trial["instruction_file"],
                "--policy-prompt-file",
                trial["prompt_file"],
                "--execute-steps",
                str(trial["execute_steps"]),
                "--target-rate-rad-s",
                str(trial["target_rate_rad_s"]),
                "--out",
                str(d),
            ]
            atomic_json(d / "launch.json", {"command": cmd, "gpu": gpu, "trial": trial})
            with (d / "isaac.log").open("w") as log:
                try:
                    code = subprocess.run(
                        cmd,
                        cwd=ROOT,
                        env=os.environ.copy(),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=1800,
                    ).returncode
                except subprocess.TimeoutExpired:
                    code = 124
            atomic_json(d / "process_exit.json", {"returncode": code})
            print(json.dumps({"trial": trial["id"], "returncode": code}), flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        fs = [pool.submit(worker, i, gpu) for i, gpu in enumerate(gpus)]
        for f in fs:
            f.result()
    return report(out, plan)


if __name__ == "__main__":
    main()

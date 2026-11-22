#!/usr/bin/env python3
"""Freeze/resume/report a 100-task, all-persona N1.7 sensor-policy sweep.

Each slot is a fresh native initial scene. Never turn missing/infrastructure
slots into task FAILs or report an incomplete cohort as a benchmark score.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from persona_robot_bench.gr00t_n17.wire import atomic_json, file_sha256, request  # noqa: E402 - allow direct execution from scripts/


from persona_robot_bench.gr00t_n17.identity import (  # noqa: E402
    CHECKPOINT_SHA256,
    CODE_REVISION,
    COSMOS_REVISION,
    MODEL_ID,
    MODEL_REVISION,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_files():
    return [
        *sorted((ROOT / "persona_robot_bench/gr00t_n17").glob("*.py")),
        ROOT / "scripts/evaluate_gr00t_n17.py",
        ROOT / "scripts/run_gr00t_n17_episode.py",
        ROOT / "scripts/serve_gr00t_n17.py",
    ]


def make_plan(out, seconds, seed):
    from persona_bridge import load_task, export_case, personalize_instruction
    from persona_bridge.runtime import load_compiled_instruction
    from scripts.task_registry import ALL_TASKS
    from scripts.background_paths import scene_path

    if (out / "plan.json").exists():
        raise FileExistsError("Plan already exists; use run/report to resume it")
    if len(ALL_TASKS) != 100 or [r[0] for r in ALL_TASKS] != list(range(1, 101)):
        raise ValueError("Expected exact release tasks 1-100")
    out.mkdir(parents=True, exist_ok=True)
    slots = []
    for number, _, folder in ALL_TASKS:
        spec = load_task(number)
        config = json.loads((ROOT / "tasks" / folder / "config/task.json").read_text())
        scene = scene_path(
            ROOT / "tasks" / folder, scene_name=config.get("scene_name", folder)
        )
        if not scene.is_file():
            raise FileNotFoundError(scene)
        dt = config.get("physics_dt", 1 / 120)
        if abs(round((1 / 30) / dt) * dt - 1 / 30) > 1e-8:
            raise ValueError(
                f"Task {number}: 30 Hz unsupported by native physics dt {dt}"
            )
        for case in sorted(spec.cases):
            slot_id = f"task{number:03d}_{case}_seed{seed}"
            instruction = personalize_instruction(
                spec.instruction, export_case(spec, case), task=spec
            )
            instruction_path = out / "instructions" / (slot_id + ".json")
            atomic_json(instruction_path, instruction)
            load_compiled_instruction(
                instruction_path,
                task_id=number,
                folder=folder,
                persona=case,
                config_instruction=config["instruction"],
            )
            slots.append(
                {
                    "slot_id": slot_id,
                    "task_id": number,
                    "folder": folder,
                    "persona": case,
                    "seed": seed,
                    "seconds": seconds,
                    "instruction_file": str(instruction_path),
                    "instruction_sha256": digest(instruction_path),
                    "task_config_sha256": digest(
                        ROOT / "tasks" / folder / "config/task.json"
                    ),
                    "persona_config_sha256": digest(
                        ROOT / "tasks" / folder / "config/personas.json"
                    ),
                    "scene_sha256": digest(scene),
                }
            )
    plan = {
        "schema_version": "1.0",
        "benchmark_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "gr00t_code_revision": CODE_REVISION,
        "cosmos_revision": COSMOS_REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "task_count": 100,
        "case_count": len(slots),
        "seeds_per_case": 1,
        "slots": slots,
        "protocol": {
            "interface": "persona_bridge_sensors_v1",
            "initial_layout": "initial",
            "episode_seconds": seconds,
            "seed": seed,
            "conditioning": "authored persona preferences compiled to language",
            "sample_hz": 30,
            "control_hz": 30,
            "execute_steps": 8,
            "controller": "fixed-base, decoded arms/hands/waist; native joint limits and 2 rad/s target slew",
            "navigation_and_height": "archived, not executed; no locomotion policy integrated",
            "camera": "native G1 head mount with explicitly approximate extrinsics",
            "wrist_state": "native scene FK in pelvis frame; training-frame equivalence unverified",
            "scorer": "unchanged native task.score() with native per-tick contact/process recorders",
            "scope": "one-seed zero-shot integration sweep, not the 2170-slot assisted-planner protocol",
            "source_motion_or_scripted_fallback": False,
        },
        "adapter_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_files()},
    }
    atomic_json(out / "plan.json", plan)
    (out / "plan.sha256").write_text(digest(out / "plan.json") + "\n")
    print(
        json.dumps({"plan": str(out / "plan.json"), "tasks": 100, "cases": len(slots)})
    )
    return plan


def read_plan(out):
    path = out / "plan.json"
    if digest(path) != (out / "plan.sha256").read_text().strip():
        raise ValueError("Frozen plan changed")
    plan = json.loads(path.read_text())
    for name, expected in plan["adapter_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("Adapter changed since plan freeze: " + name)
    for slot in plan["slots"]:
        task_root = ROOT / "tasks" / slot["folder"]
        if (
            digest(task_root / "config/task.json") != slot["task_config_sha256"]
            or digest(task_root / "config/personas.json")
            != slot["persona_config_sha256"]
        ):
            raise ValueError("Native task/persona configuration changed")
        if digest(slot["instruction_file"]) != slot["instruction_sha256"]:
            raise ValueError("Compiled instruction changed")
    return plan


def summarize(out, plan):
    rows = []
    for slot in plan["slots"]:
        episode = out / "episodes" / slot["slot_id"]
        path = episode / "report.json"
        value = json.loads(path.read_text()) if path.is_file() else {}
        status = value.get("status", "missing")
        if status == "completed":
            valid = (
                value.get("model_inferences", 0) > 0
                and value.get("model_actions_applied") is True
                and type(value.get("native_task_success")) is bool
                and value.get("physics_steps") == value.get("physics_steps_planned")
                and (episode / "native_score.json").is_file()
                and (episode / "robot_motion.npz").is_file()
            )
            valid = valid and all(
                value.get(k) == slot[k]
                for k in ("task_id", "persona", "seed", "seconds")
            )
            valid = valid and value.get("benchmark_commit") == plan["benchmark_commit"]
            exit_path = episode / "process_exit.json"
            valid = (
                valid
                and exit_path.is_file()
                and json.loads(exit_path.read_text()).get("returncode") == 0
            )
            if valid:
                native_score = json.loads((episode / "native_score.json").read_text())
                valid = native_score.get("success") == value["native_task_success"]
            for filename, expected in value.get("evidence_sha256", {}).items():
                valid = (
                    valid
                    and (episode / filename).is_file()
                    and file_sha256(episode / filename) == expected
                )
            valid = valid and bool(value.get("evidence_sha256"))
            receipt_path = episode / "policy/inferences/model_receipt.json"
            receipt = (
                json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
            )
            valid = (
                valid
                and receipt.get("model_revision") == plan["model_revision"]
                and receipt.get("code_revision") == plan["gr00t_code_revision"]
            )
            valid = (
                valid
                and receipt.get("cosmos_revision") == plan["cosmos_revision"]
                and receipt.get("files_sha256") == plan["checkpoint_sha256"]
            )
            if not valid:
                status = "invalid_evidence"
        rows.append(
            {
                "task_id": slot["task_id"],
                "persona": slot["persona"],
                "seed": slot["seed"],
                "slot_id": slot["slot_id"],
                "status": status,
                "success": value.get("native_task_success")
                if status == "completed"
                else None,
                "model_inferences": value.get("model_inferences", 0),
                "error": value.get("error"),
                "report": str(path),
            }
        )
    complete = all(r["status"] == "completed" for r in rows)
    scored = [r for r in rows if r["status"] == "completed"]
    tasks = []
    for task_id in range(1, 101):
        cases = [r for r in rows if r["task_id"] == task_id]
        task_complete = all(r["status"] == "completed" for r in cases)
        tasks.append(
            {
                "task_id": task_id,
                "complete": task_complete,
                "persona_mean_success": sum(r["success"] for r in cases) / len(cases)
                if task_complete
                else None,
                "all_personas_success": all(r["success"] for r in cases)
                if task_complete
                else None,
            }
        )
    result = {
        "status": "complete" if complete else "incomplete",
        "planned_tasks": 100,
        "planned_episodes": len(rows),
        "completed_episodes": len(scored),
        "successful_episodes": sum(r["success"] for r in scored),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "full_cohort_task_macro_success_rate": sum(
            t["persona_mean_success"] for t in tasks
        )
        / 100
        if complete
        else None,
        "full_cohort_episode_micro_success_rate": sum(r["success"] for r in scored)
        / len(rows)
        if complete
        else None,
        "all_personas_task_success_rate": sum(t["all_personas_success"] for t in tasks)
        / 100
        if complete
        else None,
        "protocol": plan["protocol"],
        "model_revision": plan["model_revision"],
        "benchmark_commit": plan["benchmark_commit"],
        "tasks": tasks,
        "episodes": rows,
    }
    atomic_json(out / "summary.json", result)
    with (out / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    note = [
        "# GR00T N1.7 all-task sensor-policy sweep",
        "",
        f"Status: **{result['status']}**. {len(scored)}/{len(rows)} episodes scored across 100 tasks.",
        "",
        "Protocol: one seed per persona, native initial layout, 30 seconds unless plan says otherwise; fixed-base arms/hands/waist, approximate head camera and pelvis-frame wrist FK.",
        "Navigation/height actions are retained without execution; training calibration equivalence is unverified.",
        "",
    ]
    if complete:
        note += [
            f"Task macro success: {result['full_cohort_task_macro_success_rate']:.2%}",
            f"Episode micro success: {result['full_cohort_episode_micro_success_rate']:.2%}",
            f"Tasks succeeding for every persona: {result['all_personas_task_success_rate']:.2%}",
        ]
    else:
        note += [
            "Full-cohort success rates are **unavailable** until every planned episode has valid model execution and native scoring evidence.",
            "Infrastructure errors and missing episodes are not assigned task FAIL scores.",
        ]
    (out / "summary.md").write_text("\n".join(note) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("tasks", "episodes", "protocol")
            }
        )
    )
    return result


def run(out, plan, isaac_python, gpus, url, task_filter, timeout):
    urls = url.split(",")
    for endpoint in urls:
        metadata = request(endpoint.rstrip("/") + "/metadata")
        if (
            metadata["model_revision"] != plan["model_revision"]
            or metadata["code_revision"] != plan["gr00t_code_revision"]
        ):
            raise ValueError("Server revision does not match plan")
        if (
            metadata.get("cosmos_revision") != plan["cosmos_revision"]
            or metadata.get("files_sha256") != plan["checkpoint_sha256"]
        ):
            raise ValueError("Server dependency or checkpoint hashes differ from plan")
    selected = [
        s for s in plan["slots"] if not task_filter or s["task_id"] in task_filter
    ]
    if task_filter and task_filter - set(range(1, 101)):
        raise ValueError("Task filter must use release IDs 1-100")

    def worker(gpu, slots, endpoint):
        for slot in slots:
            episode = out / "episodes" / slot["slot_id"]
            if (episode / "report.json").exists():
                previous = json.loads((episode / "report.json").read_text())
                if previous.get("status") == "completed":
                    continue
                # Preserve failed attempt evidence before a resume.
                episode.rename(
                    episode.with_name(episode.name + f"_attempt_{time.time_ns()}")
                )
            episode.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.update(PYTHONUNBUFFERED="1")
            command = [
                str(isaac_python),
                str(ROOT / "scripts/run_gr00t_n17_episode.py"),
                "--task",
                str(slot["task_id"]),
                "--persona",
                slot["persona"],
                "--seed",
                str(slot["seed"]),
                "--seconds",
                str(slot["seconds"]),
                "--instruction-file",
                slot["instruction_file"],
                "--out",
                str(episode),
                "--gpu",
                str(gpu),
                "--url",
                endpoint,
            ]
            atomic_json(
                episode / "launch.json",
                {
                    "command": command,
                    "gpu": gpu,
                    "plan_sha256": digest(out / "plan.json"),
                    "slot": slot,
                },
            )
            with (episode / "isaac.log").open("w") as log:
                try:
                    process = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    import signal

                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    code = -1
                except Exception as error:
                    code = -2
                    atomic_json(
                        episode / "report.json",
                        {"status": "infrastructure_error", "error": str(error)},
                    )
            report_path = episode / "report.json"
            value = json.loads(report_path.read_text()) if report_path.exists() else {}
            if code != 0 and value.get("status") != "infrastructure_error":
                value.update(
                    status="infrastructure_error",
                    error=f"Simulator process exit {code}",
                )
                atomic_json(report_path, value)
            atomic_json(episode / "process_exit.json", {"returncode": code})
            print(
                json.dumps(
                    {
                        "slot": slot["slot_id"],
                        "gpu": gpu,
                        "returncode": code,
                        "status": value.get("status"),
                    }
                ),
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [
            pool.submit(worker, gpu, selected[i :: len(gpus)], urls[i % len(urls)])
            for i, gpu in enumerate(gpus)
        ]
        for f in futures:
            f.result()
    return summarize(out, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--isaac-python", type=Path)
    parser.add_argument("--gpus", default="3,5,6,7")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:5578",
        help="Comma-separated loopback model services, assigned per simulator worker",
    )
    parser.add_argument(
        "--tasks",
        help="Optional comma-separated smoke subset; full plan still retained",
    )
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.seconds <= 0 or args.seed < 0:
        parser.error("Positive seconds and nonnegative seed required")
    out = args.out.resolve()
    if args.command == "plan":
        return make_plan(out, args.seconds, args.seed)
    plan = read_plan(out)
    if args.command == "report":
        return summarize(out, plan)
    if not args.isaac_python:
        parser.error("run requires --isaac-python")
    gpus = [int(g) for g in args.gpus.split(",")]
    if not gpus or len(gpus) != len(set(gpus)) or min(gpus) < 0:
        parser.error("GPU indices must be unique and nonnegative")
    return run(
        out,
        plan,
        args.isaac_python,
        gpus,
        args.url,
        {int(n) for n in args.tasks.split(",")} if args.tasks else None,
        args.timeout,
    )


if __name__ == "__main__":
    main()

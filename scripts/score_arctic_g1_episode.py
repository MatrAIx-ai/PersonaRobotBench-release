"""Recompute unchanged full-G1 task/contact scores on CPU from frozen evidence.

This command reads a completed physical-control job or Astra contract and its
measured trace. It never starts Isaac, calls a model, edits the episode, or
certifies worker/guard health or inference provenance. Use a fresh output
directory; task and contact-quality failures are ordinary scoring results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

VERSION = "arctic.full_g1_cpu_score/1"
PROTOCOLS = {
    "arctic.g1_grasp_job/1": ("job.json", "arctic.g1_grasp_execution/1", "PHYSICAL_CONTROL_COMPLETED", "job", "sensors"),
    "arctic.full_g1_astra_job/1": ("contract.json", "arctic.full_g1_astra_execution/1", "MODEL_EPISODE_COMPLETED", "contract", "sensor_binding"),
}


def read(path):
    value = json.loads(Path(path).read_text())
    json.dumps(value, allow_nan=False)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def artifact(path):
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def frozen_job(path):
    path = Path(path).resolve(strict=True)
    if path.is_dir():
        choices = [path / name for name in ("job.json", "contract.json") if (path / name).is_file()]
        if len(choices) != 1:
            raise ValueError("Provide exactly one frozen job.json or contract.json")
        path = choices[0]
    schema = read(path).get("schema_version")
    if schema not in PROTOCOLS or path.name != PROTOCOLS[schema][0]:
        raise ValueError("Unknown full-G1 job schema or filename")
    if schema == "arctic.g1_grasp_job/1":
        from arctic_g1_grasp_run import load_job
    else:
        from arctic_g1_astra_run import load_job
    job, candidate, *_ = load_job(path.parent)
    return path, job, candidate, PROTOCOLS[schema]


def score(job_path, episode, output):
    """Stream all rows, preserving the worker's settle baseline and final tail."""
    from arctic_trace_io import TraceTail, iter_trace
    import arctic_g1_grasp_sensors as sensors

    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError("Use a fresh CPU-score output directory")
    job_path, job, candidate, protocol = frozen_job(job_path)
    episode = Path(episode).resolve(strict=True)
    report_path = episode / "verification.json"
    report_before, job_before = artifact(report_path), artifact(job_path)
    report = read(report_path)
    _, report_schema, completed, binding_key, sensor_key = protocol
    if (report.get("schema_version") != report_schema or report.get("number") != job["number"]
            or report.get("status") != completed or report.get("physical_execution_completed") is not True):
        raise ValueError("Expected the completed episode for this full-G1 job")
    if report.get(binding_key) != job_before:
        raise ValueError("Episode is bound to a different frozen job")
    name = report.get("trace_file")
    if name not in ("trace.jsonl", "trace.jsonl.gz"):
        raise ValueError("Expected the episode's explicit measured trace filename")
    trace_path = (episode / name).resolve(strict=True)
    if trace_path.parent != episode:
        raise ValueError("Measured trace must remain inside the episode")
    trace_before = artifact(trace_path)
    if trace_before["sha256"] != report.get("trace_sha256"):
        raise ValueError("Measured trace SHA256 differs from verification.json")

    tail, initial, left_settle = TraceTail(capacity=512), None, False
    for frame in iter_trace(trace_path):
        tail.append(frame)
        if frame["phase"] == "initial_settle":
            if left_settle:
                raise ValueError("Initial-settle frames must form the trace prefix")
            initial = frame
        else:
            left_settle = True
    settle_s = job.get("initial_settle_s", 1.)
    if (initial is None or not left_settle or not math.isclose(initial["t"], settle_s, abs_tol=1e-5, rel_tol=0.)):
        raise ValueError("Trace lacks the frozen job's completed initial-settle baseline")
    if "trace_frames" in report and report["trace_frames"] != tail.count:
        raise ValueError("Trace row count differs from verification.json")
    result = sensors.score_trace(job[sensor_key], initial, tail, run_id=episode.name)
    # Recheck frozen inputs and streamed bytes before publishing a derived score.
    frozen_job(job_path)
    if (artifact(trace_path) != trace_before or artifact(report_path) != report_before
            or artifact(job_path) != job_before):
        raise ValueError("Episode or frozen job changed during CPU scoring")
    score_report = {
        "schema_version": VERSION, "number": job["number"], "status": "CPU_SCORING_COMPLETED",
        "original_task_outcome": result["strict_task_outcome"],
        "strict_task_outcome": result["strict_task_outcome"],
        "unchanged_checker_outcome": result["unchanged_checker_outcome"],
        "checker": result["checker"], "physical_quality": result["physical_quality"],
        "source_persona_outcome": "NOT_EVALUATED", "designed_persona_outcome": "NOT_EVALUATED",
        "initial_contact_penetration_max_m": result["initial_contact_penetration_max_m"],
        "initial_overlap_guard_pass": result["initial_overlap_guard_pass"],
        "initial_baseline_time_s": initial["t"], "trace_frames": tail.count,
        "final_tail_rows": result["final_tail_rows"],
        "sleeping_object_observations": tail.sleeping_count,
        "invalid_contact_observations": tail.invalid_count,
        "runtime_health": "NOT_EVALUATED", "inference_provenance": "NOT_EVALUATED",
        "model_calls_by_scorer": 0, "simulator_steps_by_scorer": 0,
        "original_numeric_task_thresholds_changed": False,
        "provenance": {"job": job_before, "verification": report_before, "trace": trace_before,
            "candidate": job["candidate_spec"], "checker_config": artifact(job[sensor_key]["config"]),
            "scorer": artifact(__file__), "sensor_scorer": artifact(sensors.__file__),
            "scoring_scope": "Measured fixed final 32-row window and last initial-settle frame; worker and guard health require their separate audits"},
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "score.json").open("x") as stream:
        json.dump(score_report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return score_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="Frozen physical job.json or Astra contract.json (or its directory)")
    parser.add_argument("--episode", required=True, help="Existing completed episode directory")
    parser.add_argument("--out", required=True, help="Fresh directory for derived score.json")
    args = parser.parse_args()
    result = score(args.job, args.episode, args.out)
    print(json.dumps({key: result[key] for key in ("status", "original_task_outcome", "physical_quality")}, allow_nan=False))


if __name__ == "__main__":
    main()

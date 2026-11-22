"""Summarize measured persona smoke episodes without inference or simulation.

Keep historical native scores and the pre-frozen instruction-alignment contract
separate. A model failure remains a valid trial; a missing execution is unknown.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from v2d_g1_gesture_acceptance import evaluate_directory


def read(path):
    return json.loads(Path(path).read_text())


def verdict(value):
    return "PASS" if value is True else "FAIL" if value is False else "NOT_EVALUATED"


def summarize(folder):
    folder = Path(folder).resolve()
    run = read(folder / "run.json")
    provider = run.get("provider_configuration", {})
    row = dict(clip_id=run.get("clip_id"), run_directory=str(folder),
               execution_status=run.get("execution_status"), status=run.get("status"),
               valid_execution=run.get("valid_executions") == 1,
               native_task_success=run.get("task_success"),
               task_success=None, persona_constraint_success=None,
               persona_success=None, physical_quality=run.get("physical_quality"),
               model=provider.get("model"), reasoning_effort=provider.get("reasoning_effort"),
               backend=provider.get("backend"),
               seed=None, model_calls=run.get("metrics", {}).get("model_calls", 0),
               reason=run.get("reason", run.get("failure_reason", "")))
    detail = dict(run=run, run_sha256=hashlib.sha256((folder / "run.json").read_bytes()).hexdigest())
    if row["valid_execution"]:
        native = folder / "native/run"
        accepted = evaluate_directory(native / "job/evidence")
        persona = read(native / "source_persona_score.json")
        checks = persona["native_score"].get("checks", [])
        known = bool(checks) and all(c.get("status") in ("PASS", "FAIL") for c in checks)
        constraint = all(c["status"] == "PASS" for c in checks) if known else None
        task = accepted["aligned_task_success"]
        joint = False if task is False or constraint is False else True if task is True and constraint is True else None
        binding = read(folder / "native/persona/binding.json")
        row.update(user_id=binding["binding"]["user_id"],
                   task_success=task, persona_constraint_success=constraint,
                   persona_success=joint,
                   instruction_failures=";".join(accepted["instruction_alignment"].get("failed", [])),
                   persona_failures=";".join(c["feature"] for c in checks if c.get("status") == "FAIL"),
                   checker_scope="Right-hand static gesture, one-second hold, return to side; frozen support geometry",
                   physics_scope="Fixed pelvis, zero gravity, self-collision disabled")
        detail.update(instruction_acceptance=accepted, source_persona=persona, source_binding=binding)
    return row, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, details = [], []
    for path in args.runs:
        row, detail = summarize(path)
        rows.append(row); details.append(detail)
    valid = [r for r in rows if r["valid_execution"]]
    task = [r for r in valid if type(r["task_success"]) is bool]
    persona = [r for r in valid if type(r["persona_success"]) is bool]
    metrics = dict(total_attempts=len(rows), valid_executions=len(valid),
                   task_evaluable=len(task), task_pass=sum(r["task_success"] for r in task),
                   persona_evaluable=len(persona), persona_pass=sum(r["persona_success"] for r in persona),
                   model_calls=sum(r["model_calls"] for r in rows),
                   interpretation="Single unseeded episodes, pipeline smoke only. Model failures are retained.",
                   persona_definition="Task success AND dataset-support behavioral constraints; no identity recognition claim")
    metrics["task_success_rate_pct"] = 100 * metrics["task_pass"] / len(task) if task else None
    metrics["persona_success_rate_pct"] = 100 * metrics["persona_pass"] / len(persona) if persona else None
    output = dict(metrics=metrics, trials=rows, evidence=details)
    (args.out / "smoke_results.json").write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.out / "smoke_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    lines = ["# Actual Astra Medium persona smoke", "", metrics["interpretation"], "",
             "Task success below enforces the pre-frozen, explicitly instructed right hand, one-second hold and final return to side. Native semantic outcome is retained separately. Persona constraint measures agreement with released-user support; Persona Success also requires Task Success.", "",
             "| Clip | User | Native task | Task | Persona constraint | Persona Success | Physical (scoped) | Valid |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join([str(r["clip_id"]), r.get("user_id", "N/A"),
            *[verdict(r[k]) for k in ("native_task_success", "task_success", "persona_constraint_success", "persona_success", "physical_quality")],
            str(r["valid_execution"])]) + " |")
    lines += ["", "The fixed-pelvis/zero-gravity fixture does not test locomotion balance or full-body collision safety.", "",
              "Machine-readable metrics and exact checker evidence: `smoke_results.json`; trial table: `smoke_results.csv`."]
    (args.out / "smoke_results.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Score native synthetic states and report real-human contract availability."""
import _bootstrap
import argparse
import hashlib
import json
from pathlib import Path

from persona_robot_bench.evaluation.goal_state import aggregate_goal_results, unevaluated_result
from persona_robot_bench.evaluation.synthetic_evaluator import (
    TASK_PACKAGES, evaluate_synthetic_state, load_task_logic, reference_state, wrap_synthetic_score,
)


def fixture_results(root):
    results = []
    for package in TASK_PACKAGES:
        logic = load_task_logic(package, root)
        for persona, other in (("A", "B"), ("B", "A")):
            goal = reference_state(package, persona, root)
            cases = [("own_reference", goal, persona), ("opposite_persona", goal, other),
                     ("initial_state", logic.initial_state(), persona)]
            for kind, state, evaluated_persona in cases:
                result = evaluate_synthetic_state(package, state, evaluated_persona, root=root,
                    provenance={"kind": "reference_fixture", "fixture_case": kind,
                                "reference_fixture": True, "source": f"{package}/config"})
                result.update(sample_id=f"fixture:{package}:{persona}:{kind}", fixture_data=True,
                              expected_predicate_value=kind == "own_reference")
                results.append(result)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".")
    p.add_argument("--fixtures", action="store_true", help="14 own + 14 opposite + 14 initial geometry fixtures; no policy trials")
    p.add_argument("--manifests-dir", help="Report selected real-human samples without validated goal contracts")
    p.add_argument("--task", choices=TASK_PACKAGES)
    p.add_argument("--persona", choices=("A", "B"))
    supplied = p.add_mutually_exclusive_group()
    supplied.add_argument("--state", help="Offline object-state JSON; never supplies runtime stationarity")
    supplied.add_argument("--runtime-score", help="Native runtime result JSON, with observed final object state")
    p.add_argument("--output", default="reports/goal_state_smoke.json")
    args = p.parse_args()
    if not any((args.fixtures, args.manifests_dir, args.state, args.runtime_score)):
        p.error("Choose --fixtures, --manifests-dir, --state or --runtime-score")
    if (args.state or args.runtime_score) and not args.task:
        p.error("Supplied state/runtime score requires --task")
    if args.state and not args.persona:
        p.error("Supplied state requires --persona")
    root = Path(args.root).resolve()
    results = fixture_results(root) if args.fixtures else []
    if args.state:
        path = Path(args.state)
        result = evaluate_synthetic_state(args.task, json.loads(path.read_text()), args.persona, root=root,
            provenance={"kind": "offline_state", "source": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        results.append(result)
    if args.runtime_score:
        path = Path(args.runtime_score)
        result = wrap_synthetic_score(args.task, json.loads(path.read_text()), persona=args.persona, root=root)
        result["source_artifact"] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                     "historical_generating_code_hash": "unknown_unless_recorded_in_source"}
        results.append(result)
    if args.manifests_dir:
        for path in sorted(Path(args.manifests_dir).glob("*.json")):
            manifest = json.loads(path.read_text())
            for row in manifest.get("samples", []):
                result = unevaluated_result(
                    "No validated semantic end-state and persona-execution contract for this real-human sample",
                    scope="real_human_contract_audit", provenance={"kind": "observed_human_demonstration",
                        "manifest": str(path), "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
                result.update(sample_id=row["sample_id"], source_dataset=manifest["dataset"],
                              user_id=row.get("user_id", row.get("user", {}).get("user_id")),
                              fixture_data=False)
                results.append(result)
    fixture = [r for r in results if r.get("fixture_data")]
    mismatches = [r.get("sample_id") for r in fixture if
                  r["primary_metric"]["value"] != r["expected_predicate_value"]]
    report = {"status": "FAIL_FIXTURE_REGRESSION" if mismatches else "PASS_PIPELINE_VALIDATION",
              "purpose": "Evaluator wiring and availability audit; not a policy performance experiment",
              "aggregate": aggregate_goal_results(results), "results": results,
              "fixture_validation": {"count": len(fixture), "mismatches": mismatches},
              "real_human_primary_status": "NOT_EVALUATED_UNTIL_VALIDATED_CONTRACTS_AND_OUTCOMES_EXIST"}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "aggregate": report["aggregate"],
                      "fixture_validation": report["fixture_validation"], "output": str(output)}, indent=2))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

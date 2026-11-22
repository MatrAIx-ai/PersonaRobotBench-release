"""Example A: evidence inference -> unchanged legacy policy handoff.

No simulator or robot policy is launched by this module. Private contracts and
optional historical execution records are read only after preference inference.
"""
from copy import deepcopy
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from .memory import DEFAULT_INSTRUCTION, PREFERENCE_VALUES, build_inference_request, infer_preferences


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "examples/persona_bridge/shared_desk_memory"


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def read_json(path):
    def invalid(value):
        raise ValueError("Nonfinite JSON number: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique,
                      parse_constant=invalid)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def repository_source(path):
    """Resolve Haodi's tasks/ layout and the pilot's original root task layout.

    Contract keys and expected content hashes remain unchanged. Prefer the
    specified path whenever it exists; never substitute a changed source.
    """
    path = Path(path)
    if path.exists():
        return path
    parts = path.parts
    if "tasks" in parts:
        index = len(parts) - 1 - parts[::-1].index("tasks")
        alternate = Path(*parts[:index], *parts[index + 1:])
        if alternate.exists():
            return alternate
    return path


def file_hash(path):
    h = hashlib.sha256()
    with repository_source(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build_legacy_handoff(inference):
    """Bind inferred values only after inference; never complete a partial case.

    Canonical authored wording is selected for a fully matching inferred case,
    keeping the policy's existing instruction pair byte-identical. This does
    not assert identical observations, model context, or control harnesses.
    """
    if inference.get("status") != "ready":
        return {"status": "blocked", "reason": "Resolve missing or conflicting evidence first",
                "compiled_instruction": None, "public_policy_input": None,
                "inferred_case": None, "instruction_equivalent": False}
    values = inference.get("resolved_preferences", {})
    if set(values) != set(PREFERENCE_VALUES):
        raise ValueError("Handoff requires all three inferred Task 1 preferences")
    for key, value in values.items():
        if value not in PREFERENCE_VALUES[key]:
            raise ValueError("Invalid Task 1 preference: " + key)
    # The private catalog never enters build_inference_request or a resolver.
    from .catalog import bind_case, export_case, load_task
    from .instructions import personalize_instruction
    spec = load_task(1)
    binding = bind_case(spec, values)
    case = binding["case_id"]
    profile = {"persona_id": inference["user_id"],
               "task_preferences": {"1": {"preferences": deepcopy(values)}},
               "provenance": {"kind": "profile_memory_inference_handoff",
                              "inference_method": inference["method"],
                              "public_request_sha256": inference["request_sha256"]}}
    baseline = None
    if case is not None:
        # Use existing wording only after exact semantic binding, never to fill
        # unknown preferences or guide the upstream inference.
        baseline_profile = export_case(1, case)
        wording = baseline_profile["task_preferences"]["1"].get("preference_text")
        if wording:
            profile["task_preferences"]["1"]["preference_text"] = wording
        baseline = personalize_instruction(inference["raw_instruction"], baseline_profile, task=1)
    compiled = personalize_instruction(inference["raw_instruction"], profile, task=1)
    public = {"raw_instruction": compiled["raw_instruction"],
              "instruction": compiled["personalized_instruction"]}
    canonical = ({"raw_instruction": baseline["raw_instruction"],
                  "instruction": baseline["personalized_instruction"]} if baseline else None)
    equivalent = public == canonical if canonical else False
    if case is not None and (compiled["status"] != "ready" or not equivalent):
        raise ValueError("Canonical legacy instruction equivalence failed")
    return {"status": "ready" if case is not None else "unbound",
            "reason": None if case is not None else "Complete preferences do not match an existing A/B case",
            "inferred_case": case, "compiled_instruction": compiled,
            "public_policy_input": public,
            "public_policy_input_sha256": json_hash(public),
            "canonical_policy_input_sha256": json_hash(canonical) if canonical else None,
            "instruction_equivalent": equivalent,
            "equivalence_scope": "instruction_pair_only",
            "legacy_policy_executions_launched": 0,
            "note": "Full cache reuse additionally requires matching policy, observation, controller and reset protocols."}


def run_mapping(evidence, output_dir, *, task_instruction=DEFAULT_INSTRUCTION, resolver=None):
    """Write public inference artifacts and a separate private runtime envelope."""
    out = Path(output_dir)
    for relative in ("public/inference_request.json", "public/inference_result.json", "public/policy_instruction.json",
                     "private/compiled_instruction.json", "private/handoff_receipt.json",
                     "private/evaluation.json"):
        (out / relative).unlink(missing_ok=True)
    attempt = {"status": "validating", "new_robot_policy_executions": 0}
    write_json(out / "private/attempt.json", attempt)
    try:
        request = build_inference_request(evidence, task_instruction)
        write_json(out / "public/inference_request.json", request)
        attempt.update(status="running", request_sha256=json_hash(request))
        write_json(out / "private/attempt.json", attempt)
        inference = infer_preferences(evidence, task_instruction=task_instruction, resolver=resolver)
        handoff = build_legacy_handoff(inference)
    except (OSError, ValueError, RuntimeError) as exc:
        write_json(out / "private/attempt.json", {**attempt, "status": "failed", "error": str(exc)})
        raise
    write_json(out / "public/inference_result.json", inference)
    if handoff["public_policy_input"] is not None:
        write_json(out / "public/policy_instruction.json", handoff["public_policy_input"])
    if handoff["compiled_instruction"] is not None:
        write_json(out / "private/compiled_instruction.json", handoff["compiled_instruction"])
    else:
        # A previous ready result must not survive a later clarification gate.
        for relative in ("public/policy_instruction.json", "private/compiled_instruction.json"):
            (out / relative).unlink(missing_ok=True)
    receipt = {k: deepcopy(v) for k, v in handoff.items()
               if k not in ("compiled_instruction", "public_policy_input")}
    receipt.update({"schema_version": "1.0", "user_id": inference["user_id"],
                    "inference_status": inference["status"], "inference_method": inference["method"],
                    "request_sha256": inference["request_sha256"],
                    "new_robot_policy_executions": 0})
    write_json(out / "private/handoff_receipt.json", receipt)
    write_json(out / "private/attempt.json", {**attempt, "status": "completed",
                                            "handoff_status": handoff["status"]})
    return {"inference": inference, "handoff": handoff, "output_dir": str(out)}


def validate_contract(contract, *, repo_root=ROOT):
    required = {"contract_id", "version", "user_id", "task_id", "case_id", "expected_preferences",
                "status", "synthetic", "config_sha256"}
    if not isinstance(contract, dict) or not required <= contract.keys():
        raise ValueError("Private contract is missing required fields")
    if (contract["task_id"] != 1 or contract["status"] != "validated_authored_fixture"
            or contract["synthetic"] is not True or contract["case_id"] not in ("A", "B")):
        raise ValueError("Example A requires a frozen authored synthetic Task 1 contract")
    from .catalog import case_preferences, load_task
    spec = load_task(1, repo_root=repo_root)
    if contract["expected_preferences"] != case_preferences(spec.cases[contract["case_id"]]):
        raise ValueError("Private preference target differs from the authored case")
    expected_paths = {"tasks/shared_desk/config/task.json", "tasks/shared_desk/config/personas.json",
                      "tasks/shared_desk/task_logic.py"}
    hashes = contract["config_sha256"]
    if not isinstance(hashes, dict) or set(hashes) != expected_paths:
        raise ValueError("Contract must freeze the Task 1 config, personas, and native checker")
    for relative, expected in hashes.items():
        if file_hash(Path(repo_root) / relative) != expected:
            raise ValueError("Frozen contract source changed: " + relative)
    return deepcopy(contract)


def score_mapping(inference, contract):
    """Score the inference stage; abstention stays visible in the denominator."""
    contract = validate_contract(contract)
    if inference.get("user_id") != contract["user_id"]:
        raise ValueError("Private contract belongs to another intended user")
    actual = inference.get("resolved_preferences", {})
    expected = contract["expected_preferences"]
    correct = [key for key, value in expected.items() if actual.get(key) == value]
    complete = inference.get("status") == "ready" and set(actual) == set(expected)
    return {"contract_id": contract["contract_id"], "intended_case": contract["case_id"],
            "stage": "preference_inference", "status": "PASS" if complete and len(correct) == 3 else "FAIL",
            "fully_correct": complete and len(correct) == 3, "answered": complete,
            "needs_clarification": inference.get("status") == "needs_clarification",
            "correct_slots": len(correct), "total_slots": 3,
            "incorrect_slots": [k for k in expected if k in actual and k not in correct],
            "missing_slots": [k for k in expected if k not in actual],
            "note": "Inference completeness/correctness, not a newly executed robot-policy success rate."}


def score_historical_execution(manifest_path, inferred_case, contract):
    """Rescore measured cached geometry, explicitly separate from fresh trials.

    Every referenced artifact and frozen native source is hash-checked. This
    never claims full model-request equivalence or reruns a policy/simulator.
    """
    contract = validate_contract(contract)
    manifest_path = Path(manifest_path).resolve()
    manifest = read_json(manifest_path)
    if (manifest.get("schema_version") != "1.0" or manifest.get("task_id") != 1
            or manifest.get("kind") != "historical_policy_execution_cache"
            or manifest.get("scope") != "historical_geometric_evidence"):
        raise ValueError("Unsupported historical execution manifest")
    required = {**contract["config_sha256"],
                "tasks/shared_desk/config/benchmark.json": file_hash(ROOT / "tasks/shared_desk/config/benchmark.json")}
    if manifest.get("config_sha256") != required:
        raise ValueError("Historical and current task configuration/checker hashes differ")
    selected = [e for e in manifest.get("entries", []) if e.get("executed_case") == inferred_case]
    if len(selected) != 1:
        return {"status": "NOT_EVALUATED", "reason": "No unique historical execution for inferred case",
                "scope": "historical_geometric_evidence", "new_robot_policy_executions": 0}
    entry = selected[0]
    if entry.get("execution_origin") != "historical_policy" or entry.get("selected_demonstration") is not True:
        raise ValueError("Cache entry is not an attested historical policy demonstration")
    sources = entry.get("sources")
    if (not isinstance(sources, dict) or not {"result_json", "status_json", "episode_npz", "first_request_json"} <= sources.keys()
            or not isinstance(entry.get("final_state"), dict)):
        raise ValueError("Historical cache requires original result, status, episode, request and final-state artifacts")
    artifacts = list(sources.values()) + [entry["final_state"]]
    def artifact_path(artifact):
        if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str) or not isinstance(artifact.get("sha256"), str):
            raise ValueError("Historical artifact needs a path and SHA256")
        p = Path(artifact["path"])
        return p if p.is_absolute() else manifest_path.parent / p
    for artifact in artifacts:
        p = artifact_path(artifact)
        if file_hash(p) != artifact["sha256"]:
            raise ValueError("Historical source hash mismatch: " + p.name)
    original = read_json(artifact_path(sources["result_json"]))
    status = read_json(artifact_path(sources["status_json"]))
    identity = original.get("model_benchmark", {})
    if (original.get("scope") != "runtime" or original.get("physics") is not True
            or original.get("policy") != "external" or identity.get("task_id") != 1
            or any(original.get(k) != entry.get(v) or status.get(k) != entry.get(v)
                   for k, v in (("persona", "executed_case"), ("seed", "seed")))
            or identity.get("model") != entry.get("model") or status.get("model") != entry.get("model")
            or original.get("controller", {}).get("reasoning_effort") != entry.get("reasoning_effort")
            or original.get("time_limit_s") != entry.get("simulation_time_limit_s")
            or status.get("status") != "completed"
            or status.get("native_scores", {}).get("evaluation_fixture") is not False
            or status.get("native_scores", {}).get("strict_success") != entry.get("historical_strict_success")):
        raise ValueError("Historical manifest metadata does not match its runtime result/status")
    state = read_json(artifact_path(entry["final_state"]))
    spec = importlib.util.spec_from_file_location("example_a_private_native_checker", repository_source(ROOT / "tasks/shared_desk/task_logic.py"))
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    native = checker.evaluate(state, contract["case_id"])
    passed = native["success"]
    return {"status": "PASS" if passed else "FAIL", "scope": "historical_geometric_evidence",
            "executed_case": inferred_case, "intended_case": contract["case_id"],
            "seed": entry["seed"], "model": entry["model"], "reasoning_effort": entry["reasoning_effort"],
            "simulation_time_limit_s": entry["simulation_time_limit_s"],
            "historical_strict_success": entry["historical_strict_success"],
            "native_result": native, "manifest_sha256": file_hash(manifest_path),
            "final_state_sha256": entry["final_state"]["sha256"],
            "source_result_sha256": entry["sources"]["result_json"]["sha256"],
            "policy_input_equivalence": "not_established",
            "new_robot_policy_executions": 0,
            "limitations": manifest.get("limitations", []),
            "note": "Offline rescore of an existing measured trajectory; not a new memory-conditioned robot trial."}


def run_demo(output_dir, *, resolver=None, reuse_manifest=None):
    """Run two frontend inferences; private scoring happens after both mappings."""
    out = Path(output_dir)
    (out / "report.json").unlink(missing_ok=True)
    mapped = []
    for name in ("mira", "noah"):
        evidence = read_json(FIXTURES / "public" / (name + ".json"))
        mapped.append(run_mapping(evidence, out / name, resolver=resolver))
    contracts = read_json(FIXTURES / "private/contracts.json")["contracts"]
    by_user = {c["user_id"]: c for c in contracts}
    rows = []
    for run in mapped:
        inference, handoff = run["inference"], run["handoff"]
        contract = by_user[inference["user_id"]]
        evaluation = score_mapping(inference, contract)
        historical = (score_historical_execution(reuse_manifest, handoff["inferred_case"], contract)
                      if reuse_manifest else {"status": "NOT_EVALUATED", "reason": "No historical manifest supplied"})
        write_json(Path(run["output_dir"]) / "private/evaluation.json",
                   {"mapping": evaluation, "historical_execution": historical})
        rows.append({"user_id": inference["user_id"], "inference_status": inference["status"],
                     "inferred_case": handoff["inferred_case"], "expected_case": contract["case_id"],
                     "mapping_status": evaluation["status"], "correct_slots": evaluation["correct_slots"],
                     "instruction_equivalent": handoff["instruction_equivalent"],
                     "historical_geometric_status": historical["status"]})
    report = {"schema_version": "1.0", "scope": "example_a_component_pipeline",
              "users": rows, "user_count": len(rows),
              "correct_user_mappings": sum(r["mapping_status"] == "PASS" for r in rows),
              "correct_slots": sum(r["correct_slots"] for r in rows), "total_slots": 3 * len(rows),
              "canonical_instruction_matches": sum(r["instruction_equivalent"] for r in rows),
              "new_robot_policy_executions": 0, "new_simulator_runs": 0,
              "fresh_end_to_end_robot_result": "NOT_EVALUATED",
              "mapper_receipts": deepcopy(getattr(resolver, "receipts", [])),
              "note": "Frontend mapping is newly measured; optional geometry scores reuse historical executions."}
    write_json(out / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("demo", "infer"):
        p = sub.add_parser(name)
        p.add_argument("--output-dir", required=True)
        p.add_argument("--backend", choices=("astra", "rules"), default="astra")
        p.add_argument("--model", default="gpt-6-astra")
        p.add_argument("--effort", choices=("low", "medium", "high"), default="medium")
        p.add_argument("--codex-binary")
        p.add_argument("--timeout", type=float, default=180)
        p.add_argument("--cache-dir", default="outputs/example_a_mapper_cache")
        p.add_argument("--max-mapper-launches", type=int,
                       help="Durable CLI-launch cap for this cache/model/effort namespace; failures count")
        if name == "demo":
            p.add_argument("--reuse-manifest")
        else:
            p.add_argument("--evidence", required=True)
            p.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    args = parser.parse_args(argv)
    try:
        resolver = None
        if args.backend == "astra":
            from .memory_astra import AstraMemoryResolver
            resolver = AstraMemoryResolver(model=args.model, reasoning_effort=args.effort,
                                           codex_binary=args.codex_binary, cache_dir=args.cache_dir,
                                           timeout_s=args.timeout,
                                           max_launches=(args.max_mapper_launches if args.max_mapper_launches is not None
                                                         else 2 if args.command == "demo" else 1))
        if args.command == "demo":
            result = run_demo(args.output_dir, resolver=resolver, reuse_manifest=args.reuse_manifest)
            code = 0 if result["correct_user_mappings"] == result["user_count"] else 2
        else:
            run = run_mapping(read_json(args.evidence), args.output_dir,
                              task_instruction=args.instruction, resolver=resolver)
            result = {"user_id": run["inference"]["user_id"], "status": run["inference"]["status"],
                      "handoff_status": run["handoff"]["status"], "inferred_case": run["handoff"]["inferred_case"],
                      "output_dir": run["output_dir"], "new_robot_policy_executions": 0}
            code = 0 if run["handoff"]["status"] == "ready" else 2
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return code
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc), "new_robot_policy_executions": 0}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

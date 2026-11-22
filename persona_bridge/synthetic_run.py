"""Compatibility adapter around Haodi's mapper and the existing robot runner."""
import os
from pathlib import Path
import subprocess

from .catalog import load_task
from .instructions import personalize_instruction
from .memory import build_inference_request
from .memory_pipeline import FIXTURES, read_json, run_mapping, score_mapping, write_json


ROOT = Path(__file__).resolve().parents[1]


def _base():
    return {"subtask": "task100", "task_success": None, "persona_success": None,
            "physical_quality": None, "personalized_goal_state_success": None,
            "valid_executions": 0, "metrics": {}, "evidence": {}}


def runtime_command(args, compiled_path, case, runtime, report_path):
    """Keep the unchanged public-policy sensor interface and initial reset."""
    command = runtime.command([
        ROOT / "scripts/run_persona_bridge_task.py", "--task", args.task,
        "--instruction-file", compiled_path, "--persona", case,
        "--mode", "simulate", "--policy", args.policy, "--steps", args.steps,
        "--headless", "--initial-layout", "initial", "--cameras", args.cameras,
        "--camera-resolution", args.camera_resolution, "--report", report_path,
    ])
    if args.render:
        command += ["--capture", str(args.output / "robot/capture")]
    return command


def _execute(args, result, compiled_path, case):
    from scripts.components_runtime import resolve_runtime
    environ = dict(os.environ)
    if args.runtime_root is not None:
        environ["PRB_RUNTIME_ROOT"] = str(args.runtime_root)
    runtime = resolve_runtime(ROOT, environ=environ)
    robot_dir = args.output / "robot"
    robot_dir.mkdir(parents=True, exist_ok=True)
    native_path = robot_dir / "native_result.json"
    command = runtime_command(args, compiled_path, case, runtime, native_path)
    write_json(robot_dir / "execution_config.json", {"command": command, "runtime": runtime.record(),
               "policy": args.policy, "seed": None, "evaluation_case": case,
               "instruction_file": str(compiled_path), "timeout_s": args.timeout})
    result["evidence"].update(execution_config=str(robot_dir / "execution_config.json"),
                              execution_log=str(robot_dir / "execution.log"))
    with runtime.lock(), (robot_dir / "execution.log").open("w") as log:
        try:
            process = subprocess.run(command, cwd=ROOT, env=runtime.environment(ROOT, environ=environ),
                                     stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
        except subprocess.TimeoutExpired:
            return {**result, "status": "BLOCKED", "execution_status": "TIMEOUT",
                    "reason": "Synthetic robot runner timed out; no valid trial was scored"}
    result["metrics"]["runner_exit_code"] = process.returncode
    if process.returncode != 0 or not native_path.is_file():
        return {**result, "status": "BLOCKED", "execution_status": "RUNNER_FAILED",
                "reason": "Robot runner did not produce a successful process and a native result; inspect execution.log"}
    native = read_json(native_path)
    result["evidence"]["native_result"] = str(native_path)
    if native.get("mode") != "simulate" or type(native.get("physics_steps")) is not int or native["physics_steps"] <= 0:
        return {**result, "status": "BLOCKED", "execution_status": "INVALID_EXECUTION_EVIDENCE",
                "reason": "Native result is not a fresh physics policy execution"}
    # Several legacy checkers expose one personalized native success flag only.
    # It cannot be decomposed into generic task and persona scores by renaming.
    for field in ("task_success", "persona_success", "physical_quality", "personalized_goal_state_success"):
        if type(native.get(field)) is bool:
            result[field] = native[field]
    if result["personalized_goal_state_success"] is None and type(native.get("success")) is bool:
        result["personalized_goal_state_success"] = native["success"]
    result["metrics"].update(native_personalized_success=native.get("success"),
                              physics_steps=native["physics_steps"], native_metrics=native.get("metrics", {}))
    result.update(status="COMPLETED", execution_status="EXECUTED", valid_executions=1,
                  metric_scope="Native personalized checker; separate task/persona values are null unless the native checker emits them")
    return result


def run(args):
    result = _base()
    spec = load_task(args.task)
    result["task_id"] = spec.id
    instruction = args.instruction or spec.instruction
    args.output.mkdir(parents=True, exist_ok=True)
    if args.profile is not None:
        # Preserve the existing explicit-preference compiler, without calling it
        # Astra profile inference or inventing memory evidence.
        compiled = personalize_instruction(instruction, read_json(args.profile), task=args.task)
        compiled_path = args.output / "private/compiled_instruction.json"
        write_json(compiled_path, compiled)
        result["backend"] = "explicit_preference_compiler"
        result["evidence"]["compiled_instruction"] = str(compiled_path)
        result["metrics"]["mapping"] = {"status": compiled["status"], "method": "explicit_preference_compiler"}
        case = compiled.get("evaluation_binding", {}).get("case_id")
        ready = compiled["status"] == "ready" and case is not None
        if args.prepare_only:
            return {**result, "status": "PREPARED", "execution_status": "NOT_RUN"}
    else:
        if spec.id != 1:
            raise ValueError("Haodi's profile/memory mapper currently supports Task 1 only; pass --profile for another registered synthetic task")
        source = args.evidence or FIXTURES / "public/mira.json"
        evidence = read_json(source)
        request = build_inference_request(evidence, instruction)
        write_json(args.output / "public/inference_request.json", request)
        result["evidence"]["inference_request"] = str(args.output / "public/inference_request.json")
        result["user_id"] = evidence["user_id"]
        if args.prepare_only:
            return {**result, "status": "PREPARED", "execution_status": "NOT_RUN",
                    "backend": "not_called"}
        if args.backend == "api":
            raise ValueError("The imported Haodi memory workflow supports local Codex or explicit rules; API backend is not wired")
        resolver = None
        if args.backend == "codex":
            from .memory_astra import AstraMemoryResolver
            resolver = AstraMemoryResolver(model=args.model, reasoning_effort=args.reasoning_effort,
                codex_binary=args.codex_binary, cache_dir=args.cache_dir or args.output / "private/mapper_cache",
                timeout_s=args.mapper_timeout, max_launches=args.max_mapper_launches)
        result["backend"] = "codex_cli" if resolver is not None else "rules"
        try:
            mapping = run_mapping(evidence, args.output, task_instruction=instruction, resolver=resolver)
        finally:
            if resolver is not None:
                write_json(args.output / "private/mapper_receipts.json", resolver.receipts)
        inference, handoff = mapping["inference"], mapping["handoff"]
        result["metrics"]["mapping"] = {"status": inference["status"], "method": inference["method"],
                                          "handoff_status": handoff["status"]}
        result["evidence"].update(inference=str(args.output / "public/inference_result.json"),
                                  handoff=str(args.output / "private/handoff_receipt.json"))
        case = handoff["inferred_case"]
        ready = handoff["status"] == "ready"
        compiled_path = args.output / "private/compiled_instruction.json"
        # Only the released authored fixtures have independent private expected
        # answers. An arbitrary input user ID is not proof of their contract.
        known = {str((FIXTURES / "public" / (name + ".json")).resolve()) for name in ("mira", "noah")}
        if str(Path(source).resolve()) in known:
            contracts = read_json(FIXTURES / "private/contracts.json")["contracts"]
            contract = next(c for c in contracts if c["user_id"] == inference["user_id"])
            result["metrics"]["mapping"]["evaluation"] = score_mapping(inference, contract)
            if args.policy and contract["case_id"] != case:
                return {**result, "status": "BLOCKED", "execution_status": "MAPPING_CONTRACT_MISMATCH",
                        "reason": "Inferred case differs from the frozen intended-user contract; do not score the wrong user's target"}
    if not ready:
        return {**result, "status": "BLOCKED", "execution_status": "MAPPING_INCOMPLETE",
                "reason": "Profile inference is incomplete or does not bind to an existing native evaluation case"}
    if not args.policy:
        return {**result, "status": "MAPPING_ONLY", "execution_status": "MAPPING_ONLY",
                "reason": "Haodi's default mapper prepares the legacy policy handoff; pass --policy module:factory to execute the existing synthetic runtime"}
    return _execute(args, result, compiled_path, case)

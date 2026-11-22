"""CPU-only consistency audit for exact registered ARCTIC grasp inference.

Reuses the existing model receipt validator and ordered action-prefix auditor.
No SDK, broker or model is launched. Audit PASS is inference/action-artifact
consistency only, NEVER a task, grasp, runtime-health or persona PASS. A separate
execution audit must authenticate physical measurements and frozen source/assets.
The caller supplies the expected contract SHA; this CLI does not receive or
independently verify that contract's contents or freeze chronology.

Integration assumptions: one fresh AutonomousPlanner attempt, the existing
local Astra broker's v1 prompt, unchanged build_task/response_schema metadata,
and events written by the future environment's record(events). Rejected or
incomplete invocations are retained evidence but cannot pass this strict audit.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from audit_autonomous_astra import check_authorized_events, digest, read, require
from arctic_autonomous_policy import build_task, response_schema, SUPPORTED
from arctic_grasp_quality import quality_contract_sha256
from v2d_contact_astra_policy import MODEL, EFFORT, validate_response
from persona_robot_bench.external_controller import ControllerError

ROOT = Path(__file__).resolve().parents[1]
SCOPE = "ARCTIC_TASK_ONLY_INFERENCE_AND_ACTION_ARTIFACT_CONSISTENCY"
SCHEMA_MARKER = "\n\nFULL RESPONSE SCHEMA (action fields are part of the interface):\n"
REQUEST_MARKER = "\n\nSIMULATOR REQUEST:\n"
FORBIDDEN_INPUT_KEYS = {
    "future_trajectory", "source_future", "source_trajectory", "query_trajectory",
    "query_motion", "reference_trajectory", "reference_motion", "reference_actions",
    "gold_actions", "winning_sequence", "expected_action_sequence", "source_files",
    "raw_motion", "variation_id",
}


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _same(a, b):
    # Preserve JSON numeric/boolean distinctions that Python equality conflates.
    return _json(a) == _json(b)


def matches_request_schema(actual, base, request_id):
    """Accept the frozen schema or its exact per-request identity binding.

    Historical planner receipts used the base schema. Current AutonomousPlanner
    additionally narrows request_id to this envelope's ID before writing it.
    No action bounds or other schema fields may change in either form.
    """
    if _same(actual, base):
        return True
    if not isinstance(request_id, str) or not request_id:
        return False
    bound = copy.deepcopy(base)
    bound["properties"]["request_id"]["enum"] = [request_id]
    return _same(actual, bound)


def _load(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "Missing or aliased evidence file: " + str(path))
    result = read(path)
    _json(result)
    return result


def _check_no_answer_inputs(value):
    if isinstance(value, dict):
        require(not (set(value) & FORBIDDEN_INPUT_KEYS), "Request contains withheld query/reference input fields")
        for child in value.values():
            _check_no_answer_inputs(child)
    elif isinstance(value, list):
        for child in value:
            _check_no_answer_inputs(child)


def _instructions_from_broker():
    """Read the existing frozen v1 literal safely; never import/execute broker code."""
    tree = ast.parse((ROOT/"scripts/astra_broker.py").read_text())
    serve = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "serve")
    nodes = [n.value for n in ast.walk(serve) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "instructions" for t in n.targets)]
    require(len(nodes) == 1, "Cannot bind the current broker instruction literal")
    def literal(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return "".join(literal(n) for n in node.values)
        if (isinstance(node, ast.FormattedValue) and isinstance(node.value, ast.Name)
                and node.value.id == "effort" and node.format_spec is None and node.conversion == -1):
            return EFFORT
        raise ValueError("Unsupported dynamic broker instruction expression")
    return literal(nodes[0])


def bound_inference_schema(request):
    schema = copy.deepcopy(request["response_schema"])
    for name, value in (("request_id", request["request_id"]), ("model", MODEL), ("reasoning_effort", EFFORT)):
        schema["properties"][name]["enum"] = [value]
    return schema


def expected_v1_prompt(request):
    """The exact existing v1 broker construction; no new prompting framework."""
    return (_instructions_from_broker() + SCHEMA_MARKER + json.dumps(bound_inference_schema(request))
            + REQUEST_MARKER + json.dumps({k: v for k, v in request.items() if k != "response_schema"}))


def check_task_identity(request, number, frozen_contract_sha256, source_index_record):
    require(isinstance(request, dict) and set(request) == {
        "protocol_version", "request_id", "attempt_id", "created_at", "expires_at",
        "expected_model", "expected_reasoning_effort", "task", "observation", "response_schema",
    }, "Request differs from the existing AutonomousPlanner envelope")
    require(type(request.get("protocol_version")) is int and request["protocol_version"] == 1,
            "Unknown request protocol")
    require(request.get("expected_model") == MODEL and request.get("expected_reasoning_effort") == EFFORT,
            "Request model/effort differs from Astra Medium")
    task = request.get("task")
    require(isinstance(task, dict), "Missing task metadata")
    workspace, budget = task.get("workspace"), task.get("budget")
    require(isinstance(workspace, dict) and isinstance(budget, dict), "Missing frozen workspace/budget metadata")
    expected = build_task(number, source_index_record, frozen_contract_sha256,
                          workspace_limit_m=workspace.get("limit_m_per_axis"),
                          max_decisions=budget.get("max_decisions"), max_actions=budget.get("max_actions"),
                          max_sim_seconds=budget.get("max_sim_seconds"),
                          motor_capabilities=task.get("motor_capabilities"))
    from v2d_profile_handoff import attach_public_handoff
    attach_public_handoff(expected, ROOT)
    require(_same(task, expected), "Task identity/scope/persona/contract metadata differs from build_task")
    require(matches_request_schema(request.get("response_schema"), response_schema(workspace["limit_m_per_axis"],
                  motor_capabilities=expected["motor_capabilities"]), request.get("request_id")),
            "Action schema differs from the frozen bounded ARCTIC protocol")
    observation = request.get("observation")
    require(isinstance(observation, dict) and _number(observation.get("time_s")) and observation["time_s"] >= 0,
            "Observation lacks a finite measured time")
    if "source_identity" in observation:
        require(_same(observation["source_identity"], expected["source_identity"]), "Observation source identity differs")
    if "current_user" in observation:
        require(observation["current_user"] == expected["source_identity"]["user_id"], "Observation user differs")
    if "persona" in observation:
        require(_same(observation["persona"], expected["persona"]), "Observation invents an applicable persona")
    for key, value in (("source_persona_outcome", "NOT_VALIDATED"), ("designed_persona_outcome", "N/A")):
        if key in observation:
            require(observation[key] == value, "Observation changes " + key)
    _check_no_answer_inputs({"task": task, "observation": observation})
    return expected


def _inventory(paths, label):
    result = {}
    for path in sorted(paths):
        record = _load(path)
        identity = record.get("request_id") if isinstance(record, dict) else None
        require(isinstance(identity, str) and identity, "Missing " + label + " request identity")
        require(identity not in result, "Duplicate " + label + " request identity")
        result[identity] = (path, record)
    return result


def _check_events(decisions, events, requests, task):
    require(isinstance(events, list) and bool(events), "No executed action evidence")
    plans = {d["request_id"]: d["actions"] for d in decisions}
    order = {d["request_id"]: i for i, d in enumerate(decisions)}
    offsets = {identity: 0 for identity in plans}
    for i, event in enumerate(events):
        require(isinstance(event, dict) and type(event.get("index")) is int and event["index"] == i,
                "Action event index/shape is invalid")
        identity = event.get("request_id")
        require(isinstance(identity, str) and identity in plans, "Executed action has no verified model request")
        require(_number(event.get("start_s")) and _number(event.get("end_s"))
                and event["start_s"] >= 0 and event["end_s"] >= event["start_s"], "Invalid measured event times")
        require(event["start_s"] >= requests[identity][1]["observation"]["time_s"]-1e-6,
                "Action predates its model observation")
        result = event.get("result")
        require(isinstance(result, dict) and result.get("status") in ("success", "failed"), "Missing action result")
        require("finished" not in result or type(result["finished"]) is bool, "Invalid terminal flag")
        require(not result.get("finished") or event.get("action", {}).get("skill") == "done",
                "A nonterminal skill silently terminated the episode")
        if event.get("action", {}).get("skill") == "done":
            require(result.get("finished") is True, "done did not record policy termination")
        k = offsets[identity]
        require(k < len(plans[identity]) and _same(event.get("action"), plans[identity][k]),
                "Executed action/parameters differ from the actual model plan prefix")
        offsets[identity] += 1
    # Existing shared checker enforces monotonic plan use, nonoverlap and fresh
    # decisions after failure/observe, and rejects any action after completion.
    check_authorized_events(decisions, events)
    require(set(e["request_id"] for e in events) == set(plans), "A verified inference has no recorded executed action")
    budget = task["budget"]
    require(len(events) <= budget["max_actions"], "Executed action budget exceeded")
    first_time = requests[decisions[0]["request_id"]][1]["observation"]["time_s"]
    require(events[-1]["end_s"]-first_time <= budget["max_sim_seconds"]+1e-6, "Measured simulation budget exceeded")
    for d in decisions:
        identity = d["request_id"]
        prior = [e for e in events if order[e["request_id"]] < order[identity]]
        observation = requests[identity][1]["observation"]
        require(_same(observation.get("execution_history"), prior[-12:]), "Request history differs from actual executed actions")
        if prior:
            require(observation["time_s"] >= prior[-1]["end_s"]-1e-6, "Replan observation predates preceding execution")
        own = [e for e in events if e["request_id"] == identity]
        last = own[-1]
        if len(own) < len(d["actions"]) and last["result"]["status"] == "success" and last["action"]["skill"] != "observe" and not last["result"].get("finished"):
            terminal_budget_cut = (last is events[-1] and (len(events) >= budget["max_actions"]
                or last["end_s"]-first_time >= budget["max_sim_seconds"]-1e-6))
            require(terminal_budget_cut, "Successful plan remainder discarded without failure/observe/done or a terminal budget cut")


def audit(events_path, spool, inference, number, frozen_contract_sha256):
    """Verify one complete accepted attempt; raise on missing or rejected records."""
    require(type(number) is int and number in SUPPORTED, "Unsupported ARCTIC clip")
    require(isinstance(frozen_contract_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", frozen_contract_sha256),
            "An explicit expected frozen contract SHA-256 is required")
    events_path, spool, inference = map(Path, (events_path, spool, inference))
    events = _load(events_path)
    requests = _inventory(spool.glob("*/requests/*.json"), "spool")
    invocations = _inventory(inference.glob("*/invocation.json"), "inference")
    require(bool(requests) and set(requests) == set(invocations), "Missing, extra or rejected request/invocation inventory")
    index_path = ROOT/"motion_player/index.json"
    index = _load(index_path)
    source = [r for r in index["samples"] if r.get("number") == number]
    require(len(source) == 1, "Canonical source index identity is missing/ambiguous")
    records = sorted(requests.values(), key=lambda pair: pair[0].name)
    attempts = {r["attempt_id"] for _, r in records}
    require(len(attempts) == 1, "Multiple attempts mixed into one audit")
    attempt = next(iter(attempts))
    require(isinstance(attempt, str) and re.fullmatch(r"v2d-autonomous-[0-9a-f]{32}", attempt),
            "Unexpected existing AutonomousPlanner attempt identity")
    decisions, evidence, canonical_task = [], {str(events_path): digest(events_path), str(index_path): digest(index_path)}, None
    if (ROOT/"profile_policy_input.json").is_file():
        from v2d_profile_handoff import attach_public_handoff
        attach_public_handoff({"clip_id": number}, ROOT)
        prepared_path = ROOT/"prepared.json"
        metadata = _load(prepared_path)["profile_handoff"]
        for path in [ROOT/"profile_policy_input.json", prepared_path,
                     ROOT/"scripts/v2d_profile_handoff.py",
                     *[ROOT/"profile_binding"/name for name in metadata["binding_files"]]]:
            evidence[str(path)] = digest(path)
    for i, (request_path, request) in enumerate(records):
        identity = f"{attempt}-{i:03d}"
        require(request.get("request_id") == identity and request_path.name == f"{i:03d}.json"
                and request_path.parent.parent.name == attempt, "Request sequence/path identity differs")
        task = check_task_identity(request, number, frozen_contract_sha256, source[0])
        if canonical_task is None: canonical_task = task
        require(_same(task, canonical_task), "Workspace/budget/task metadata changed within the attempt")
        require(len(records) <= task["budget"]["max_decisions"], "Model decision budget exceeded")
        response_path = request_path.parent.parent/"responses"/request_path.name
        receipt_path = response_path.with_suffix(".receipt.json")
        require(not response_path.with_suffix(".broker-error.json").exists(), "Accepted response has an unresolved broker error")
        response, receipt = _load(response_path), _load(receipt_path)
        request_raw, response_raw = request_path.read_bytes(), response_path.read_bytes()
        validate_response(response, receipt, request, request_raw, response_raw)
        invocation_path, invocation = invocations[identity]
        folder = invocation_path.parent
        require(folder.name == hashlib.sha256(identity.encode()).hexdigest()[:16], "Inference directory does not match the existing broker's request digest")
        require(_same(invocation, receipt), "Spool receipt differs from actual broker invocation")
        require(invocation.get("broker_policy_version") == "v1", "ARCTIC pilot requires prompt policy v1")
        require(invocation.get("hint_provenance") is None and invocation.get("exact_duplicate_aliases") == {},
                "Source/query hints or aliases were injected into the model request")
        require(invocation.get("hint_status", {}).get("status") == "disabled", "Hint state is not explicitly disabled")
        for key in ("created_at", "expires_at"):
            require(_number(request.get(key)), "Request wall-clock bounds are missing")
        start, finish = invocation.get("started_unix"), invocation.get("finished_unix")
        require(_number(start) and _number(finish) and request["created_at"] <= start <= finish <= request["expires_at"],
                "Invocation is outside its recorded request lifetime")
        if invocation.get("backend", "codex") == "codex":
            command = invocation.get("command", [])
            require(isinstance(command, list) and all(isinstance(x, str) for x in command)
                    and command.count("-m") == 1 and command.count("-s") == 1
                    and command[command.index("-s")+1:command.index("-s")+2] == ["read-only"]
                    and all(flag in command for flag in ("exec", "--ignore-user-config", "--ephemeral", "--json")),
                    "Actual invocation is not the existing read-only ephemeral Codex route")
            require([c for c in command if c.startswith("model_reasoning_effort=")] == [f'model_reasoning_effort="{EFFORT}"'],
                    "Conflicting actual model effort configuration")
            # Exact current broker argv prevents a second long-form model/config,
            # prompt suffix, resume command or tool override from hiding alongside
            # the otherwise valid short-form flags checked by validate_response.
            require(len(command) == 17 and Path(command[0]).name == "codex" and command[1:] == [
                "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
                "-C", str(inference.resolve()), "-m", MODEL,
                "-c", f'model_reasoning_effort="{EFFORT}"', "-s", "read-only",
                "--json", "-o", str((folder/"response.json").resolve()), "-",
            ], "Actual invocation differs from the exact existing broker command")
            require(Path(command[command.index("-C")+1]).resolve() == inference.resolve()
                    and Path(command[command.index("-o")+1]).resolve() == (folder/"response.json").resolve(),
                    "Actual invocation working/output paths differ from inference artifacts")
        require(isinstance(invocation.get("remote_request"), str)
                and Path(invocation["remote_request"]).resolve() == request_path.resolve(),
                "Actual invocation points to a different request")
        require(digest(folder/"request.json") == digest(request_path), "Inference request bytes differ")
        require(digest(folder/"response.json") == digest(response_path), "Inference response bytes differ")
        require(_same(_load(folder/"schema.json"), bound_inference_schema(request)), "Broker schema differs beyond identity binding")
        prompt_path = folder/"prompt.txt"
        require(digest(prompt_path) == invocation.get("prompt_sha256"), "Prompt hash differs")
        require(prompt_path.read_text() == expected_v1_prompt(request), "Actual v1 prompt differs from frozen broker/schema/request construction")
        require(_same(_load(folder/"hint.json"), {"hint": None, "status": "disabled"}),
                "Actual hint artifact is not disabled")
        if invocation.get("backend", "codex") == "api":
            from astra_provider import audit_provider_evidence
            provider_files = audit_provider_evidence(folder, invocation, request,
                request_path.read_bytes(), response_path.read_bytes())
        else:
            require((folder / "stderr.log").is_file(), "Missing original model stderr log")
            wire_path = folder/"events.jsonl"
            wire = [json.loads(line) for line in wire_path.read_text().splitlines() if line.strip()]
            require(bool(wire) and all(isinstance(e, dict) and isinstance(e.get("type"), str) for e in wire),
                    "Malformed actual model event stream")
            require(not any(e["type"] in ("turn.failed", "error") for e in wire), "Model invocation recorded a failure")
            require(sum(e.get("type") == "turn.completed" for e in wire) == 1, "Missing or ambiguous completed model invocation")
            require(wire[-1]["type"] == "turn.completed", "Model events continue after the completed invocation")
            messages = []
            for event in wire:
                item = event.get("item")
                if isinstance(item, dict):
                    require(item.get("type") in ("reasoning", "agent_message"), "Model used an undeclared tool or side channel")
                    if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                        messages.append(item["text"])
            require(bool(messages) and _same(json.loads(messages[-1]), response), "Saved response differs from the actual final model message")
            provider_files = [wire_path, folder / "stderr.log"]
        decisions.append({"request_id": identity, "time_s": request["observation"]["time_s"],
                          "actions": [s["action"] for s in response["steps"]],
                          "request_sha256": digest(request_path), "response_sha256": digest(response_path)})
        for path in (request_path, response_path, receipt_path, invocation_path, folder/"request.json",
                     folder/"response.json", folder/"schema.json", folder/"hint.json", prompt_path, *provider_files):
            evidence[str(path)] = digest(path)
    _check_events(decisions, events, requests, canonical_task)
    result = {"status": "PASS_ARCTIC_INFERENCE_ACTION_PROVENANCE", "scope": SCOPE,
            "model": MODEL, "reasoning_effort": EFFORT, "prompt_policy": "v1", "clip_id": number,
            "source_identity": canonical_task["source_identity"], "attempt_id": attempt,
            "frozen_contract_sha256": frozen_contract_sha256, "model_calls": len(decisions),
            "executed_actions": len(events), "task_success_not_implied": True,
            "task_outcome": "NOT_EVALUATED_BY_INFERENCE_AUDIT", "physics_health_not_implied": True,
            "source_persona_outcome": "NOT_VALIDATED", "designed_persona_outcome": "N/A",
            "contract_content_and_freeze_chronology_verified": False,
            "independent_physical_execution_audit_required": True,
            "auditor_sha256": digest(Path(__file__)), "broker_sha256": digest(ROOT/"scripts/astra_broker.py"),
            "policy_contract_sha256": digest(ROOT/"scripts/arctic_autonomous_policy.py"),
            "source_registry_sha256": digest(ROOT/"scripts/arctic_grab_registry.py"),
            "checker_config_sha256": canonical_task["success_criteria"]["config_sha256"],
            "physical_quality_contract_sha256": quality_contract_sha256(),
            "motor_capabilities": canonical_task["motor_capabilities"], "budget": canonical_task["budget"],
            "task_semantics_version": canonical_task["task_semantics_version"], "evidence_sha256": evidence}
    if "profile_memory_context" in canonical_task:
        context = canonical_task["profile_memory_context"]
        result["profile_handoff"] = {"sha256": digest(ROOT/"profile_policy_input.json"),
            "binding": context["binding"], "support_count": len(context["support"]),
            "source_persona_evaluation": "NOT_EVALUATED"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("events", "spool", "inference", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--number", type=int, choices=sorted(SUPPORTED), required=True)
    parser.add_argument("--frozen-contract-sha256", required=True)
    args = parser.parse_args()
    if args.out.exists(): parser.error("--out must be fresh; previous evidence is never overwritten")
    try:
        result = audit(args.events, args.spool, args.inference, args.number, args.frozen_contract_sha256)
        code = 0
    except (OSError, ValueError, KeyError, TypeError, StopIteration, ControllerError) as exc:
        result = {"status": "FAIL_ARCTIC_INFERENCE_ACTION_PROVENANCE", "scope": SCOPE,
                  "error": type(exc).__name__+": "+str(exc), "task_success_not_implied": True,
                  "source_persona_outcome": "NOT_VALIDATED", "designed_persona_outcome": "N/A"}
        code = 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "evidence_sha256"}))
    return code


if __name__ == "__main__": raise SystemExit(main())

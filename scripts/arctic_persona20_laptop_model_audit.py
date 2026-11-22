# Same native inference/motor audit; explicit cross-part public-task/observation ABI.
"""CPU audit of full-G1 broker receipts, measured inputs and motor authorization."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import arctic_persona20_laptop_model_policy as policy
import arctic_persona20_laptop_model_worker as runner
import prepare_arctic_g1_candidate as base
from arctic_trace_io import iter_trace
from audit_arctic_inference import (_load, _inventory, _same, _check_events, _check_no_answer_inputs,
                                    expected_v1_prompt, bound_inference_schema, matches_request_schema)
from v2d_contact_astra_policy import validate_response


def check_motor_authorization(frames, events, candidate):
    """Every recorded target must match the received native action's exact ramp."""
    current = dict(candidate["initial_joint_positions_rad"])
    segments = []
    dt = candidate["physics_dt_s"]
    for event in events:
        action = event["action"]
        start, end = round(event["start_s"] / dt), round(event["end_s"] / dt)
        previous = dict(current)
        try:
            native = policy.decode_action(action, candidate, current)
        except Exception:
            policy.require(end == start and event["result"]["status"] == "failed", "Invalid model action changed physical time")
            native = None
        if end > start:
            duration = native["duration_s"] if native else (2. if action["skill"] == "done" else action["duration_s"])
            steps = max(1, round(duration / dt))
            policy.require(end - start == steps, "Physical action callbacks differ from the authorized duration")
            if native: current.update(native["joint_targets_rad"])
            segments.append((start, end, previous, dict(current)))
    for frame in frames:
        callback = frame.get("observed_physics_step_callbacks")
        policy.require(type(callback) is int and callback >= 0, "Missing actual callback index")
        policy.require(abs(frame["t"] - callback * dt) <= 2e-5, "Raw measured clock/callback disagreement")
        expected = dict(candidate["initial_joint_positions_rad"])
        for start, end, before, after in segments:
            if callback >= end:
                expected = after
            elif callback >= start:
                w = (callback - start) / (end - start)
                w = w * w * (3. - 2. * w)
                expected = {name: before[name] * (1. - w) + after[name] * w for name in before}
                break
            else: break
        names, targets = frame.get("joint_names"), frame.get("joint_targets_rad")
        policy.require(isinstance(names, list) and len(names) == len(set(names)) and set(names) == set(expected)
                       and isinstance(targets, list) and len(targets) == len(names), "Raw robot target binding differs")
        policy.require(all(type(v) in (int, float) and math.isfinite(v) and abs(v - expected[n]) <= 2e-7
                           for n, v in zip(names, targets)), "Recorded robot motor target was not authorized by the model")


def check_measured_observation(value, by_hash, candidate):
    observation = dict(value)
    observation.pop("execution_history", None)
    frame = by_hash.get(observation.get("measured_frame_sha256"))
    policy.require(frame is not None and _same(observation, policy.public_observation(frame, candidate)),
                   "Model observation differs from its actual recorded measured frame")
    _check_no_answer_inputs(observation)
    return frame


def audit(job, episode):
    job, episode = Path(job).resolve(strict=True), Path(episode).resolve(strict=True)
    contract, candidate, task = runner.load_job(job)
    events_path = episode / "autonomous_events.json"
    events = _load(events_path)
    requests = _inventory((job / "spool").glob("*/requests/*.json"), "full-G1 request")
    invocations = _inventory((job / "inference").glob("*/invocation.json"), "full-G1 invocation")
    policy.require(requests and set(requests) == set(invocations), "Missing, rejected or extra inference requests")
    records = sorted(requests.values(), key=lambda pair: pair[0].name)
    attempts = {r["attempt_id"] for _, r in records}
    policy.require(len(attempts) == 1 and len(records) <= policy.MAX_DECISIONS, "Multiple attempts or excess decisions")
    attempt = next(iter(attempts)); decisions, evidence = [], []
    policy.require(isinstance(attempt, str) and re.fullmatch(r"v2d-autonomous-[0-9a-f]{32}", attempt), "Unexpected AutonomousPlanner attempt identity")
    frames = list(iter_trace(episode / "trace.jsonl.gz"))
    by_hash = {policy.json_hash(frame): frame for frame in frames}
    for index, (request_path, request) in enumerate(records):
        identity = f"{attempt}-{index:03d}"
        policy.require(request.get("request_id") == identity and request_path.name == f"{index:03d}.json"
                       and request_path.parent.parent.name == attempt, "Request sequence differs")
        policy.require(_same(request.get("task"), task) and matches_request_schema(request.get("response_schema"), policy.response_schema(candidate), identity), "Full-G1 public task/schema differs from the frozen contract")
        policy.require(request.get("expected_model") == policy.MODEL and request.get("expected_reasoning_effort") == policy.EFFORT, "Request changed model/effort")
        check_measured_observation(request["observation"], by_hash, candidate)
        _check_no_answer_inputs(task)
        response_path = request_path.parent.parent / "responses" / request_path.name
        receipt_path = response_path.with_suffix(".receipt.json")
        policy.require(not response_path.with_suffix(".broker-error.json").exists(), "Accepted inference has an unresolved broker error")
        response, receipt = _load(response_path), _load(receipt_path)
        validate_response(response, receipt, request, request_path.read_bytes(), response_path.read_bytes())
        invocation_path, invocation = invocations[identity]
        folder, inference = invocation_path.parent, (job / "inference").resolve()
        policy.require(folder.name == hashlib.sha256(identity.encode()).hexdigest()[:16] and _same(invocation, receipt), "Broker invocation/receipt identity differs")
        policy.require(invocation.get("broker_policy_version") == "v1" and invocation.get("hint_provenance") is None
                       and invocation.get("exact_duplicate_aliases") == {} and invocation.get("hint_status", {}).get("status") == "disabled",
                       "Broker prompt policy/hints differ from the approved route")
        if invocation.get("backend", "codex") == "codex":
            command = invocation.get("command", [])
            expected = ["exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check", "-C", str(inference),
                        "-m", policy.MODEL, "-c", f'model_reasoning_effort="{policy.EFFORT}"', "-s", "read-only", "--json", "-o", str((folder / "response.json").resolve()), "-"]
            policy.require(len(command) == 17 and Path(command[0]).name == "codex" and command[1:] == expected, "Actual invocation is not the exact existing read-only Medium CLI route")
        start, finish = invocation.get("started_unix"), invocation.get("finished_unix")
        policy.require(type(start) in (int, float) and type(finish) in (int, float)
                       and request["created_at"] <= start <= finish <= request["expires_at"], "Inference lifetime differs")
        policy.require(Path(invocation.get("remote_request", "")).resolve() == request_path.resolve(), "Invocation points to another request")
        for a, b in ((folder / "request.json", request_path), (folder / "response.json", response_path)):
            policy.require(base.digest(a) == base.digest(b), "Broker request/response bytes differ")
        policy.require(_same(_load(folder / "schema.json"), bound_inference_schema(request)), "Actual broker schema differs")
        prompt = folder / "prompt.txt"
        policy.require(base.digest(prompt) == invocation.get("prompt_sha256") and prompt.read_text() == expected_v1_prompt(request), "Actual model prompt differs")
        policy.require(_same(_load(folder / "hint.json"), {"hint": None, "status": "disabled"}), "Hints were injected")
        if invocation.get("backend", "codex") == "api":
            from astra_provider import audit_provider_evidence
            provider_files = audit_provider_evidence(folder, invocation, request,
                request_path.read_bytes(), response_path.read_bytes())
        else:
            policy.require((folder / "stderr.log").is_file(), "Missing original model stderr log")
            wire_path = folder / "events.jsonl"
            wire = [json.loads(line) for line in wire_path.read_text().splitlines() if line.strip()]
            policy.require(wire and all(isinstance(e, dict) and isinstance(e.get("type"), str) for e in wire), "Malformed model wire events")
            policy.require(not any(e["type"] in ("turn.failed", "error") for e in wire) and
                           sum(e.get("type") == "turn.completed" for e in wire) == 1 and wire[-1]["type"] == "turn.completed", "Model invocation did not complete exactly once")
            messages = []
            for event in wire:
                item = event.get("item")
                if isinstance(item, dict):
                    policy.require(item.get("type") in ("reasoning", "agent_message"), "Model used an undeclared tool/side channel")
                    if event.get("type") == "item.completed" and item.get("type") == "agent_message": messages.append(item["text"])
            policy.require(messages and _same(json.loads(messages[-1]), response), "Model message differs from saved output")
            provider_files = [wire_path]
        decisions.append({"request_id": identity, "time_s": request["observation"]["time_s"],
            "actions": [step["action"] for step in response["steps"]], "request_sha256": base.digest(request_path), "response_sha256": base.digest(response_path)})
        evidence.extend(base.artifact(p) for p in (request_path, response_path, receipt_path, invocation_path, prompt, *provider_files))
    _check_events(decisions, events, requests, task)
    check_motor_authorization(frames, events, candidate)
    return {"status": "PASS_FULL_G1_INFERENCE_ACTION_PROVENANCE", "model": policy.MODEL, "reasoning_effort": policy.EFFORT,
        "number": contract["number"], "task_key": task["key"], "frozen_contract_sha256": base.digest(job / "contract.json"),
        "model_calls": len(decisions), "executed_actions": len(events), "measured_observations_authenticated": len(records),
        "all_recorded_motor_targets_authorized": True, "evidence": evidence,
        "task_success_implied": False, "runtime_health_implied": False, "source_persona_outcome": "NOT_VALIDATED"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True); parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv); result = audit(args.job, args.episode); base.save(args.out, result)
    print(json.dumps({key: result[key] for key in ("status", "model_calls", "executed_actions")}))


if __name__ == "__main__": main()

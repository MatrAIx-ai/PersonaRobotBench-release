#!/usr/bin/env python3
"""Relay simulator observations to Codex or a native HTTPS Responses planner.

The model only returns schema-validated skill commands. Credentials stay on the
local machine; request, invocation, response, and token logs stay in --work.
Run alongside rollout --policy external --controller-dir REMOTE_SPOOL.
"""
import argparse
import concurrent.futures
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback

try:
    from .astra_process import STOPPING, install_shutdown_handlers, run_group
    from .astra_prompt import v2_prompt
    from .astra_capabilities import CONTROL_CAPABILITIES_VERSION, load_attempt_policies, validate_attempt_policies, v3_prompt
    from .astra_capabilities import diagnosis_provenance, v4_prompt
    from .astra_provider import run_api, validate_provider_receipt, audit_provider_evidence, environment_names, api_configuration, api_protocol, PROVIDERS
    from .astra_provider import (IDENTITY_ATTEMPT_FILES, strict_json, request_id_mismatch_only, codex_event_usage, codex_completed_usage,
                                reserve_codex_attempt, audit_codex_identity_retry, validate_action_schema, require_identity_retry_task)
except ImportError:  # Direct script invocation.
    from astra_process import STOPPING, install_shutdown_handlers, run_group
    from astra_prompt import v2_prompt
    from astra_capabilities import CONTROL_CAPABILITIES_VERSION, load_attempt_policies, validate_attempt_policies, v3_prompt
    from astra_capabilities import diagnosis_provenance, v4_prompt
    from astra_provider import run_api, validate_provider_receipt, audit_provider_evidence, environment_names, api_configuration, api_protocol, PROVIDERS
    from astra_provider import (IDENTITY_ATTEMPT_FILES, strict_json, request_id_mismatch_only, codex_event_usage, codex_completed_usage,
                               reserve_codex_attempt, audit_codex_identity_retry, validate_action_schema, require_identity_retry_task)


def run(command, **kwargs):
    return run_group(command, check=True, text=True, **kwargs)


TRANSPORT_ERROR_DIR = None


def transport(operation):
    """Retry only SSH transport exit 255; never retry model inference here."""
    for attempt in range(1, 4):
        try:
            return operation()
        except subprocess.CalledProcessError as exc:
            command = exc.cmd
            executable = Path(command[0]).name if isinstance(command, (list, tuple)) and command else ""
            retry = exc.returncode == 255 and executable in ("ssh", "scp") and attempt < 3
            error = {"transport_error": str(exc), "command": command, "returncode": exc.returncode,
                     "stdout": exc.stdout, "stderr": exc.stderr, "attempt": attempt,
                     "retrying": retry, "time_unix": time.time(), "traceback": traceback.format_exc()}
            if TRANSPORT_ERROR_DIR is not None:
                TRANSPORT_ERROR_DIR.mkdir(parents=True, exist_ok=True)
                (TRANSPORT_ERROR_DIR / f"{time.time_ns()}.json").write_text(json.dumps(error, indent=2))
            print(json.dumps(error), file=sys.stderr, flush=True)
            if not retry or STOPPING.is_set():
                raise
            if STOPPING.wait(2 ** (attempt - 1)):
                raise


def _ssh(host, command):
    if host == "local":
        return run(["bash", "-c", command], capture_output=True, timeout=45).stdout
    return run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2", host, command],
               capture_output=True, timeout=45).stdout


def ssh(host, command):
    return transport(lambda: _ssh(host, command))


def pending(host, spool, task_filter=None):
    code = """import json, pathlib, time
p=pathlib.Path(SPOOL)
out=[]
for f in sorted(p.glob('*/requests/*.json')):
 response=f.parent.parent/'responses'/f.name
 error=response.with_suffix('.broker-error.json')
 try:
  request=json.loads(f.read_text()); status=json.loads((f.parent.parent/'status.json').read_text())
 except (OSError, ValueError): continue
 if status.get('status')!='waiting' or status.get('request_id')!=request.get('request_id'): continue
 if TASK_FILTER and request.get('task',{}).get('key') not in TASK_FILTER: continue
 if request.get('expires_at',float('inf')) < time.time(): continue
 if not response.exists() and not error.exists():
  out.append((request.get('expires_at',float('inf')),request.get('created_at',float('inf')),str(f)))
print(json.dumps([path for _,_,path in sorted(out)]))
""".replace("SPOOL", repr(spool)).replace("TASK_FILTER", repr(list(task_filter or [])))
    return json.loads(ssh(host, "python3 -c " + shlex.quote(code)))


def upload(host, local, destination):
    temp = destination + ".tmp-" + str(os.getpid())
    def transfer():
        if host == "local":
            Path(destination).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local, temp)
            os.replace(temp, destination)
            return
        _ssh(host, "mkdir -p " + shlex.quote(str(Path(destination).parent)))
        run(["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", str(local),
             host + ":" + shlex.quote(temp)], capture_output=True, timeout=45)
        _ssh(host, "mv " + shlex.quote(temp) + " " + shlex.quote(destination))
    # Recopy the same complete file on retry: a rename may have succeeded before
    # SSH lost its acknowledgement, leaving no temporary file to rename again.
    transport(transfer)


def success_hint(args, request):
    roots = getattr(args, "hint_runs", None)
    if not roots:
        return {"hint": None, "status": "disabled"}
    try:
        # The helper is pure read-only file validation; no simulator or model is launched.
        code = Path(__file__).with_name("astra_prompt.py").read_text()
        params = [roots, args.hint_commits, request["task"]["key"],
                  request["observation"]["current_user"], request["task"]["allowed_skills"]]
        code += "\nprint(json.dumps(select_success_hint(*" + repr(params) + ")))\n"
        return json.loads(ssh(args.host, shlex.quote(args.hint_python) + " -c " + shlex.quote(code)))
    except Exception as exc:
        return {"hint": None, "status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}


def drain_requested(previous, path):
    """Once requested, drain remains sticky even if the marker disappears."""
    return previous or bool(path and Path(path).exists())


def load_legacy_attempts(path):
    """Freeze a JSON list at broker startup; later file edits cannot switch an attempt."""
    if path is None:
        return frozenset(), None
    raw = Path(path).read_bytes()
    attempts = json.loads(raw)
    if not isinstance(attempts, list) or not all(isinstance(value, str) and value for value in attempts):
        raise ValueError("--legacy-v1-attempts must contain a JSON array of nonempty attempt ID strings")
    return frozenset(attempts), hashlib.sha256(raw).hexdigest()


def request_policy(args, request):
    policies = getattr(args, "attempt_policy_versions", {})
    if request.get("attempt_id") in policies:
        return policies[request["attempt_id"]], "frozen_attempt_policy_map"
    if request.get("attempt_id") in getattr(args, "legacy_v1_attempt_ids", ()):
        return "v1", "legacy_v1_attempt"
    return getattr(args, "prompt_policy", "v1"), "default"


def requested_effort(request):
    try:
        from .v2d_model_config import validate_identity
    except ImportError:
        from v2d_model_config import validate_identity
    return validate_identity(request.get("expected_model", "gpt-6-astra"),
                             request.get("expected_reasoning_effort", "ultra"))[1]


def budget_allows(path, ceiling, max_age):
    """Fail closed on stale, missing or exhausted authoritative quota snapshots."""
    if path is None:
        return True
    try:
        account = json.loads(Path(path).read_text())
        age = time.time() - account["checked_unix"]
        used = account["usedPercent"]
        return (account.get("source") == "mcp__codex_app__get_usage_limits"
                and account.get("ordinaryUsageAllowed") is True
                and isinstance(used, (int, float)) and not isinstance(used, bool)
                and 0 <= used < ceiling and 0 <= age <= max_age)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def validate_saved_completion(folder, request, raw, fallback_schema=None):
    """Reject stale/corrupt saved evidence without another model invocation."""
    effort = requested_effort(request)
    receipt = json.loads((folder / "invocation.json").read_text())
    response_path = folder / "response.json"
    response = json.loads(response_path.read_text())
    request_hash = hashlib.sha256(raw.encode()).hexdigest()
    if ((folder / "request.json").read_bytes() != raw.encode()
            or receipt.get("request_sha256") != request_hash
            or receipt.get("response_sha256") != hashlib.sha256(response_path.read_bytes()).hexdigest()
            or receipt.get("status") != "inference_complete"):
        raise ValueError("Saved inference request/response hash or completion status mismatch")
    for evidence in (receipt, response):
        if (evidence.get("request_id") != request["request_id"] or evidence.get("model") != request.get("expected_model", "gpt-6-astra")
                or evidence.get("reasoning_effort") != effort):
            raise ValueError("Saved inference identity/model/effort mismatch")
    validate_provider_receipt(receipt, request, raw.encode(), response_path.read_bytes())
    if receipt.get("backend") == "api":
        audit_provider_evidence(folder, receipt, request, raw.encode(), response_path.read_bytes())
    else:
        audit_codex_identity_retry(folder, receipt, request, raw.encode(), response_path.read_bytes())
    schema = request.get("response_schema", fallback_schema)
    if schema is None:
        raise ValueError("No current response schema to validate saved completion")
    validate_action_schema(response, schema)
    return receipt


def publish_completion(args, folder, response_path, identity):
    """Retries publish saved bytes only; transport errors cannot reclassify inference."""
    try:
        upload(args.host, folder / "invocation.json", str(Path(response_path).with_suffix(".receipt.json")))
        upload(args.host, folder / "response.json", response_path)
    except Exception as exc:
        error = {"request_id": identity, "stage": "completed_inference_delivery", "time_unix": time.time(),
                 "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        (folder / f"delivery-error-{time.time_ns()}.json").write_text(json.dumps(error, indent=2))
        raise  # main schedules a bounded delivery retry; never write a terminal model error.
    return {"request_id": identity, "status": "delivered", "local": str(folder)}


def codex_identity_retry(args, folder, request, schema, prompt, invocation):
    """One fresh inference, with identical input and no intermediate publication."""
    response_raw = (folder / "response.json").read_bytes()
    response = strict_json(response_raw)
    if not request_id_mismatch_only(response, request, schema):
        raise ValueError("Planner response provenance does not match the request")
    usage = codex_event_usage(folder, response_raw)
    if STOPPING.is_set() or (getattr(args, "drain_file", None) and Path(args.drain_file).exists()):
        raise RuntimeError("Identity retry suppressed while broker is stopping")
    if not budget_allows(getattr(args, "quota_account_file", None), getattr(args, "quota_ceiling", 100),
                         getattr(args, "quota_max_age", 180)):
        raise RuntimeError("Identity retry suppressed by authoritative quota")
    timeout = min(args.timeout, request["expires_at"] - time.time() - 10)
    if timeout <= 0:
        raise TimeoutError("Original request deadline prevents identity retry")
    # An exclusive directory is also a durable at-most-once retry marker.
    attempts = folder / "identity_attempts"
    attempts.mkdir()
    first, second = attempts / "0", attempts / "1"
    first.mkdir()
    invocation.update(status="failed", rejection_reason="request_id_mismatch", finished_unix=time.time(),
                      response_sha256=hashlib.sha256(response_raw).hexdigest(), usage=usage)
    (folder / "invocation.json").write_text(json.dumps(invocation, indent=2))
    for name in IDENTITY_ATTEMPT_FILES:
        shutil.copyfile(folder / name, first / name)
    second.mkdir()
    for name in ("request.json", "prompt.txt", "schema.json"):
        shutil.copyfile(folder / name, second / name)
    reserve_codex_attempt(Path(args.work), request, 1, args.max_requests, invocation["prompt_sha256"])
    current = {key: value for key, value in invocation.items() if key not in
               ("status", "rejection_reason", "finished_unix", "response_sha256", "usage")}
    current["command"] = list(invocation["command"])
    current["command"][current["command"].index("-o") + 1] = str(second / "response.json")
    current.update(started_unix=time.time(), status="started")
    (second / "invocation.json").write_text(json.dumps(current, indent=2))
    failure = None
    try:
        with (second / "events.jsonl").open("x") as stdout, (second / "stderr.log").open("x") as stderr:
            run(current["command"], input=prompt, stdout=stdout, stderr=stderr,
                timeout=min(timeout, request["expires_at"] - time.time() - 10))
        selected_raw = (second / "response.json").read_bytes()
        current["response_sha256"] = hashlib.sha256(selected_raw).hexdigest()
        selected = strict_json(selected_raw)
        codex_event_usage(second, selected_raw)
        if (selected.get("request_id") != request["request_id"] or selected.get("model") != "gpt-6-astra"
                or selected.get("reasoning_effort") != request["expected_reasoning_effort"]):
            raise ValueError("Identity retry response provenance does not match the original request")
        validate_action_schema(selected, schema)
        current["status"] = "inference_complete"
    except Exception as exc:
        failure = exc
        current.update(status="failed", failure_reason=f"{type(exc).__name__}: {exc}")
    # Usage is evidence of the model call, not of action/schema acceptance.
    # Collect it even after malformed JSON or a process failure. Absence of an
    # attested completion is unknown usage, never a zero-cost second attempt.
    try:
        current["usage"] = codex_completed_usage(second)
    except Exception as exc:
        current.update(usage=None, usage_error=f"{type(exc).__name__}: {exc}")
        if failure is None:
            failure = exc
            current.update(status="failed", failure_reason=current["usage_error"])
    current["finished_unix"] = time.time()
    (second / "invocation.json").write_text(json.dumps(current, indent=2))
    descriptors = [dict(directory=str(path.relative_to(folder)), sha256={name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                    for name in IDENTITY_ATTEMPT_FILES if (path / name).is_file()}) for path in (first, second)]
    usages = [usage, current["usage"]]
    known_usages = [value for value in usages if value is not None]
    known_total = {key: sum(value.get(key, 0) for value in known_usages) for key in set().union(*known_usages)}
    usage_complete = len(known_usages) == len(usages)
    current = {**current, "identity_retry": dict(version=1, model_calls=2, selected_attempt=1 if failure is None else None,
        attempts=descriptors, usage_by_attempt=usages, usage_complete=usage_complete,
        total_usage=known_total if usage_complete else None,
        **({"known_usage_total": known_total} if not usage_complete else {}))}
    # Canonical files are copies of the selected attempt; both originals remain
    # independently hashed under identity_attempts. Never patch a response ID.
    for name in ("response.json", "events.jsonl", "stderr.log"):
        if (second / name).is_file():
            shutil.copyfile(second / name, folder / name)
    (folder / "invocation.json").write_text(json.dumps(current, indent=2))
    if failure is not None:
        raise ValueError(f"Bounded identity retry failed: {type(failure).__name__}: {failure}") from failure
    return selected, current


def serve(args, remote_request):
    try:
        raw = ssh(args.host, "cat " + shlex.quote(remote_request))
        request = json.loads(raw)
    except Exception as exc:
        folder = Path(args.work).resolve() / "fetch-errors"
        folder.mkdir(parents=True, exist_ok=True)
        error = {"remote_request": remote_request, "error": f"{type(exc).__name__}: {exc}",
                 "traceback": traceback.format_exc(), "time_unix": time.time()}
        path = folder / (hashlib.sha256(remote_request.encode()).hexdigest()[:16] + f"-{time.time_ns()}.json")
        path.write_text(json.dumps(error, indent=2))
        return {**error, "local": str(path)}
    effort = requested_effort(request)
    model = request.get("expected_model", "gpt-6-astra")
    if effort != getattr(args, "reasoning_effort", "ultra"):
        raise ValueError("Broker effort must match the immutable simulator request")
    identity = request["request_id"]
    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
    folder = Path(args.work).resolve() / digest
    folder.mkdir(parents=True, exist_ok=True)
    response_path = str(Path(remote_request).parent.parent / "responses" / Path(remote_request).name)
    # If delivery previously failed, retry its saved terminal error without
    # invoking the model again or overwriting the original invocation evidence.
    saved_error = folder / "broker-error.json"
    if saved_error.exists():
        error = json.loads(saved_error.read_text())
        if error.get("request_id") != identity:
            raise ValueError("Saved broker error belongs to another request")
        upload(args.host, saved_error, str(Path(response_path).with_suffix(".broker-error.json")))
        return error
    if (folder / "invocation.json").exists() or (folder / "response.json").exists():
        try:
            schema_path = getattr(args, "schema", None)
            fallback_schema = json.loads(Path(schema_path).read_text()) if schema_path else None
            validate_saved_completion(folder, request, raw, fallback_schema)
        except Exception as exc:
            # Preserve every prior byte, including incomplete/invalid evidence.
            error = {"request_id": identity, "error": f"Saved inference rejected: {type(exc).__name__}: {exc}",
                     "model": model, "reasoning_effort": effort, "time_unix": time.time(),
                     "traceback": traceback.format_exc()}
            saved_error.write_text(json.dumps(error, indent=2))
            upload(args.host, saved_error, str(Path(response_path).with_suffix(".broker-error.json")))
            return error
        return publish_completion(args, folder, response_path, identity)
    if (folder / "request.json").exists() and (folder / "request.json").read_bytes() != raw.encode():
        raise ValueError("Retained request bytes changed for the same request identity")
    (folder / "request.json").write_text(raw)
    try:
        schema = request.get("response_schema")
        if schema is None:
            schema = json.loads(Path(args.schema).read_text())
        schema = copy.deepcopy(schema)
        for name, exact in (("request_id", identity), ("model", model), ("reasoning_effort", effort)):
            schema["properties"][name]["enum"] = [exact]
        (folder / "schema.json").write_text(json.dumps(schema))
        planner_request = {key: value for key, value in request.items() if key != "response_schema"}
        instructions = (
            "You are the online privileged robot planner for a recorded Isaac Sim benchmark episode. "
            "Choose physically executable skill actions from the provided interface using the measured "
            "observation, current persona, geometry and previous failures. The user's aim is a real "
            "physical success for this persona, not merely a final pose that ignores their process. "
            "Plan all required objects/fixtures, use the correct hands, approach and action order; "
            "leave adequate settling time. Use broad valid orientations when unconstrained. A failed "
            "skill must be reconsidered using the updated measured state, not repeated blindly. "
            "A user's preferred hand does not require the robot to grasp with that same hand. "
            "Unless the process specifies a robot hand, side=null lets the skill search for a reachable "
            "grasp. Reference placement coordinates are examples: other positions inside the actual "
            "valid target region may be easier to reach. yaw_options_deg contains angular offsets "
            "relative to orientation_wxyz, not absolute world headings. A place stance search failure "
            "can be reconsidered with a different valid target, explicit collision-free base stance "
            "and place_fixed_base, or a different grasp. Never relax a task or collision requirement. "
            "Do not invent contacts, edit the world, change the evaluator, fabricate observations, or "
            "set object poses. Only the actions explicitly allowed by the request can be returned. "
            "You have no tools in this inference call: do not call any tools or inspect files. "
            "Return only JSON satisfying the attached schema, using exactly this request_id, "
            f"model {model} and reasoning_effort {effort}. Include concise decision rationale. "
            "The action JSON must actually execute the manipulation described in your rationale. "
            "Nullable optional fields in each action must be present as null when using defaults. "
            "For example, pressing a speaker means action.skill='press_button' plus button='volume_down' "
            "or 'volume_up' according to the measured volume and persona; merely returning done performs no press. "
            "Moving an object requires a pick step naming the object and a place step with its intended "
            "position and orientation; done alone performs no manipulation. These examples describe "
            "semantics only: choose actions from this task's allowed_skills and current state. "
            "Append finish_if_success after the intended complete sequence when that action is offered. "
            "It settles the scene and verifies measured goal and physics checks; failure requests "
            "a fresh decision, while success ends without another inference just to confirm completion. "
            "Otherwise request new observation when necessary; use done only when "
            "the desired physical state/process is achieved or no feasible action remains within "
            "the simulation time budget."
        )
        policy, policy_selection = request_policy(args, request)
        hint_info, aliases = {"hint": None, "status": "disabled"}, {}
        if policy in ("v2", "v3", "v4"):
            hint_info = success_hint(args, request)
            prompt_builder = v4_prompt if policy == "v4" else v3_prompt if policy == "v3" else v2_prompt
            prompt, aliases = prompt_builder(request, schema, instructions, hint_info["hint"])
        else:
            prompt = (instructions + "\n\nFULL RESPONSE SCHEMA (action fields are part of the interface):\n"
                      + json.dumps(schema) + "\n\nSIMULATOR REQUEST:\n" + json.dumps(planner_request))
        (folder / "prompt.txt").write_text(prompt)
        (folder / "hint.json").write_text(json.dumps(hint_info, indent=2))
        backend = getattr(args, "backend", os.environ.get("PRB_ASTRA_BACKEND", "codex"))
        if backend not in ("api", "codex"):
            raise ValueError("Unsupported Astra backend")
        if backend == "codex" and model != "gpt-6-astra":
            raise ValueError("DeepSeek requires API transport")
        if backend == "codex" and getattr(args, "identity_retries", 0):
            require_identity_retry_task(request)
        cmd = [args.codex, "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
               "-C", str(Path(args.work).resolve()), "-m", model, "-c", f'model_reasoning_effort="{effort}"',
               "-s", "read-only", "--json", "-o", str(folder / "response.json"), "-"]
        # A replay probe showed the constrained decoder replacing pick/place with
        # done despite manipulation rationale. Supply the full schema in context,
        # then let the simulator's strict validator reject malformed model output.
        invocation = {"request_id": identity, "model": model, "reasoning_effort": effort,
                      "backend": backend, "started_unix": time.time(), "remote_request": remote_request,
                      "output_mode": "plain_json_strict_simulator_validation",
                      "broker_policy_version": policy,
                      "broker_default_policy_version": getattr(args, "prompt_policy", "v1"),
                      "broker_policy_selection": policy_selection,
                      "legacy_v1_attempts_file": getattr(args, "legacy_v1_attempts", None),
                      "legacy_v1_attempts_sha256": getattr(args, "legacy_v1_attempts_sha256", None),
                      "attempt_policy_map_file": getattr(args, "attempt_policy_map", None),
                      "attempt_policy_map_sha256": getattr(args, "attempt_policy_map_sha256", None),
                      "control_capabilities_version": CONTROL_CAPABILITIES_VERSION if policy in ("v3", "v4") else None,
                      "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                      "request_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                      "prompt_file": str(folder / "prompt.txt"), "exact_duplicate_aliases": aliases,
                      "hint_provenance": (hint_info["hint"] or {}).get("provenance"),
                      "hint_status": {k: v for k, v in hint_info.items() if k != "hint"}}
        if backend == "codex":
            invocation["command"] = cmd
            if getattr(args, "identity_retries", 0):
                invocation["codex_inference_attempted"] = False
                invocation["identity_retry_policy"] = dict(version=1, max_retries=1, task_key=request["task"]["key"])
        else:
            invocation["provider"] = PROVIDERS[api_protocol()]
        if policy == "v4":
            invocation["diagnosis_guidance"] = diagnosis_provenance(request.get("task", {}).get("key"))
        (folder / "invocation.json").write_text(json.dumps(invocation, indent=2))
        timeout = min(args.timeout, request.get("expires_at", time.time() + args.timeout + 10) - time.time() - 10)
        if timeout <= 0:
            raise TimeoutError("simulator request expired before inference")
        if backend == "api":
            output, evidence = run_api(args, folder, prompt, request, raw.encode(), timeout)
            invocation.update(evidence)
            (folder / "response.json").write_bytes(output)
        else:
            if getattr(args, "identity_retries", 0):
                reserve_codex_attempt(Path(args.work), request, 0, args.max_requests, invocation["prompt_sha256"])
                invocation["codex_inference_attempted"] = True
                (folder / "invocation.json").write_text(json.dumps(invocation, indent=2))
            with (folder / "events.jsonl").open("w") as out, (folder / "stderr.log").open("w") as err:
                run(cmd, input=prompt, stdout=out, stderr=err, timeout=timeout)
        response = strict_json((folder / "response.json").read_bytes())
        if response.get("request_id") != identity or response.get("model") != model or response.get("reasoning_effort") != effort:
            if backend == "codex" and getattr(args, "identity_retries", 0) == 1:
                response, invocation = codex_identity_retry(args, folder, request, schema, prompt, invocation)
            else:
                raise ValueError("Planner response provenance does not match the request")
        if "identity_retry" not in invocation:
            invocation["finished_unix"] = time.time()
            invocation["status"] = "inference_complete"
            for line in (folder / "events.jsonl").read_text().splitlines() if backend == "codex" else []:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("type") == "turn.completed":
                    invocation["usage"] = event.get("usage", {})
            invocation["response_sha256"] = hashlib.sha256((folder / "response.json").read_bytes()).hexdigest()
            (folder / "invocation.json").write_text(json.dumps(invocation, indent=2))
        # Validate the complete action schema before publishing any provider's
        # output, including first delivery (saved deliveries already did this).
        validate_saved_completion(folder, request, raw, schema)
    except Exception as exc:
        error = {"request_id": identity, "error": type(exc).__name__ + ": " + str(exc),
                 "model": model, "reasoning_effort": effort, "time_unix": time.time(),
                 "traceback": traceback.format_exc()}
        error_file = folder / "broker-error.json"
        error_file.write_text(json.dumps(error, indent=2))
        invocation_file = folder / "invocation.json"
        if invocation_file.exists():
            invocation = json.loads(invocation_file.read_text())
            invocation.update(status="failed", finished_unix=time.time(), failure=error)
            invocation_file.write_text(json.dumps(invocation, indent=2))
        upload(args.host, error_file, str(Path(response_path).with_suffix(".broker-error.json")))
        return error
    return publish_completion(args, folder, response_path, identity)


def main():
    global TRANSPORT_ERROR_DIR
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="dual-5080", help="SSH host, or local for a same-machine spool")
    p.add_argument("--remote-spool", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--schema", help="Fallback JSON response schema if not in request")
    p.add_argument("--codex", default="codex")
    p.add_argument("--identity-retries", type=int, choices=(0, 1), default=None,
                   help="Codex clip17/49–98/338 only: at most one identity-only retry with the same input; consumes the existing model-call cap")
    p.add_argument("--backend", choices=("codex", "api"), default=os.environ.get("PRB_ASTRA_BACKEND", "codex"))
    p.add_argument("--api-base-url-env", default=os.environ.get("PRB_ASTRA_API_BASE_URL_ENV", "OPENAI_BASE_URL"),
                   help="name of environment variable holding the HTTPS API base URL")
    p.add_argument("--api-key-env", default=os.environ.get("PRB_ASTRA_API_KEY_ENV", "OPENAI_API_KEY"),
                   help="name of environment variable holding the API key; never pass a key value")
    p.add_argument("--reasoning-effort", choices=("ultra", "medium", "low", "high", "max"), default="ultra")
    p.add_argument("--quota-account-file", help="authoritative local quota snapshot; stale/missing data stops new claims")
    p.add_argument("--quota-ceiling", type=float, default=100)
    p.add_argument("--quota-max-age", type=float, default=180)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--poll", type=float, default=2)
    p.add_argument("--max-requests", type=int, default=2000)
    p.add_argument("--idle-exit", type=int, default=3600)
    p.add_argument("--prompt-policy", choices=("v1", "v2", "v3", "v4"), default="v1",
                   help="default prompt policy; use --legacy-v1-attempts to preserve already-started v1 episodes")
    p.add_argument("--legacy-v1-attempts", help="local JSON array of existing attempt IDs to keep on v1; frozen at broker startup")
    p.add_argument("--attempt-policy-map", help="frozen JSON object {attempt_id: v1|v2|v3|v4}; required for v3/v4; snapshot all started attempts after draining")
    p.add_argument("--task-filter", nargs="+", help="serve only these exact task keys")
    p.add_argument("--drain-file", help="when this local file exists, finish active calls then exit without claiming more")
    p.add_argument("--hint-runs", nargs="+", help="explicit trusted remote result roots; v2/v3/v4 only")
    p.add_argument("--hint-commits", nargs="+", help="allowed clean source commits for hints; required with --hint-runs")
    p.add_argument("--hint-python", default="python3", help="remote Python with NumPy for verifying raw hint recordings")
    args = p.parse_args()
    try:
        if args.backend not in ("codex", "api"):
            raise ValueError("Unsupported Astra backend")
        if args.identity_retries is None:
            args.identity_retries = int(os.environ.get("PRB_CODEX_IDENTITY_RETRIES", "0")) if args.backend == "codex" else 0
        if args.backend == "codex" and args.identity_retries not in (0, 1):
            raise ValueError("Codex identity retries must be 0 or 1")
        if args.backend == "api":
            allowed = ("low", "high", "max") if api_protocol() == "deepseek_chat_completions" else ("medium",)
            if args.reasoning_effort not in allowed:
                raise ValueError("API effort does not match the selected provider protocol")
            api_configuration(*environment_names(args))
        elif args.reasoning_effort not in ("medium", "ultra"):
            raise ValueError("Codex backend supports Astra medium or ultra only")
        args.legacy_v1_attempt_ids, args.legacy_v1_attempts_sha256 = load_legacy_attempts(args.legacy_v1_attempts)
        args.attempt_policy_versions, args.attempt_policy_map_sha256 = load_attempt_policies(args.attempt_policy_map)
        if args.prompt_policy in ("v3", "v4") and args.attempt_policy_map is None:
            raise ValueError(f"--prompt-policy {args.prompt_policy} requires --attempt-policy-map preserving all previously started attempts")
        if args.attempt_policy_map is not None:
            validate_attempt_policies(args.work, args.attempt_policy_versions, args.legacy_v1_attempt_ids, args.prompt_policy)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if args.hint_runs and (args.prompt_policy not in ("v2", "v3", "v4") or not args.hint_commits):
        p.error("--hint-runs requires --prompt-policy v2/v3/v4 and explicit --hint-commits")
    install_shutdown_handlers()
    Path(args.work).mkdir(parents=True, exist_ok=True)
    TRANSPORT_ERROR_DIR = Path(args.work).resolve() / "transport-errors"
    last_work, count, completed, draining = time.monotonic(), 0, set(), False
    submitted, retry_after, failures = set(), {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {}
        while not STOPPING.is_set() and (count < args.max_requests or active or retry_after):
            draining = drain_requested(draining, args.drain_file)
            for future, path in list(active.items()):
                if future.done():
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = {"request": path, "broker_error": str(exc)}
                    print(json.dumps(result), flush=True)
                    if result.get("request_id"):
                        # serve returns an identity only after delivering a response
                        # or terminal error. Fetch failures have no acknowledgement.
                        completed.add(path)
                        retry_after.pop(path, None)
                    else:
                        failures[path] = failures.get(path, 0) + 1
                        retry_after[path] = time.monotonic() + min(30., 2 ** min(failures[path] - 1, 5))
                    del active[future]
                    last_work = time.monotonic()
            quota_ok = budget_allows(args.quota_account_file, args.quota_ceiling, args.quota_max_age)
            if not draining and quota_ok and len(active) < args.workers and (count < args.max_requests or retry_after):
                try:
                    paths = pending(args.host, args.remote_spool, args.task_filter)
                except Exception as exc:
                    print(json.dumps({"poll_error": str(exc)}), flush=True)
                    paths = None
                if paths is not None:
                    # pending enforces the original deadline/status. Retire retries
                    # only after a successful poll confirms they are no longer live.
                    for path in list(retry_after):
                        if path not in paths and path not in active.values():
                            del retry_after[path]
                for path in paths or []:
                    draining = drain_requested(draining, args.drain_file)
                    if draining or not budget_allows(args.quota_account_file, args.quota_ceiling, args.quota_max_age):
                        break
                    if (path not in completed and path not in active.values() and len(active) < args.workers
                            and time.monotonic() >= retry_after.get(path, 0.)
                            and (path in submitted or count < args.max_requests)):
                        active[pool.submit(serve, args, path)] = path
                        if path not in submitted:
                            submitted.add(path)
                            count += 1
                        last_work = time.monotonic()
            if not active and (draining or time.monotonic() - last_work > args.idle_exit):
                break
            time.sleep(args.poll)


if __name__ == "__main__":
    main()

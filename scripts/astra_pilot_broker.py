#!/usr/bin/env python3
"""FileSkillController broker for a bounded local Codex CLI pilot.

This is CLI evidence, not an official HTTPS/API receipt. A durable reservation
counts each attempted CLI invocation before launch; an interrupted invocation is
never silently repeated. Only the runner may decide how to recover an episode.

The short model_instructions_file and project_doc_max_bytes settings are documented
at https://learn.chatgpt.com/docs/config-file/config-reference . JSONL events and
--output-schema are documented at https://learn.chatgpt.com/docs/non-interactive-mode .
No hard output-token cap is claimed: the CLI does not expose one.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_robot_bench.external_controller import ControllerError, _validate, atomic_json
from persona_robot_bench.model_providers import ENVELOPE_SCHEMA

MODEL = "gpt-6-astra"
EFFORT = "low"
EFFORTS = ("low", "medium")
LEGACY_RECEIPT_SCHEMA = "persona_robot_bench.codex_cli_inference/1"
PREVIOUS_RECEIPT_SCHEMA = "persona_robot_bench.codex_cli_inference/2"
PREVIOUS_STRICT_RECEIPT_SCHEMA = "persona_robot_bench.codex_cli_inference/3"
RECEIPT_SCHEMA = "persona_robot_bench.codex_cli_inference/4"
STRICT_RECEIPT_SCHEMAS = (PREVIOUS_STRICT_RECEIPT_SCHEMA, RECEIPT_SCHEMA)
INPUT_PREFLIGHT_SCHEMA = "persona_robot_bench.codex_cli_input_preflight/1"
# The local CLI has rejected longer user messages before contacting the model.
# Check the exact existing prompt; never truncate a benchmark observation.
MAX_CLI_PROMPT_CHARACTERS = 1_048_576
STARTUP_WARNINGS = frozenset((
    "Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; enable `features.code_mode_host` and install `codex-code-mode-host`.",
    "Code Mode is unavailable because code-mode host is disabled. Falling back to direct tools; enable `features.code_mode_host` and install `codex-code-mode-host`.",
))
TRANSPORT_FALLBACK = "Falling back from WebSockets to HTTPS transport. workspace routing discovery failed"
DNS_TIMEOUT_RECONNECT = re.compile(
    r"Reconnecting\.\.\. [1-5]/5 \((?:request timed out|"
    r"stream disconnected before completion: failed to lookup address information: Try again)\)")
EVENT_TYPES = frozenset(("thread.started", "turn.started", "turn.completed", "turn.failed",
                         "item.started", "item.updated", "item.completed", "error"))
INSTRUCTIONS = """You select robot skills from the complete supplied FileSkillController request.
This is privileged assisted skill planning, not end-to-end motor control.
Use measured observations and the execution contract. Never fabricate state,
execute code, use tools, edit scenes, or change evaluators. Preserve process
preferences. Return only the requested JSON envelope: plan_json is a JSON-encoded
controller response matching response_schema. Copy request_id, expected_model
(as model), and expected_reasoning_effort (as reasoning_effort). Choose a concise
batch and finish_if_success when appropriate. Keep rationale under 20 words.
"""
DISABLED_FEATURES = (
    "shell_tool", "apps", "plugins", "hooks", "multi_agent", "browser_use",
    "computer_use", "code_mode_host", "image_generation", "skill_search",
    "view_image", "sleep_tool", "remote_plugin", "unbounded_connection_retries",
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


class BrokerError(RuntimeError):
    def __init__(self, kind, message, *, policy=False, details=None):
        super().__init__(message)
        self.kind, self.policy = kind, policy
        self.details = details or {}


def build_prompt(request):
    """Serialize the complete request exactly as the established CLI protocol."""
    stable_keys = ("protocol_version", "response_schema", "task", "execution_contract", "planner_override")
    ordered = {key: request[key] for key in stable_keys if key in request}
    ordered.update((key, value) for key, value in request.items() if key not in ordered)
    return "Select the next robot skill batch for this complete request:\n" + json.dumps(
        ordered, separators=(",", ":"), allow_nan=False)


def input_preflight(prompt):
    """Read-only local size proof; ASCII JSON keeps character/byte counts exact."""
    raw = prompt.encode()
    return {"schema": INPUT_PREFLIGHT_SCHEMA, "prompt_format": "complete_request_json/1",
            "limit_characters": MAX_CLI_PROMPT_CHARACTERS, "prompt_characters": len(prompt),
            "prompt_utf8_bytes": len(raw), "prompt_sha256": digest(raw),
            "passed": len(prompt) <= MAX_CLI_PROMPT_CHARACTERS,
            "request_truncated": False, "request_fields_dropped": False}


def verify_input_preflight(receipt, request, prompt):
    expected_prompt = build_prompt(request)
    expected = input_preflight(expected_prompt)
    metadata = {"prompt_bytes": expected["prompt_utf8_bytes"],
                "prompt_characters": expected["prompt_characters"],
                "prompt_sha256": expected["prompt_sha256"], "prompt_preserves_all_request_fields": True}
    actual = {key: receipt.get(key) for key in metadata}
    if (prompt != expected_prompt or json_bytes(receipt.get("input_preflight")) != json_bytes(expected)
            or json_bytes(actual) != json_bytes(metadata)):
        raise ValueError("CLI input preflight differs from the complete retained request")
    return expected


def build_command(call_dir, *, codex="codex", effort=EFFORT):
    """Use explicit isolation, declared effort and disabled tools; never re-invoke."""
    if effort not in EFFORTS:
        raise ValueError("Pilot effort must be low or medium")
    call_dir = Path(call_dir).resolve()
    command = [codex, "exec", "--model", MODEL, "--ignore-user-config", "--ephemeral",
               "--sandbox", "read-only", "--skip-git-repo-check",
               "--json", "--color", "never", "--output-schema", str(call_dir / "schema.json"),
               "--output-last-message", str(call_dir / "output.json"),
               "--cd", str(call_dir / "workdir")]
    configs = [
        'model_reasoning_effort=' + json.dumps(effort), 'web_search="disabled"',
        'model_instructions_file=' + json.dumps(str(call_dir / "instructions.txt")),
        "project_doc_max_bytes=0",
    ]
    for config in configs:
        command.extend(["--config", config])
    for feature in DISABLED_FEATURES:
        command.extend(["--disable", feature])
    return [*command, "-"]


def run_cli(command, prompt, call_dir, timeout):
    """Monitor one CLI turn and kill its process group on tools or extra turns."""
    def terminate(process):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=2)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    with (call_dir / "prompt.txt").open("rb") as stdin, (call_dir / "events.jsonl").open("wb") as stdout, (call_dir / "stderr.log").open("wb") as stderr:
        process = subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE,
                                   stderr=stderr, cwd=call_dir / "workdir", start_new_session=True)
        deadline, pending = time.monotonic() + timeout, b""
        counts = {"thread.started": 0, "turn.started": 0, "turn.completed": 0, "turn.failed": 0}
        def inspect(line):
            try:
                event = json.loads(line)
            except ValueError as exc:
                raise BrokerError("provider_protocol", "CLI emitted invalid JSONL") from exc
            if not isinstance(event, dict):
                raise BrokerError("provider_protocol", "CLI event must be an object")
            kind = event.get("type")
            if not isinstance(kind, str) or kind not in EVENT_TYPES:
                raise BrokerError("provider_protocol", "Unknown CLI event type; terminated immediately")
            if kind in counts:
                counts[kind] += 1
                if counts[kind] > 1:
                    raise BrokerError("unsafe_cli_workflow", "CLI attempted multiple threads or turns")
            if counts["turn.completed"] + counts["turn.failed"] > 1:
                raise BrokerError("unsafe_cli_workflow", "CLI emitted multiple terminal turns")
            item = event.get("item")
            if kind.startswith("item.") and not isinstance(item, dict):
                raise BrokerError("provider_protocol", "CLI item event lacks its item")
            if item is not None and (not isinstance(item, dict) or item.get("type") not in ("reasoning", "agent_message", "error")):
                raise BrokerError("unsafe_cli_workflow", "CLI emitted a tool or unsupported item; terminated immediately")
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, timeout)
                    for key, _ in selector.select(min(.2, remaining)):
                        chunk = os.read(key.fileobj.fileno(), 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        stdout.write(chunk)
                        stdout.flush()
                        pending += chunk
                        while b"\n" in pending:
                            line, pending = pending.split(b"\n", 1)
                            if line.strip():
                                inspect(line)
                        if len(pending) > 4_000_000:
                            raise BrokerError("provider_protocol", "CLI event exceeds 4 MB")
                if pending.strip():
                    inspect(pending)
            process.wait(timeout=max(.001, deadline - time.monotonic()))
        except (BrokerError, subprocess.TimeoutExpired, KeyboardInterrupt):
            terminate(process)
            raise
        finally:
            if process.poll() is None:
                terminate(process)
            process.stdout.close()
        return process.returncode


def _events(call_dir):
    try:
        return [json.loads(line) for line in (call_dir / "events.jsonl").read_text().splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        raise BrokerError("provider_protocol", "Invalid or missing CLI JSONL events") from exc


def _decode_output(call_dir, request, returncode, *, allow_transport_recovery):
    events = _events(call_dir)
    if any(not isinstance(event, dict) for event in events):
        raise BrokerError("provider_protocol", "CLI events must be JSON objects")
    recovered_diagnostics = []
    if allow_transport_recovery and returncode == 0 and not any(e.get("type") == "turn.failed" for e in events):
        filtered = []
        for event in events:
            item = event.get("item", {})
            if not isinstance(item, dict):
                raise BrokerError("provider_protocol", "CLI event item must be an object")
            message = event.get("message", "") if event.get("type") == "error" else item.get("message", "")
            known_reconnect = (event.get("type") == "error" and isinstance(message, str)
                               and re.fullmatch(r"Reconnecting\.\.\. [1-5]/5 \(workspace routing discovery failed\)", message))
            known_fallback = (item.get("type") == "error" and message ==
                              "Falling back from WebSockets to HTTPS transport. workspace routing discovery failed")
            if known_reconnect or known_fallback:
                recovered_diagnostics.append(event)
            else:
                filtered.append(event)
        if recovered_diagnostics:
            final_messages = [e for e in events if e.get("type") == "item.completed"
                              and e.get("item", {}).get("type") == "agent_message"]
            if len(final_messages) != 1:
                raise BrokerError("provider_protocol", "Recovered transport requires exactly one final agent message")
            events = filtered
    diagnostic_items = [event["item"] for event in events
                        if isinstance(event.get("item"), dict) and event["item"].get("type") == "error"]
    # The CLI emits this startup diagnostic even with code_mode disabled. It
    # records a fail-closed tool capability, not a tool invocation or model failure.
    def known_startup_warning(item):
        message = item.get("message", "")
        return (isinstance(message, str)
                and "Code Mode is unavailable because code-mode host is disabled" in message
                and "Code mode will fail closed" in message)
    failures = [event for event in events if event.get("type") in ("error", "turn.failed")]
    failures.extend(item for item in diagnostic_items if not known_startup_warning(item))
    if returncode or failures:
        diagnostics = json.dumps(failures).lower()
        diagnostics += (call_dir / "stderr.log").read_text(errors="replace").lower()
        quota = ("usage limit", "usage_limit", "rate limit", "rate_limit", "too many requests",
                 "429", "quota", "insufficient credits", "billing")
        auth = ("401", "403", "unauthorized", "authentication", "not logged", "login required", "invalid api key")
        kind = "quota" if any(word in diagnostics for word in quota) else "auth" if any(word in diagnostics for word in auth) else "provider_error"
        raise BrokerError(kind, f"CLI failed ({kind}); inspect retained events and stderr")
    completed = [event for event in events if event.get("type") == "turn.completed"]
    if (len(completed) != 1 or sum(e.get("type") == "thread.started" for e in events) != 1
            or sum(e.get("type") == "turn.started" for e in events) != 1):
        raise BrokerError("provider_protocol", "Expected exactly one CLI thread and completed turn")
    for event in events:
        item = event.get("item")
        if item is not None and (not isinstance(item, dict) or item.get("type") not in ("reasoning", "agent_message", "error")):
            raise BrokerError("tool_use", "CLI emitted a tool or unsupported item", policy=True)
    try:
        raw = (call_dir / "output.json").read_bytes()
        if len(raw) > 2_000_000:
            raise ValueError("Output exceeds controller limit")
        envelope = json.loads(raw)
        _validate(envelope, ENVELOPE_SCHEMA)
        response = json.loads(envelope["plan_json"])
        _validate(response, request["response_schema"])
        messages = [e["item"].get("text") for e in events
                    if e.get("type") == "item.completed" and e.get("item", {}).get("type") == "agent_message"]
        if not messages or not isinstance(messages[-1], str) or messages[-1].strip() != raw.decode().strip():
            raise ValueError("Output file does not match the final emitted agent message")
    except (OSError, ValueError, ControllerError) as exc:
        raise BrokerError("malformed_output", "Model output is not a valid controller response", policy=True) from exc
    for response_key, request_key in (("request_id", "request_id"), ("model", "expected_model"),
                                      ("reasoning_effort", "expected_reasoning_effort")):
        if response.get(response_key) != request.get(request_key):
            raise BrokerError("binding_mismatch", f"Model output {response_key} does not match request", policy=True)
    details = {"usage": completed[0].get("usage"),
               "thread_id": next((e.get("thread_id") for e in events if e.get("type") == "thread.started"), None),
               "cli_diagnostic_items": diagnostic_items, "completed_turns": 1}
    if recovered_diagnostics:
        details["transport_recovery"] = {
            "schema": "persona_robot_bench.codex_cli_transport_recovery/1",
            "raw_events_sha256": digest((Path(call_dir) / "events.jsonl").read_bytes()),
            "ignored_recoverable_diagnostics": recovered_diagnostics,
            "scope": "Known routing reconnect/WebSocket fallback diagnostics preceding a valid single completed turn; raw stream unchanged"}
    return response, details


def _provider_failure(call_dir, events, returncode):
    """Classify actual failure before applying successful-turn preconditions."""
    messages = []
    for event in events:
        if event.get("type") == "error" and isinstance(event.get("message"), str):
            messages.append(event["message"])
        item = event.get("item") or {}
        if item.get("type") == "error" and isinstance(item.get("message"), str):
            messages.append(item["message"])
        failure = event.get("error")
        if event.get("type") == "turn.failed" and isinstance(failure, dict) and isinstance(failure.get("message"), str):
            messages.append(failure["message"])
    diagnostics = "\n".join(messages).lower()
    stderr = Path(call_dir) / "stderr.log"
    if stderr.exists():
        diagnostics += "\n" + stderr.read_text(errors="replace").lower()
    quota = ("usage limit", "usage_limit", "rate limit", "rate_limit", "too many requests",
             "quota", "insufficient credits", "billing")
    auth = ("unauthorized", "authentication failed", "authentication error", "authentication required",
            "not logged", "login required", "invalid api key")
    http_codes = set(re.findall(
        r"\b(?:http(?:/\d(?:\.\d)?)?(?:\s+(?:error|status))?|status(?:\s+code)?|response(?:\s+status)?)"
        r"\s*[:=]?\s*(401|403|429)\b", diagnostics))
    failures = [e for e in events if e.get("type") == "turn.failed"]
    failure = failures[0].get("error") if failures else None
    message = failure.get("message", "") if isinstance(failure, dict) else ""
    if "429" in http_codes or any(word in diagnostics for word in quota):
        kind = "quota"
    elif http_codes & {"401", "403"} or any(word in diagnostics for word in auth):
        kind = "auth"
    elif message in ("workspace routing discovery failed", "workspace routing discovery timed out"):
        kind = "provider_transport"
    else:
        kind = "provider_error"
    detail = {"terminal_event": "turn.failed" if failures else "process_exit",
              "returncode": returncode, "raw_events_sha256": digest((Path(call_dir) / "events.jsonl").read_bytes())}
    # Preserve the observed routing cause, without copying arbitrary stderr or
    # provider messages (which may contain account information) into summaries.
    if kind == "provider_transport":
        detail["message"] = message
    raise BrokerError(kind, f"CLI failed ({kind}); inspect retained events and stderr",
                      details={"provider_failure": detail})


def _decode_current(call_dir, request, returncode, *, allow_dns_recovery):
    """Validate strict events, with DNS/timeout recovery enabled only for /4.

    The official exec JSONL contract distinguishes turn.failed from completed
    turns: https://learn.chatgpt.com/docs/non-interactive-mode . Known startup
    warnings do not grant permission for any actual tool item.
    """
    call_dir = Path(call_dir)
    events = _events(call_dir)
    if any(not isinstance(e, dict) or not isinstance(e.get("type"), str)
           or e["type"] not in EVENT_TYPES for e in events):
        raise BrokerError("provider_protocol", "Unknown or malformed CLI event")
    indices = {kind: [i for i, e in enumerate(events) if e.get("type") == kind]
               for kind in ("thread.started", "turn.started", "turn.completed", "turn.failed")}
    if any(len(values) > 1 for values in indices.values()) or len(indices["turn.completed"] + indices["turn.failed"]) > 1:
        raise BrokerError("unsafe_cli_workflow", "Expected only one CLI thread and turn")
    for event in events:
        item = event.get("item")
        if event["type"].startswith("item.") and not isinstance(item, dict):
            raise BrokerError("provider_protocol", "CLI item event lacks its item")
        if item is not None and (not isinstance(item, dict) or item.get("type") not in ("reasoning", "agent_message", "error")):
            raise BrokerError("tool_use", "CLI emitted a tool or unsupported item", policy=True)
    warnings = [(i, e["item"]) for i, e in enumerate(events)
                if e["type"] == "item.completed" and e["item"].get("type") == "error"
                and isinstance(e["item"].get("message"), str)
                and e["item"]["message"] in STARTUP_WARNINGS]
    if len(warnings) > 1:
        raise BrokerError("provider_protocol", "Repeated CLI startup diagnostic")
    if warnings and (len(indices["thread.started"]) != 1
                     or warnings[0][0] <= indices["thread.started"][0]
                     or indices["turn.started"] and warnings[0][0] >= indices["turn.started"][0]):
        raise BrokerError("provider_protocol", "CLI startup diagnostic is outside startup")
    # Provider rejection may occur before a thread starts. It is still a spent,
    # failed invocation, never a successful policy or a reason to retry.
    if returncode or indices["turn.failed"]:
        _provider_failure(call_dir, events, returncode)
    terminal = indices["turn.completed"] + indices["turn.failed"]
    if terminal and (len(indices["thread.started"]) != 1 or len(indices["turn.started"]) != 1
                     or not indices["thread.started"][0] < indices["turn.started"][0] < terminal[0]):
        raise BrokerError("provider_protocol", "CLI terminal event has no single ordered turn")
    recovered = []
    dns_recovered_indices = []
    unknown = []
    for i, event in enumerate(events):
        item = event.get("item") or {}
        if item.get("type") in ("reasoning", "agent_message"):
            if (not indices["turn.started"] or i <= indices["turn.started"][0]
                    or terminal and i >= terminal[0]):
                raise BrokerError("provider_protocol", "CLI message is outside its sole turn")
        if event["type"] == "error" and re.fullmatch(
                r"Reconnecting\.\.\. [1-5]/5 \(workspace routing discovery (?:failed|timed out)\)",
                str(event.get("message", ""))):
            recovered.append(event)
        elif item.get("type") == "error" and item.get("message") == TRANSPORT_FALLBACK and event["type"] == "item.completed":
            recovered.append(event)
        elif (allow_dns_recovery and event["type"] == "error"
              and isinstance(event.get("message"), str)
              and DNS_TIMEOUT_RECONNECT.fullmatch(event["message"])):
            recovered.append(event)
            dns_recovered_indices.append(i)
        elif event["type"] == "error" or item.get("type") == "error" and (i, item) not in warnings:
            unknown.append(event)
        if recovered and recovered[-1] is event and (not terminal or not indices["thread.started"]
                or not indices["thread.started"][0] < i < terminal[0]):
            raise BrokerError("provider_protocol", "Recovered transport diagnostic is outside its sole turn stream")
    # A known startup warning must not mask the final transport/auth/quota cause.
    if unknown:
        _provider_failure(call_dir, events, returncode)
    if not all(len(indices[k]) == 1 for k in ("thread.started", "turn.started", "turn.completed")):
        raise BrokerError("provider_protocol", "Expected exactly one CLI thread and completed turn")
    thread_id = events[indices["thread.started"][0]].get("thread_id")
    usage = events[indices["turn.completed"][0]].get("usage")
    if (not isinstance(thread_id, str) or not thread_id or not isinstance(usage, dict)
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in usage.values())):
        raise BrokerError("provider_protocol", "Completed CLI turn lacks thread identity or valid numeric usage")
    messages = [e["item"].get("text") for e in events
                if e["type"] == "item.completed" and e["item"].get("type") == "agent_message"]
    if len(messages) != 1:
        raise BrokerError("provider_protocol", "Expected exactly one final agent message")
    if dns_recovered_indices:
        final_index = next(i for i, event in enumerate(events)
                           if event["type"] == "item.completed"
                           and event["item"].get("type") == "agent_message")
        if any(not indices["turn.started"][0] < index < final_index
               for index in dns_recovered_indices):
            raise BrokerError("provider_protocol", "Recovered DNS/timeout diagnostic is outside its sole turn before the final message")
    try:
        raw = (call_dir / "output.json").read_bytes()
        if len(raw) > 2_000_000:
            raise ValueError("Output exceeds controller limit")
        envelope = json.loads(raw)
        _validate(envelope, ENVELOPE_SCHEMA)
        response = json.loads(envelope["plan_json"])
        _validate(response, request["response_schema"])
        if not isinstance(messages[0], str) or messages[0].strip() != raw.decode().strip():
            raise ValueError("Output file does not match the final emitted agent message")
    except (OSError, ValueError, ControllerError) as exc:
        raise BrokerError("malformed_output", "Model output is not a valid controller response", policy=True) from exc
    for response_key, request_key in (("request_id", "request_id"), ("model", "expected_model"),
                                      ("reasoning_effort", "expected_reasoning_effort")):
        if response.get(response_key) != request.get(request_key):
            raise BrokerError("binding_mismatch", f"Model output {response_key} does not match request", policy=True)
    details = {"usage": usage, "thread_id": thread_id,
               "cli_diagnostic_items": [e["item"] for e in events if (e.get("item") or {}).get("type") == "error"],
               "completed_turns": 1,
               "event_validation": {"schema": "persona_robot_bench.codex_cli_events/1",
                                    "raw_events_sha256": digest((call_dir / "events.jsonl").read_bytes()),
                                    "startup_warnings": len(warnings), "actual_tool_items": 0}}
    if recovered:
        details["transport_recovery"] = {"schema": "persona_robot_bench.codex_cli_transport_recovery/2" if allow_dns_recovery else "persona_robot_bench.codex_cli_transport_recovery/1",
            "raw_events_sha256": digest((call_dir / "events.jsonl").read_bytes()),
            "ignored_recoverable_diagnostics": recovered,
            "scope": ("Known routing, request-timeout or DNS reconnect diagnostics preceding a valid single completed turn; raw stream unchanged; recovered wire transport is not independently attested"
                      if allow_dns_recovery else "Known routing reconnect/WebSocket fallback diagnostics preceding a valid single completed turn; raw stream unchanged")}
    return response, details


def decode_output(call_dir, request, returncode):
    """Decode /4, including only the audited timeout and DNS retry shapes."""
    return _decode_current(call_dir, request, returncode, allow_dns_recovery=True)


def decode_v3_output(call_dir, request, returncode):
    """Freeze /3 interpretation, including rejection of DNS/timeout retries."""
    return _decode_current(call_dir, request, returncode, allow_dns_recovery=False)


def decode_previous_output(call_dir, request, returncode):
    """Keep /2 receipt interpretation frozen, including its startup wording."""
    return _decode_output(call_dir, request, returncode, allow_transport_recovery=True)


def decode_legacy_output(call_dir, request, returncode):
    """Preserve the original /1 infrastructure classification of raw errors."""
    return _decode_output(call_dir, request, returncode, allow_transport_recovery=False)


def _write_reservation(path, value):
    """O_EXCL + fsync preserves consumed-call accounting even on broker crashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _artifact(path, response_path):
    return {"path": Path(os.path.relpath(path, response_path.parent)).as_posix(),
            "sha256": digest(path.read_bytes()), "bytes": path.stat().st_size}


def resolve_codex(executable):
    """Resolve the local launcher before consuming any inference reservation."""
    candidate = shutil.which(os.path.expanduser(os.fspath(executable)))
    if candidate is None:
        raise BrokerError("local_setup", "Codex CLI executable is unavailable. Set --codex to an absolute executable path or configure PATH before starting the broker.")
    resolved = Path(candidate).resolve()
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise BrokerError("local_setup", "Codex CLI path must name an executable file.")
    return str(resolved)


def process_request(request_path, response_path, exchange, *, timeout_seconds=180,
                    max_calls=3, codex="codex", effort=EFFORT, invoke=run_cli):
    """Publish evidence before response. Caller must hold the exchange broker lock.

    Returns a receipt on success. Policy errors publish a broker error but do not
    stop the queue. Infrastructure errors additionally publish exchange/fatal.json.
    """
    if effort not in EFFORTS:
        raise ValueError("Pilot effort must be low or medium")
    request_path, response_path, exchange = map(lambda p: Path(p).resolve(), (request_path, response_path, exchange))
    if response_path.exists() or response_path.with_suffix(".broker-error.json").exists():
        raise BrokerError("already_processed", "Refusing to overwrite a broker result")
    if invoke is run_cli:
        codex = resolve_codex(codex)
    request, call_dir, reserved = {}, None, False
    receipt = {"schema": RECEIPT_SCHEMA, "transport": "local_codex_cli", "model": MODEL,
               "configured_model": MODEL, "reasoning_effort": effort, "model_actual": None,
               "model_identity_scope": "CLI model selection; backend model identity is not independently attested",
               "http_receipt": False, "started_unix": time.time(), "cli_invocation_started": False,
               "automatic_retries": 0, "automatic_retry_scope": "broker CLI reinvocations only",
               "wire_retry_count": None, "max_calls_per_episode": max_calls,
               "wire_retry_note": "CLI internal finite wire retries are unknown and uncontrolled; unbounded_connection_retries is disabled. Reservations bound CLI decisions, not backend wire attempts."}
    try:
        raw = request_path.read_bytes()
        if len(raw) > 16_000_000:
            raise BrokerError("invalid_request", "Request exceeds 16 MB")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise BrokerError("invalid_request", "FileSkillController request must be an object")
        request = parsed
        if (request.get("protocol_version") != 1
                or not all(isinstance(request.get(key), str) and request[key]
                           for key in ("request_id", "episode_id", "attempt_id"))
                or not isinstance(request.get("response_schema"), dict)):
            raise BrokerError("invalid_request", "Malformed FileSkillController request")
        receipt.update(request_id=request["request_id"], episode_id=request["episode_id"],
                       attempt_id=request["attempt_id"], request_file_sha256=digest(raw))
        if request.get("expected_model") != MODEL or request.get("expected_reasoning_effort") != effort:
            raise BrokerError("configuration", "Pilot request must match configured gpt-6-astra model and effort")
        if (type(request.get("expires_at")) not in (int, float)
                or not math.isfinite(request["expires_at"]) or request["expires_at"] <= time.time()):
            raise BrokerError("expired_request", "Controller request has expired or lacks a deadline")
        episode_key = digest(json_bytes([request["episode_id"], request["attempt_id"]]))
        request_key = digest(request["request_id"].encode())
        reservations = exchange / "cli_reservations" / episode_key
        reservation_path = reservations / (request_key + ".json")
        if reservation_path.exists():
            raise BrokerError("interrupted_invocation", "Request already consumed a CLI reservation; no automatic replay")
        existing = list((exchange / "cli_reservations").glob("*/*.json"))
        # Invalid accounting is fatal, never treated as an empty/reset budget.
        for path in existing:
            value = json.loads(path.read_text())
            if value.get("episode_key") != episode_key:
                raise BrokerError("reservation_integrity", "One exchange must belong to one episode/attempt")
        if len(existing) >= max_calls:
            raise BrokerError("call_budget", "Episode's CLI invocation budget is exhausted", policy=True)
        prompt = build_prompt(request)
        preflight = input_preflight(prompt)
        receipt.update(input_preflight=preflight, prompt_bytes=preflight["prompt_utf8_bytes"],
                       prompt_characters=preflight["prompt_characters"],
                       prompt_sha256=preflight["prompt_sha256"], prompt_preserves_all_request_fields=True)
        if not preflight["passed"]:
            raise BrokerError("local_input_limit", (
                f"Complete request prompt has {len(prompt)} characters; the local CLI limit is "
                f"{MAX_CLI_PROMPT_CHARACTERS}. No CLI launch or reservation was made; the original "
                "request is unchanged. A different request protocol requires a new, disclosed evaluation variant."))
        call_dir = exchange / "cli_calls" / episode_key / request_key
        call_dir.mkdir(parents=True, exist_ok=False)
        (call_dir / "workdir").mkdir()
        (call_dir / "instructions.txt").write_text(INSTRUCTIONS)
        atomic_json(call_dir / "schema.json", ENVELOPE_SCHEMA)
        (call_dir / "request.json").write_bytes(raw)
        # Keep every request field, including all observations and the full schema.
        (call_dir / "prompt.txt").write_text(prompt)
        command = build_command(call_dir, codex=codex, effort=effort)
        atomic_json(call_dir / "invocation.json", {"argv": command, "model": MODEL, "effort": effort,
                    "started_unix": time.time(), "request_id": request["request_id"],
                    "instructions_sha256": digest(INSTRUCTIONS.encode()), "request_sha256": digest(raw)})
        _write_reservation(reservation_path, {"schema": "persona_robot_bench.codex_cli_reservation/1",
                           "episode_key": episode_key, "request_id": request["request_id"],
                           "request_sha256": digest(raw), "ordinal": len(existing) + 1,
                           "reserved_unix": time.time(), "call_directory": str(call_dir)})
        reserved = True
        receipt.update(cli_invocation_ordinal=len(existing) + 1, consumed_reservation=True,
                       reservation=_artifact(reservation_path, response_path))
        # Persist started evidence before launch; a process crash cannot erase it.
        receipt["cli_invocation_started"] = True
        atomic_json(call_dir / "receipt.started.json", receipt)
        remaining = min(timeout_seconds, request["expires_at"] - time.time())
        if remaining <= 0:
            raise BrokerError("expired_request", "Controller request expired before CLI launch")
        returncode = invoke(command, prompt, call_dir, remaining)
        receipt["returncode"] = returncode
        response, details = decode_output(call_dir, request, returncode)
        receipt.update(details, status="ok", kind="inference", finished_unix=time.time(),
                       response_sha256=digest(json_bytes(response)))
        error = None
    except BrokerError as exc:
        error = exc
    except subprocess.TimeoutExpired:
        error = BrokerError("timeout", "CLI invocation timed out; no automatic retry")
    except (OSError, ValueError, TypeError) as exc:
        error = BrokerError("broker_error", f"Broker failed ({type(exc).__name__}); inspect retained artifacts")
    if error is not None:
        receipt.update(status="error", kind="policy" if error.policy else "infrastructure",
                       error_kind=error.kind, error=str(error), finished_unix=time.time(),
                       consumed_reservation=reserved)
        receipt.update(error.details)
    receipt.update(request_id=request.get("request_id"),
                   request_file=Path(os.path.relpath(request_path, response_path.parent)).as_posix())
    receipt["artifacts"] = {}
    if call_dir is not None:
        for path in sorted(call_dir.iterdir()):
            if path.is_file():
                receipt["artifacts"][path.name] = _artifact(path, response_path)
    receipt_path = response_path.with_suffix(".receipt.json")
    atomic_json(receipt_path, receipt)
    if error is not None:
        record = {"request_id": request.get("request_id"), "kind": receipt["kind"],
                  "error_kind": error.kind, "error": str(error),
                  "receipt_file": receipt_path.name, "recorded_unix": time.time()}
        atomic_json(response_path.with_suffix(".broker-error.json"), record)
        if not error.policy:
            atomic_json(exchange / "fatal.json", record)
        raise error
    atomic_json(response_path, response)
    return receipt


def verify_receipts(exchange, max_calls=3, expected_effort=EFFORT):
    """Recheck CLI artifacts and bindings; never infer a call from its label alone.

    Reservations conservatively count consumed invocation slots, including startup
    failures and crashes. A reserved but unfinished call returns infrastructure_error
    without parsing concurrently written logs. Hash/binding tampering raises ValueError.
    Usage and completed_calls come from hashed actual CLI events, including a normal
    completed model turn whose final response fails controller validation.
    """
    if expected_effort not in EFFORTS:
        raise ValueError("Expected pilot effort must be low or medium")
    exchange = Path(exchange).resolve()
    summary = {"infrastructure_error": False, "policy_error": False,
               "completed_calls": 0, "invocations": 0, "usage": {}}
    reservations = list((exchange / "cli_reservations").glob("*/*.json"))
    summary["invocations"] = len(reservations)
    if len(reservations) > max_calls:
        raise ValueError("CLI reservation budget exceeded")
    ledger, episode_keys = {}, set()
    for path in reservations:
        try:
            item = json.loads(path.read_text())
            rid = item["request_id"]
            if (item.get("schema") != "persona_robot_bench.codex_cli_reservation/1"
                    or path.stem != digest(rid.encode()) or item["episode_key"] != path.parent.name
                    or rid in ledger):
                raise ValueError("Invalid/duplicate CLI reservation identity")
            ledger[rid] = (path, item)
            episode_keys.add(item["episode_key"])
        except (KeyError, TypeError, ValueError):
            # An interrupted reservation write remains consumed and unscored.
            summary["infrastructure_error"] = True
    if len(episode_keys) > 1:
        raise ValueError("One exchange contains reservations for different episodes")
    seen = set()
    def checked_artifact(record, base):
        path = (base / record["path"]).resolve()
        if not path.is_relative_to(exchange) or not path.is_file():
            raise ValueError("CLI evidence artifact missing or outside exchange")
        if path.stat().st_size > 64_000_000:
            raise ValueError("CLI evidence artifact exceeds verification size limit")
        if path.stat().st_size != record.get("bytes", path.stat().st_size) or digest(path.read_bytes()) != record["sha256"]:
            raise ValueError("CLI evidence artifact hash/size mismatch")
        return path
    for path in sorted(exchange.rglob("responses/*.receipt.json")):
        receipt = json.loads(path.read_text())
        if (receipt.get("schema") not in (LEGACY_RECEIPT_SCHEMA, PREVIOUS_RECEIPT_SCHEMA, *STRICT_RECEIPT_SCHEMAS)
                or (receipt.get("schema") == LEGACY_RECEIPT_SCHEMA and expected_effort != EFFORT)
                or receipt.get("transport") != "local_codex_cli"
                or receipt.get("model") != MODEL
                or receipt.get("configured_model") != MODEL or receipt.get("reasoning_effort") != expected_effort
                or receipt.get("http_receipt") is not False or receipt.get("model_actual") is not None):
            raise ValueError("CLI receipt schema/model/transport identity mismatch")
        rid = receipt.get("request_id")
        if rid in seen:
            raise ValueError("Repeated CLI receipt request identity")
        seen.add(rid)
        artifacts = {name: checked_artifact(value, path.parent)
                     for name, value in receipt.get("artifacts", {}).items()}
        response_path = path.with_name(path.name.removesuffix(".receipt.json") + ".json")
        if rid not in ledger:
            if receipt.get("error_kind") == "local_input_limit":
                # A local size rejection is not a charged model attempt. Verify
                # it from the retained controller packet, not its claimed size.
                if (receipt.get("kind") != "infrastructure" or receipt.get("status") != "error"
                        or receipt.get("cli_invocation_started") is not False
                        or receipt.get("consumed_reservation") is not False or artifacts):
                    raise ValueError("Invalid uncharged CLI input preflight disposition")
                relative = receipt.get("request_file")
                if not isinstance(relative, str):
                    raise ValueError("CLI input preflight lacks its retained request")
                request_path = (path.parent / relative).resolve()
                if not request_path.is_relative_to(exchange) or not request_path.is_file():
                    raise ValueError("CLI input preflight request is missing or outside exchange")
                raw = request_path.read_bytes()
                request = json.loads(raw)
                if (not isinstance(request, dict) or request.get("protocol_version") != 1
                        or not isinstance(request.get("response_schema"), dict)
                        or request.get("request_id") != rid
                        or request.get("episode_id") != receipt.get("episode_id")
                        or request.get("attempt_id") != receipt.get("attempt_id")
                        or request.get("expected_model") != MODEL
                        or request.get("expected_reasoning_effort") != expected_effort
                        or digest(raw) != receipt.get("request_file_sha256")):
                    raise ValueError("CLI input preflight request identity or hash mismatch")
                if verify_input_preflight(receipt, request, build_prompt(request))["passed"]:
                    raise ValueError("CLI input preflight rejected a request within its size limit")
            # Only an independently evident exhausted budget is a policy failure
            # before invocation; configuration/preflight errors remain unscored.
            if (receipt.get("error_kind") == "call_budget" and len(reservations) == max_calls
                    and receipt.get("kind") == "policy" and not artifacts):
                summary["policy_error"] = True
            else:
                summary["infrastructure_error"] = True
            continue
        if receipt.get("error_kind") == "interrupted_invocation":
            # A restart's no-replay marker is infrastructure evidence, not a
            # substitute successful call receipt or permission to reset a slot.
            summary["infrastructure_error"] = True
            continue
        reservation_path, reservation = ledger[rid]
        if checked_artifact(receipt["reservation"], path.parent) != reservation_path:
            raise ValueError("CLI receipt reservation mismatch")
        required = {"request.json", "prompt.txt", "schema.json", "instructions.txt", "invocation.json", "receipt.started.json"}
        if not required.issubset(artifacts):
            raise ValueError("CLI receipt lacks required retained artifacts")
        call_dir = artifacts["request.json"].parent
        request = json.loads(artifacts["request.json"].read_text())
        request_path = (path.parent / receipt["request_file"]).resolve()
        if not request_path.is_relative_to(exchange) or not request_path.is_file():
            raise ValueError("Original CLI request missing or outside exchange")
        request_hash = digest(artifacts["request.json"].read_bytes())
        if (digest(request_path.read_bytes()) != request_hash or receipt["request_file_sha256"] != request_hash
                or reservation["request_sha256"] != request_hash or request.get("request_id") != rid
                or request.get("expected_model") != MODEL or request.get("expected_reasoning_effort") != expected_effort
                or digest(json_bytes([request.get("episode_id"), request.get("attempt_id")])) != reservation["episode_key"]):
            raise ValueError("CLI request/receipt/reservation binding mismatch")
        invocation = json.loads(artifacts["invocation.json"].read_text())
        argv = invocation.get("argv", [])
        if (not argv or argv != build_command(call_dir, codex=argv[0], effort=expected_effort)
                or invocation.get("model") != MODEL or invocation.get("effort") != expected_effort
                or invocation.get("request_id") != rid or invocation.get("request_sha256") != request_hash
                or artifacts["instructions.txt"].read_text() != INSTRUCTIONS
                or json.loads(artifacts["schema.json"].read_text()) != ENVELOPE_SCHEMA):
            raise ValueError("CLI invocation identity/isolation/instructions mismatch")
        prompt = artifacts["prompt.txt"].read_bytes()
        if len(prompt) != receipt.get("prompt_bytes") or digest(prompt) != receipt.get("prompt_sha256"):
            raise ValueError("CLI prompt hash/size mismatch")
        try:
            prompt_request = json.loads(prompt.decode().split("\n", 1)[1])
        except (ValueError, IndexError) as exc:
            raise ValueError("Malformed CLI request prompt") from exc
        if prompt_request != request:
            raise ValueError("CLI prompt dropped or changed request fields")
        if "input_preflight" in receipt:
            if not verify_input_preflight(receipt, request, prompt.decode())["passed"]:
                raise ValueError("Oversized CLI input consumed an invocation")
        # A final receipt may document a failed startup/timeout without CLI events.
        if "events.jsonl" not in artifacts:
            summary["infrastructure_error"] = True
            continue
        try:
            events = _events(call_dir)
        except BrokerError:
            summary["infrastructure_error"] = True
            continue
        completions = [event for event in events if isinstance(event, dict) and event.get("type") == "turn.completed"]
        if len(completions) == 1:
            usage = completions[0].get("usage")
            if not isinstance(usage, dict) or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in usage.values()):
                raise ValueError("CLI completed turn lacks valid numeric usage")
            summary["completed_calls"] += 1
            for key, value in usage.items():
                summary["usage"][key] = summary["usage"].get(key, 0) + value
        if (receipt.get("schema") in STRICT_RECEIPT_SCHEMAS and "returncode" not in receipt
                and receipt.get("kind") == "infrastructure"
                and receipt.get("error_kind") in ("timeout", "broker_error", "unsafe_cli_workflow", "provider_protocol")):
            # The broker killed or could not finish the CLI, so there is no CLI
            # exit status to reclassify. Raw tools/protocol/partial output remain
            # rejected infrastructure, with the reservation fully consumed.
            summary["infrastructure_error"] = True
            summary.setdefault("infrastructure_failures", []).append(
                {"request_id": rid, "error_kind": receipt["error_kind"], "error": receipt.get("error", "")})
            continue
        try:
            schema = receipt.get("schema")
            if schema == LEGACY_RECEIPT_SCHEMA and not receipt.get("transport_recovery"):
                decoder = decode_legacy_output
            elif schema in (LEGACY_RECEIPT_SCHEMA, PREVIOUS_RECEIPT_SCHEMA):
                decoder = decode_previous_output
            elif schema == PREVIOUS_STRICT_RECEIPT_SCHEMA:
                decoder = decode_v3_output
            else:
                decoder = decode_output
            response, decoded_details = decoder(call_dir, request, receipt.get("returncode", -1))
        except BrokerError as exc:
            if exc.policy:
                if receipt.get("kind") != "policy" or receipt.get("error_kind") != exc.kind:
                    raise ValueError("CLI policy-error receipt disagrees with actual output")
                summary["policy_error"] = True
            else:
                summary["infrastructure_error"] = True
                if receipt.get("schema") in STRICT_RECEIPT_SCHEMAS:
                    if (receipt.get("kind") != "infrastructure" or receipt.get("error_kind") != exc.kind
                            or receipt.get("provider_failure") != exc.details.get("provider_failure")):
                        raise ValueError("CLI infrastructure-error receipt disagrees with actual failure")
                    summary.setdefault("infrastructure_failures", []).append(
                        {"request_id": rid, "error_kind": exc.kind, "error": str(exc)})
            continue
        if receipt.get("schema") in (PREVIOUS_RECEIPT_SCHEMA, *STRICT_RECEIPT_SCHEMAS) and receipt.get("transport_recovery") != decoded_details.get("transport_recovery"):
            raise ValueError("CLI transport-recovery proof disagrees with raw events")
        if receipt.get("schema") in STRICT_RECEIPT_SCHEMAS and receipt.get("event_validation") != decoded_details.get("event_validation"):
            raise ValueError("CLI event-validation proof disagrees with raw events")
        if (receipt.get("status") != "ok" or receipt.get("kind") != "inference"
                or not response_path.is_file() or digest(response_path.read_bytes()) != receipt.get("response_sha256")
                or json.loads(response_path.read_text()) != response):
            raise ValueError("CLI published response does not match actual output")
    if set(ledger) - seen or (exchange / "fatal.json").exists():
        summary["infrastructure_error"] = True
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", required=True, type=Path)
    parser.add_argument("--model", choices=(MODEL,), default=MODEL)
    parser.add_argument("--effort", choices=EFFORTS, default=EFFORT)
    parser.add_argument("--timeout-seconds", type=float, default=180)
    parser.add_argument("--max-calls", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--poll-seconds", type=float, default=.2)
    parser.add_argument("--idle-timeout-seconds", type=float, default=1800)
    parser.add_argument("--codex", default="codex", help="Local authenticated CLI executable")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if any(not math.isfinite(value) or value <= 0 for value in
           (args.timeout_seconds, args.poll_seconds, args.idle_timeout_seconds)):
        parser.error("Timeouts and polling interval must be finite and positive")
    try:
        args.codex = resolve_codex(args.codex)
    except BrokerError as error:
        parser.error(str(error))
    args.exchange.mkdir(parents=True, exist_ok=True)
    # Root supervision may terminate this broker; unwind run_cli and its child.
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    with (args.exchange / ".astra-pilot-broker.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another Astra broker owns this exchange")
        last_work = time.monotonic()
        while True:
            if (args.exchange / "fatal.json").exists():
                return 2
            if (args.exchange / "stop.json").exists():
                return 0
            for request in sorted(args.exchange.rglob("requests/*.json")):
                response = request.parent.parent / "responses" / request.name
                if response.exists() or response.with_suffix(".broker-error.json").exists():
                    continue
                try:
                    receipt = process_request(request, response, args.exchange,
                                              timeout_seconds=args.timeout_seconds,
                                              max_calls=args.max_calls, codex=args.codex,
                                              effort=args.effort)
                    print(json.dumps({"request_id": receipt["request_id"], "status": "ok"}), flush=True)
                except BrokerError as exc:
                    print(json.dumps({"request_file": request.name, "status": "error", "error_kind": exc.kind}),
                          file=sys.stderr, flush=True)
                    if not exc.policy:
                        return 2
                last_work = time.monotonic()
                if args.once:
                    return 0
            if args.once:
                return 0
            if time.monotonic() - last_work > args.idle_timeout_seconds:
                return 3
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)

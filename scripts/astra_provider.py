"""Native Responses/Chat API transports and verifiable Astra evidence.

The network worker runs in a bounded child process. Keys are read only from
environment variables; response/error headers and HTTP errors are never logged.
Native JSON evidence is retained, never translated into Codex event records.
"""
import argparse
import copy
import fcntl
import hashlib
import http.client
import json
import importlib.util
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlsplit

try:
    from .v2d_model_config import DEEPSEEK, DEEPSEEK_PROTOCOL, request_identity
    from .deepseek_provider import native_request as deepseek_request, MAX_OUTPUT_TOKENS as DEEPSEEK_MAX_OUTPUT_TOKENS
except ImportError:
    from v2d_model_config import DEEPSEEK, DEEPSEEK_PROTOCOL, request_identity
    from deepseek_provider import native_request as deepseek_request, MAX_OUTPUT_TOKENS as DEEPSEEK_MAX_OUTPUT_TOKENS

MODEL = "gpt-6-astra"
API_EFFORT = "medium"
GEMINI_MODEL = "gemini-robotics-er-2-preview"
GEMINI_EFFORT = "not_applicable"
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
PROVIDERS = {"responses": "openai_responses", "chat_completions": "openai_chat_completions", DEEPSEEK_PROTOCOL: "deepseek_chat_completions"}
IDENTITY_ATTEMPT_FILES = ("request.json", "prompt.txt", "schema.json", "response.json", "events.jsonl", "stderr.log", "invocation.json")
IDENTITY_RETRY_TASKS = {17: "v2d_g1_clip17_walking",
                        298: "v2d_clip298_sign_family_humanoid",
                        338: "v2d_clip338_sign_deaf_humanoid",
                        **{number: f"v2d_clip{number}_step_in_place" for number in range(49, 99)}}


def require_identity_retry_task(request):
    task = request.get("task", {})
    require(type(task.get("clip_id")) is int and task["clip_id"] in IDENTITY_RETRY_TASKS
            and task.get("key") == IDENTITY_RETRY_TASKS[task["clip_id"]],
            "Codex identity retry is supported only for clip17 walking, registered clip49–98 stepping and exact clip298/338 signing contracts; "
            "disable PRB_CODEX_IDENTITY_RETRIES for other tasks")


def validate_action_schema(response, schema):
    path = Path(__file__).resolve().parents[1] / "persona_robot_bench/external_controller.py"
    if str(path.parents[1]) not in sys.path:
        sys.path.insert(0, str(path.parents[1]))
    spec = importlib.util.spec_from_file_location("persona_robot_bench._astra_identity_schema", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._validate(response, schema)


def request_id_mismatch_only(response, request, schema):
    """Eligibility diagnostic only. This never authorizes the rejected output."""
    if (not isinstance(response, dict) or not isinstance(response.get("request_id"), str)
            or not response["request_id"] or response["request_id"] == request["request_id"]
            or response.get("model") != request.get("expected_model", MODEL)
            or response.get("reasoning_effort") != request.get("expected_reasoning_effort")):
        return False
    diagnostic = copy.deepcopy(schema)
    diagnostic["properties"]["request_id"].pop("enum", None)
    try:
        validate_action_schema(response, diagnostic)
    except (ValueError, RuntimeError):
        return False
    return True


def codex_completed_usage(folder):
    """Read attested usage independently of whether model output is valid JSON."""
    wire = [strict_json(line) for line in (Path(folder) / "events.jsonl").read_bytes().splitlines() if line.strip()]
    completed = [event for event in wire if event.get("type") == "turn.completed"]
    require(len(completed) == 1, "Missing or ambiguous completed Codex usage event")
    usage = completed[0].get("usage")
    require(isinstance(usage, dict) and usage and all(type(value) is int and value >= 0 for value in usage.values()),
            "Missing or invalid completed Codex usage")
    return usage


def codex_event_usage(folder, response_raw):
    """Require an actual completed event matching the saved model output."""
    wire = [strict_json(line) for line in (Path(folder) / "events.jsonl").read_bytes().splitlines() if line.strip()]
    completed = [event for event in wire if event.get("type") == "turn.completed"]
    messages = [event["item"]["text"] for event in wire if event.get("type") == "item.completed"
                and event.get("item", {}).get("type") == "agent_message"]
    require(len(completed) == 1 and any(strict_json(message) == strict_json(response_raw) for message in messages),
            "Codex completion does not match the saved response")
    return codex_completed_usage(folder)


def inference_call_count(receipt):
    """Count real attempt records separately from accepted simulator decisions."""
    retry = receipt.get("identity_retry")
    if retry is None:
        if receipt.get("backend", "codex") == "codex" and receipt.get("codex_inference_attempted") is False:
            return 0
        return 1
    require(receipt.get("backend", "codex") == "codex" and retry.get("version") == 1
            and retry.get("model_calls") == 2 and len(retry.get("attempts", [])) == 2,
            "Invalid bounded Codex retry descriptor")
    return 2


def reserve_codex_attempt(work, request, attempt, max_calls, prompt_sha256):
    """A retry consumes the existing call cap; reservations survive restarts."""
    require(attempt in (0, 1) and type(max_calls) is int and max_calls > 0, "Invalid Codex attempt budget")
    descriptor = os.open(Path(work) / "codex-attempt-budget.json", os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        raw = stream.read()
        ledger = strict_json(raw) if raw else {"version": 1, "max_calls": max_calls, "attempts": []}
        if not raw:
            require(all(strict_json(path.read_bytes()).get("codex_inference_attempted") is False
                        for path in Path(work).glob("*/invocation.json")),
                    "Identity retries require a fresh inference work directory")
        require(ledger.get("version") == 1 and ledger.get("max_calls") == max_calls
                and isinstance(ledger.get("attempts"), list), "Codex attempt budget changed or is corrupt")
        attempts = ledger["attempts"]
        require(not any(row.get("request_id") == request["request_id"] and row.get("attempt") == attempt for row in attempts),
                "Codex inference attempt was already reserved; no duplicate inference")
        require(len(attempts) < max_calls, "Codex actual-inference call budget exhausted")
        attempts.append(dict(request_id=request["request_id"], attempt=attempt,
                             prompt_sha256=prompt_sha256, reserved_unix=time.time()))
        stream.seek(0)
        stream.write(json.dumps(ledger, indent=2) + "\n")
        stream.truncate()
        stream.flush()
        os.fsync(stream.fileno())


def audit_codex_identity_retry(folder, receipt, request, request_raw, response_raw):
    """Verify both immutable attempts and the byte-exact selected completion."""
    folder = Path(folder)
    retry = receipt.get("identity_retry")
    if retry is None:
        require(not (folder / "identity_attempts").exists(), "Retry evidence is missing its accounting descriptor")
        return []
    inference_call_count(receipt)
    require_identity_retry_task(request)
    require(retry.get("selected_attempt") == 1 and receipt.get("status") == "inference_complete",
            "No accepted identity-retry completion")
    paths, records, usages = [], [], []
    schema = strict_json((folder / "schema.json").read_bytes())
    for index, descriptor in enumerate(retry["attempts"]):
        relative = f"identity_attempts/{index}"
        require(descriptor.get("directory") == relative and set(descriptor.get("sha256", {})) == set(IDENTITY_ATTEMPT_FILES),
                "Unexpected identity retry evidence layout")
        attempt = folder / relative
        require(not attempt.is_symlink() and attempt.resolve().is_relative_to(folder.resolve()), "Retry evidence escaped its inference folder")
        for name, expected in descriptor["sha256"].items():
            path = attempt / name
            require(not path.is_symlink() and sha(path.read_bytes()) == expected, "Identity retry evidence changed: " + name)
            paths.append(path)
        record = strict_json((attempt / "invocation.json").read_bytes())
        raw = (attempt / "response.json").read_bytes()
        response = strict_json(raw)
        require((attempt / "request.json").read_bytes() == request_raw
                and (attempt / "prompt.txt").read_bytes() == (folder / "prompt.txt").read_bytes()
                and (attempt / "schema.json").read_bytes() == (folder / "schema.json").read_bytes(),
                "Identity retry changed model inputs or observation")
        validate_provider_receipt(record, request, request_raw, raw, require_complete=index == 1)
        require(record.get("backend", "codex") == "codex" and "identity_retry" not in record,
                "Retry attempts must be individual Codex invocations")
        require(record.get("codex_inference_attempted") is True, "Retry receipt has no actual invocation attempt")
        require(record.get("identity_retry_policy") == {"version": 1, "max_retries": 1,
                "task_key": request["task"]["key"]}, "Retry policy was not frozen before inference")
        require(record.get("response_sha256") == sha(raw) and record.get("prompt_sha256") == sha((attempt / "prompt.txt").read_bytes()),
                "Retry invocation input/output hash mismatch")
        usage = codex_event_usage(attempt, raw)
        require(record.get("usage") == usage, "Retry usage differs from the actual completed event")
        start, finish = record.get("started_unix"), record.get("finished_unix")
        require(all(type(value) in (int, float) and math.isfinite(value) for value in (start, finish))
                and request.get("created_at", start) <= start <= finish <= request.get("expires_at", finish),
                "Retry inference lies outside the original request deadline")
        if index == 0:
            require(record.get("status") == "failed" and record.get("rejection_reason") == "request_id_mismatch"
                    and request_id_mismatch_only(response, request, schema), "First attempt was not an identity-only rejection")
        else:
            require(raw == response_raw and {key: value for key, value in receipt.items() if key != "identity_retry"} == record,
                    "Canonical receipt/output differs from the selected real attempt")
            validate_action_schema(response, schema)
        records.append(record)
        usages.append(usage)
    require(records[0]["finished_unix"] <= records[1]["started_unix"], "Retry started before its first rejection")
    expected_command = list(records[0]["command"])
    require("-o" in expected_command, "Missing original Codex output path")
    output_index = expected_command.index("-o") + 1
    expected_command[output_index] = str(Path(expected_command[output_index]).parent / "identity_attempts/1/response.json")
    require(records[1]["command"] == expected_command, "Identity retry changed the inference command")
    total = {key: sum(usage.get(key, 0) for usage in usages) for key in set().union(*usages)}
    require(retry.get("usage_complete") is True and retry.get("usage_by_attempt") == usages and retry.get("total_usage") == total,
            "Retry token accounting does not include both calls")
    return paths


def planner_identity(model=MODEL, effort=API_EFFORT, *, backend="api", protocol=None):
    """Validate an explicit planner identity, never substitute a different model.

    Gemini's not_applicable is the local action-envelope label, not a requested
    provider reasoning level. Codex continues to support only the Astra contract.
    """
    require(backend in ("api", "codex"), "Unknown planner backend")
    if model == MODEL:
        require(effort in (("medium",) if backend == "api" else ("medium", "ultra")),
                "Unsupported Astra reasoning effort")
    else:
        require(model == GEMINI_MODEL and effort == GEMINI_EFFORT and backend == "api",
                "Unsupported planner model/effort/backend")
        require(protocol in (None, "chat_completions"), "Gemini requires Chat Completions")
    return model, effort


def configured_planner_identity():
    """Child-process identity selected by the unified entrypoint before imports."""
    return planner_identity(os.environ.get("PRB_ASTRA_MODEL", MODEL),
                            os.environ.get("PRB_ASTRA_REASONING_EFFORT", API_EFFORT),
                            backend=os.environ.get("PRB_ASTRA_BACKEND", "codex"),
                            protocol=os.environ.get("PRB_ASTRA_API_PROTOCOL", "responses"))


def api_protocol():
    value = os.environ.get("PRB_ASTRA_API_PROTOCOL", "responses")
    require(value in PROVIDERS, "Unsupported API protocol")
    return value


def completion_limit(protocol=None):
    protocol = api_protocol() if protocol is None else protocol
    raw = os.environ.get("PRB_ASTRA_API_MAX_COMPLETION_TOKENS", "4096")
    if raw == "provider_max":
        require(protocol == DEEPSEEK_PROTOCOL, "provider_max is supported only for DeepSeek")
        return DEEPSEEK_MAX_OUTPUT_TOKENS
    try:
        value = int(raw)
    except ValueError:
        raise ValueError("API completion token limit must be an integer") from None
    minimum, maximum = (1, DEEPSEEK_MAX_OUTPUT_TOKENS) if protocol == DEEPSEEK_PROTOCOL else (32, 32768)
    require(minimum <= value <= maximum,
            f"API completion token limit must be between {minimum} and {maximum}")
    return value


def reserve_api_attempt(request):
    """Persist an optional shared hard cap BEFORE any inference child starts.

    Failed transport/parse calls still consume reservations. The lock covers the
    whole read/validate/write transaction, and repeated request IDs cannot launch
    again. The pre-created ledger is local run control, never an API credential.
    """
    path = os.environ.get("PRB_ASTRA_API_BUDGET_FILE")
    if path is None:
        return None
    with open(path, "r+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        ledger = strict_json(stream.read())
        total, per_clip = ledger.get("max_calls"), ledger.get("per_clip_max_calls")
        allowed, attempts = ledger.get("allowed_clip_ids"), ledger.get("attempts")
        require(type(total) is int and total > 0 and type(per_clip) is int and per_clip > 0
                and isinstance(allowed, list) and bool(allowed)
                and all(type(n) is int and n > 0 for n in allowed)
                and len(set(allowed)) == len(allowed) and isinstance(attempts, list),
                "Invalid API request-budget ledger")
        clip = request.get("task", {}).get("clip_id")
        identity = request.get("request_id")
        require(type(clip) is int and clip in allowed, "Clip is outside the authorized API request budget")
        require(isinstance(identity, str) and bool(identity), "Missing budget request identity")
        require(all(isinstance(a, dict) and type(a.get("clip_id")) is int
                    and a["clip_id"] in allowed and isinstance(a.get("request_id"), str) for a in attempts),
                "Corrupted API request-budget ledger")
        require(all(a["request_id"] != identity for a in attempts), "API request was already reserved; no inference retry")
        require(len(attempts) < total, "Total API request budget exhausted")
        require(sum(a["clip_id"] == clip for a in attempts) < per_clip, "Per-clip API request budget exhausted")
        reservation = {"request_id": identity, "clip_id": clip, "reserved_unix": time.time(),
                       "reservation": len(attempts) + 1}
        attempts.append(reservation)
        stream.seek(0)
        stream.write(json.dumps(ledger, indent=2, allow_nan=False) + "\n")
        stream.truncate()
        stream.flush()
        os.fsync(stream.fileno())
        return reservation


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strict_json(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, "Duplicate JSON field")
            result[key] = value
        return result
    def constant(_value):
        raise ValueError("Nonfinite JSON number")
    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, UnicodeError):
        raise ValueError("Malformed provider JSON") from None


def environment_names(args):
    names = (getattr(args, "api_base_url_env", None) or os.environ.get("PRB_ASTRA_API_BASE_URL_ENV", "OPENAI_BASE_URL"),
             getattr(args, "api_key_env", None) or os.environ.get("PRB_ASTRA_API_KEY_ENV", "OPENAI_API_KEY"))
    require(all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in names),
            "API selectors must be environment variable names")
    return names


def api_configuration(base_name, key_name, protocol=None):
    """Validate without ever including an environment value in diagnostics."""
    require(all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in (base_name, key_name)),
            "API selectors must be environment variable names")
    protocol = api_protocol() if protocol is None else protocol
    base = os.environ.get(base_name, "https://api.deepseek.com" if protocol == DEEPSEEK_PROTOCOL else "https://api.openai.com/v1")
    key = os.environ.get(key_name, "")
    require(bool(key.strip()) and not any(c.isspace() for c in key), "API key environment variable is missing or invalid")
    try:
        parsed = urlsplit(base)
        valid = (parsed.scheme == "https" and bool(parsed.hostname) and parsed.username is None
                 and parsed.password is None and not parsed.query and not parsed.fragment
                 and not any(c.isspace() for c in base))
        _ = parsed.port
    except ValueError:
        valid = False
    require(valid, "API base URL must be HTTPS without credentials, query, or fragment")
    protocol = api_protocol() if protocol is None else protocol
    require(protocol in PROVIDERS, "Unsupported API protocol")
    suffix = "/chat/completions" if protocol in ("chat_completions", DEEPSEEK_PROTOCOL) else "/responses"
    return base.rstrip("/") + suffix, key


def native_request(prompt, request, request_raw, protocol="responses", max_completion_tokens=4096):
    if protocol == DEEPSEEK_PROTOCOL:
        return deepseek_request(prompt, request, max_completion_tokens)
    require(request.get("expected_model", MODEL) == MODEL
            and request.get("expected_reasoning_effort") == API_EFFORT,
            "API backend requires gpt-6-astra with medium reasoning")
    require(protocol in PROVIDERS, "Unsupported API protocol")
    if protocol in ("chat_completions", DEEPSEEK_PROTOCOL):
        require(type(max_completion_tokens) is int and 32 <= max_completion_tokens <= 32768,
                "Invalid bounded Chat completion token limit")
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "response_format": {"type": "json_object"}, "n": 1, "stream": False}
        if model == MODEL:
            payload.update(reasoning_effort=effort, max_completion_tokens=max_completion_tokens)
        else:
            payload["max_tokens"] = max_completion_tokens
        return payload
    return {"model": MODEL, "reasoning": {"effort": API_EFFORT}, "input": prompt,
            "tools": [], "tool_choice": "none", "store": False, "stream": False,
            "metadata": {"request_id": request["request_id"], "request_sha256": sha(request_raw)}}


def chat_usage_accounting(usage):
    """Describe two exact native accounting conventions without changing usage.

    Standard Chat counts reasoning inside completion_tokens. Some compatible
    providers report visible completion_tokens separately and include the exact
    reasoning_tokens detail only in total_tokens. Accept that explicit arithmetic
    only; the completion cap always covers total_tokens minus prompt_tokens.
    """
    require(isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")),
            "Missing or invalid native Chat usage")
    details = usage.get("completion_tokens_details")
    require(details is None or isinstance(details, dict), "Invalid native completion-token details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    require(reasoning is None or (type(reasoning) is int and reasoning >= 0),
            "Invalid native reasoning-token detail")
    prompt, completion, total = (usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if total == prompt + completion:
        require(reasoning is None or reasoning <= completion,
                "Reasoning tokens cannot exceed standard completion tokens")
        convention = "reasoning_included_in_completion_tokens"
    else:
        require(reasoning is not None and total == prompt + completion + reasoning,
                "Native Chat usage does not match a supported exact accounting convention")
        convention = "reasoning_reported_separately_from_completion_tokens"
    return {"convention": convention, "basis": "inferred_from_exact_native_usage_arithmetic",
            "prompt_tokens": prompt, "native_completion_tokens": completion,
            "reasoning_tokens": reasoning, "total_tokens": total,
            "completion_tokens_including_reasoning": total - prompt}


def native_output(provider, protocol="responses", *, model=MODEL, effort=API_EFFORT):
    """Accept completed assistant text only; reject tools, refusals and partials."""
    require(protocol in PROVIDERS, "Unsupported API protocol")
    require(model == (DEEPSEEK if protocol == DEEPSEEK_PROTOCOL else MODEL), "Protocol/model mismatch")
    if protocol in ("chat_completions", DEEPSEEK_PROTOCOL):
        require(isinstance(provider, dict) and provider.get("object") == "chat.completion"
                and provider.get("error") is None, "Provider did not return a Chat completion")
        require(isinstance(provider.get("id"), str) and bool(provider["id"]), "Missing provider response ID")
        require(provider.get("model") == model, "Provider model mismatch")
        echoed_effort = provider.get("reasoning_effort")
        if echoed_effort is not None:
            require(echoed_effort == effort, "Provider reasoning effort mismatch")
        choices = provider.get("choices")
        require(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict),
                "Ambiguous Chat completion choices")
        choice = choices[0]
        message = choice.get("message")
        require(choice.get("finish_reason") == "stop" and choice.get("index") == 0
                and isinstance(message, dict) and message.get("role") == "assistant"
                and not message.get("refusal") and not message.get("tool_calls")
                and not message.get("function_call") and isinstance(message.get("content"), str)
                and bool(message["content"].strip()), "Provider refused or returned incomplete/non-text Chat output")
        chat_usage_accounting(provider.get("usage"))
        return message["content"].encode("utf-8")
    require(isinstance(provider, dict) and provider.get("object") == "response"
            and provider.get("status") == "completed" and provider.get("error") is None
            and provider.get("incomplete_details") is None,
            "Provider response is not a completed inference")
    require(isinstance(provider.get("id"), str) and bool(provider["id"]), "Missing provider response ID")
    require(provider.get("model") == MODEL and provider.get("reasoning", {}).get("effort") == API_EFFORT,
            "Provider model or reasoning effort mismatch")
    output = provider.get("output")
    require(isinstance(output, list) and bool(output), "Missing provider output")
    texts, messages = [], 0
    for item in output:
        require(isinstance(item, dict), "Malformed provider output item")
        if item.get("type") == "reasoning":
            continue
        require(item.get("type") == "message" and item.get("role") == "assistant"
                and item.get("status") == "completed", "Unexpected provider tool or incomplete output")
        messages += 1
        require(isinstance(item.get("content"), list) and bool(item["content"]), "Empty provider message")
        for part in item["content"]:
            require(isinstance(part, dict) and part.get("type") == "output_text"
                    and isinstance(part.get("text"), str), "Provider refused or returned non-text output")
            texts.append(part["text"])
    require(messages == 1 and bool("".join(texts).strip()), "Ambiguous or empty provider assistant message")
    usage = provider.get("usage")
    require(isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0
            for k in ("input_tokens", "output_tokens", "total_tokens")), "Missing or invalid native API usage")
    return "".join(texts).encode("utf-8")


def _network_worker(folder, base_name, key_name, timeout):
    """HTTPS only, no redirects/retries; parent bounds the entire wall time."""
    folder = Path(folder)
    protocol = api_protocol()
    metadata = {"transport": "https_" + protocol, "status": "failed"}
    connection = None
    try:
        endpoint, key = api_configuration(base_name, key_name, protocol)
        payload = (folder / "provider-request.json").read_bytes()
        require(key.encode() not in payload, "Credential detected in provider request")
        url = urlsplit(endpoint)
        connection = http.client.HTTPSConnection(url.hostname, url.port, timeout=timeout)
        connection.request("POST", url.path, body=payload,
                           headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                                    "Accept": "application/json"})
        response = connection.getresponse()
        metadata.update(status_code=response.status, endpoint_sha256=sha(endpoint.encode()))
        require(response.status == 200, "Provider HTTP request failed")
        raw = response.read(MAX_RESPONSE_BYTES + 1)
        require(len(raw) <= MAX_RESPONSE_BYTES, "Provider response exceeds size limit")
        # An untrusted endpoint can echo Authorization. Do not retain it even as
        # an error response; exact raw evidence is available only when key-free.
        require(key.encode() not in raw, "Credential detected in provider response")
        request_id = response.getheader("x-request-id")
        require(request_id is None or (len(request_id) <= 512 and key not in request_id),
                "Invalid provider HTTP request ID")
        # Check decoded strings as well, so JSON unicode escapes cannot hide
        # an echoed secret before later error/schema formatting decodes it.
        decoded = strict_json(raw)
        require(key not in json.dumps(decoded, ensure_ascii=False), "Credential detected in decoded provider response")
        # Assistant output is itself a JSON document encoded inside the native
        # response JSON. Inspect that second level before retaining either file.
        for item in decoded.get("output", []) if isinstance(decoded, dict) else []:
            for part in item.get("content", []) if isinstance(item, dict) else []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    try:
                        action = strict_json(part["text"])
                    except ValueError:
                        continue
                    require(key not in json.dumps(action, ensure_ascii=False),
                            "Credential detected in decoded action")
        for choice in decoded.get("choices", []) if isinstance(decoded, dict) else []:
            message = choice.get("message", {}) if isinstance(choice, dict) else {}
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                try:
                    action = strict_json(content)
                except ValueError:
                    continue
                require(key not in json.dumps(action, ensure_ascii=False), "Credential detected in decoded Chat action")
        (folder / "provider-response.json").write_bytes(raw)
        metadata.update(status="received", http_request_id=request_id)
    except Exception as exc:
        # Do not stringify provider/network exceptions: they may contain keys,
        # response bodies, endpoint credentials or authorization headers.
        metadata["error_type"] = type(exc).__name__
    finally:
        if connection is not None:
            connection.close()
    (folder / "provider-http.json").write_text(json.dumps(metadata, indent=2))
    return 0 if metadata["status"] == "received" else 1


def run_api(args, folder, prompt, request, request_raw, timeout):
    """Return exact model text and a receipt fragment from one native API call."""
    try:
        from .astra_process import run_group
    except ImportError:
        from astra_process import run_group
    base_name, key_name = environment_names(args)
    protocol = api_protocol()
    _endpoint, key = api_configuration(base_name, key_name, protocol)
    require(math.isfinite(timeout) and timeout > 0, "API timeout must be positive and finite")
    token_limit = completion_limit(protocol) if protocol in ("chat_completions", DEEPSEEK_PROTOCOL) else 4096
    payload = json.dumps(native_request(prompt, request, request_raw, protocol, token_limit),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    require(key.encode() not in payload, "Credential detected in provider request")
    (folder / "provider-request.json").write_bytes(payload)
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(folder),
               "--api-base-url-env", base_name, "--api-key-env", key_name, "--timeout", str(timeout)]
    reservation = reserve_api_attempt(request)
    if reservation is not None:
        (folder / "budget-reservation.json").write_text(json.dumps(reservation, indent=2))
    try:
        result = run_group(command, timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise TimeoutError("API inference exceeded its bounded deadline") from None
    require(result.returncode == 0, "API transport failed; see sanitized provider-http.json")
    raw = (folder / "provider-response.json").read_bytes()
    http = strict_json((folder / "provider-http.json").read_bytes())
    require(key.encode() not in raw, "Credential detected in provider response")
    provider = strict_json(raw)
    api = {"request_body": payload.decode("utf-8"), "response_body": raw.decode("utf-8"),
           "request_sha256": sha(payload), "response_sha256": sha(raw),
           "response_id": provider.get("id"), "http": http,
           "api_base_url_env": base_name, "api_key_env": key_name}
    # Store native evidence before validating output, including rejected calls.
    invocation_path = folder / "invocation.json"
    invocation = strict_json(invocation_path.read_bytes())
    invocation.update(api=api, usage=provider.get("usage"), provider=PROVIDERS[protocol])
    invocation_path.write_text(json.dumps(invocation, indent=2))
    model, effort = request_identity(request)
    output = native_output(provider, protocol, model=model, effort=effort)
    accounting = None
    if protocol in ("chat_completions", DEEPSEEK_PROTOCOL):
        accounting = chat_usage_accounting(provider["usage"])
        invocation["usage_accounting"] = accounting
        invocation_path.write_text(json.dumps(invocation, indent=2))
        require(accounting["completion_tokens_including_reasoning"] <= token_limit,
                "Provider exceeded the requested completion token limit")
    strict_json(output)
    if protocol == "responses":
        require(provider.get("metadata") == native_request(prompt, request, request_raw)["metadata"],
                "Provider response metadata belongs to a different request")
    return output, {"api": api, "usage": provider["usage"], "provider": PROVIDERS[protocol],
                    **({"usage_accounting": accounting} if accounting is not None else {}),
                    "requested_reasoning_effort": effort,
                    **({"provider_model": provider["model"], "system_fingerprint": provider.get("system_fingerprint")}
                       if protocol == DEEPSEEK_PROTOCOL else {}),
                    "served_reasoning_effort": (provider.get("reasoning_effort") if protocol in ("chat_completions", DEEPSEEK_PROTOCOL)
                                                else provider.get("reasoning", {}).get("effort")),
                    "reasoning_attestation": ("requested_only" if protocol in ("chat_completions", DEEPSEEK_PROTOCOL)
                                              and provider.get("reasoning_effort") is None else "provider_echo")}


def validate_provider_receipt(receipt, request, request_raw, response_raw, *, require_complete=True):
    """Validate copied receipts without requiring a shared broker filesystem."""
    model, effort = request_identity(request)
    require(receipt.get("request_id") == request["request_id"]
            and receipt.get("model") == request.get("expected_model", MODEL)
            and receipt.get("reasoning_effort") == request.get("expected_reasoning_effort", receipt.get("reasoning_effort"))
            and receipt.get("request_sha256") == sha(request_raw), "Inference receipt request identity/hash mismatch")
    if require_complete:
        require(receipt.get("status") == "inference_complete"
                and receipt.get("response_sha256") == sha(response_raw), "Invalid model inference receipt")
    backend = receipt.get("backend", "codex")
    require(backend in ("codex", "api"), "Unknown inference backend")
    if backend == "codex":
        require(model == MODEL, "Codex receipt cannot attest a DeepSeek request")
        command = receipt.get("command", [])
        require(isinstance(command, list) and "-m" in command
                and command[command.index("-m") + 1:command.index("-m") + 2] == [MODEL]
                and f'model_reasoning_effort="{receipt["reasoning_effort"]}"' in command,
                "Saved invocation does not attest the requested Astra effort")
        return
    protocols = {value: key for key, value in PROVIDERS.items()}
    require(receipt.get("provider") in protocols and "command" not in receipt,
            "API receipt must describe native provider evidence")
    protocol = protocols[receipt["provider"]]
    api = receipt.get("api")
    require(isinstance(api, dict), "Missing native API receipt")
    try:
        sent, received = api["request_body"].encode("utf-8"), api["response_body"].encode("utf-8")
    except (KeyError, AttributeError, UnicodeError):
        raise ValueError("Missing native API request/response bytes") from None
    require(sha(sent) == api.get("request_sha256") and sha(received) == api.get("response_sha256"),
            "Native API evidence hash mismatch")
    payload, provider = strict_json(sent), strict_json(received)
    require(isinstance(payload, dict), "Invalid native API request")
    prompt = payload.get("input")
    token_limit = 4096
    if protocol in ("chat_completions", DEEPSEEK_PROTOCOL):
        messages = payload.get("messages")
        require(isinstance(messages, list) and len(messages) == 1 and isinstance(messages[0], dict),
                "Invalid native Chat prompt")
        prompt = messages[0].get("content")
        token_limit = payload.get("max_tokens" if protocol == DEEPSEEK_PROTOCOL else "max_completion_tokens")
    require(isinstance(prompt, str), "Invalid native API prompt")
    require(payload == native_request(prompt, request, request_raw, protocol, token_limit)
            and sha(prompt.encode("utf-8")) == receipt.get("prompt_sha256"),
            "Native API request or prompt differs from simulator request")
    require(native_output(provider, protocol, model=model, effort=effort) == response_raw, "Response differs from exact native API output")
    if protocol in ("chat_completions", DEEPSEEK_PROTOCOL):
        accounting = chat_usage_accounting(provider["usage"])
        require(receipt.get("usage_accounting") == accounting,
                "Chat usage accounting differs from native usage evidence")
        require(accounting["completion_tokens_including_reasoning"] <= token_limit,
                "Provider exceeded the requested completion token limit")
    require((protocol in ("chat_completions", DEEPSEEK_PROTOCOL) or provider.get("metadata") == payload["metadata"])
            and provider["id"] == api.get("response_id")
            and provider["usage"] == receipt.get("usage"), "Native API identity or usage mismatch")
    if protocol in ("chat_completions", DEEPSEEK_PROTOCOL):
        require(receipt.get("requested_reasoning_effort") == effort
                and receipt.get("served_reasoning_effort") == provider.get("reasoning_effort")
                and receipt.get("reasoning_attestation") == ("not_requested" if model != MODEL else
                                                            "requested_only" if provider.get("reasoning_effort") is None
                                                            else "provider_echo"),
                "Chat reasoning attestation differs from native evidence")
    if protocol == DEEPSEEK_PROTOCOL:
        require(receipt.get("provider_model") == provider["model"]
                and "system_fingerprint" in receipt
                and receipt["system_fingerprint"] == provider.get("system_fingerprint"),
                "DeepSeek identity/fingerprint differs from native evidence")
    http = api.get("http", {})
    require(http.get("transport") == "https_" + protocol and http.get("status") == "received"
            and http.get("status_code") == 200 and re.fullmatch(r"[a-f0-9]{64}", http.get("endpoint_sha256", "")),
            "Missing successful native HTTPS transport evidence")
    # Bind timestamp evidence to the request's original lifetime; historical
    # audits compare those timestamps, never today's wall clock.
    start, finish = receipt.get("started_unix"), receipt.get("finished_unix")
    require(all(type(t) in (int, float) and math.isfinite(t) for t in (start, finish))
            and start <= finish, "Invalid API inference timestamps")
    require(request.get("created_at", start) <= start <= finish <= request.get("expires_at", finish),
            "Stale API inference outside simulator request lifetime")


def audit_provider_evidence(folder, receipt, request, request_raw, response_raw, *, require_complete=True):
    """Verify the independently retained native files and return their paths."""
    require(receipt.get("backend") == "api", "Native provider audit requires API backend")
    validate_provider_receipt(receipt, request, request_raw, response_raw, require_complete=require_complete)
    api = receipt["api"]
    paths = [Path(folder) / name for name in ("provider-request.json", "provider-response.json", "provider-http.json")]
    require(paths[0].read_bytes() == api["request_body"].encode("utf-8")
            and paths[1].read_bytes() == api["response_body"].encode("utf-8")
            and strict_json(paths[2].read_bytes()) == api["http"], "Native API sidecar evidence differs from receipt")
    require(not (Path(folder) / "events.jsonl").exists(), "API invocation contains a fabricated Codex event file")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--api-base-url-env", required=True)
    parser.add_argument("--api-key-env", required=True)
    parser.add_argument("--timeout", type=float, required=True)
    args = parser.parse_args()
    sys.exit(_network_worker(args.worker, args.api_base_url_env, args.api_key_env, args.timeout))

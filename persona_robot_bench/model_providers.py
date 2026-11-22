"""Official HTTP transports for the benchmark's existing file-RPC skill interface.

Only the broker imports this module; simulator processes need no API credentials.
The shared prompt describes an assisted skill-planning benchmark, not end-to-end
visual control. Server-side JSON uses a small ``plan_json`` envelope because the
native skill schema exceeds providers' union/constraint limits. Its contents are
always checked against the unchanged, full simulator schema locally.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import time
import urllib.error
import urllib.request

from .external_controller import ControllerError, _validate, atomic_json


PROFILES = {
    "gemini4": {"provider": "google", "model": "gemini-4-argon", "api_key_env": "GEMINI_API_KEY"},
    "opus5.5": {"provider": "anthropic", "model": "claude-opus-5-5", "api_key_env": "ANTHROPIC_API_KEY"},
    "fable5.1": {"provider": "anthropic", "model": "claude-fable-5-1", "api_key_env": "ANTHROPIC_API_KEY"},
}
EFFORTS = {"google": ("low", "medium", "high"),
           "anthropic": ("low", "medium", "high", "xhigh", "max")}
RECEIPT_SCHEMA = "persona_robot_bench.official_model_inference/1"
POLICY_ERRORS = {"refusal", "truncated_output", "malformed_output", "binding_mismatch"}
MAX_HTTP_BYTES = 8_000_000
ENVELOPE_SCHEMA = {"type": "object", "properties": {"plan_json": {"type": "string"}},
                   "required": ["plan_json"], "additionalProperties": False}
SYSTEM_PROMPT = """You select physically executed robot skills for PersonaRobotBench.
This is an assisted skill-planning evaluation. The supplied request may expose
privileged reference goals and evaluator information; honor that disclosure.
Use only allowed skills and measured observations, and obey the execution contract.
No executable code, scene edits, fabricated observations, or evaluator changes.
Choose one or more steps, including conditional recovery when useful. All optional
action fields required by the schema must be present, with null for defaults.
Return exactly a JSON object with a single field plan_json. Its value must be a
JSON-encoded string containing the entire controller response matching the supplied
response_schema. Copy request_id, expected_model (as model), and
expected_reasoning_effort (as reasoning_effort) exactly. The rationale is a short
decision summary; do not provide hidden reasoning or a chain of thought.
"""


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def redact(value, secrets=()):
    """Defence in depth for unexpected credential echoes in provider errors."""
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        return value
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, dict):
        return {key: ("[REDACTED]" if key.lower() in
                       {"authorization", "x-api-key", "x-goog-api-key", "api_key", "access_token"}
                      else redact(item, secrets)) for key, item in value.items()}
    return value


class InferenceError(RuntimeError):
    """A classified inference error, retaining sanitized evidence for the broker."""
    def __init__(self, kind, message, *, receipt=None, artifacts=None):
        super().__init__(message)
        self.kind = kind
        self.receipt = receipt or {}
        self.artifacts = artifacts or {}


@dataclass
class InferenceResult:
    response: dict
    receipt: dict
    artifacts: dict


def profile_config(profile):
    if profile not in PROFILES:
        raise InferenceError("configuration", f"Unknown official model profile: {profile!r}")
    return dict(PROFILES[profile])


def build_payload(request, profile, *, max_output_tokens=32768):
    """Build a credential-free request. This helper never contacts a provider."""
    config = profile_config(profile)
    if request.get("protocol_version") != 1 or not isinstance(request.get("request_id"), str):
        raise InferenceError("configuration", "Unsupported or malformed file-RPC request")
    if request.get("expected_model") != config["model"]:
        raise InferenceError("configuration", "Request model does not match the selected profile")
    effort = request.get("expected_reasoning_effort")
    if effort not in EFFORTS[config["provider"]]:
        raise InferenceError("configuration", f"Unsupported {config['provider']} effort: {effort!r}")
    token_limit = 65536 if config["provider"] == "google" else 128000
    if type(max_output_tokens) is not int or not 128 <= max_output_tokens <= token_limit:
        raise InferenceError("configuration", f"max_output_tokens must be an integer from 128 to {token_limit}")
    if not isinstance(request.get("response_schema"), dict):
        raise InferenceError("configuration", "Request has no controller response_schema")
    prompt = "Controller request (JSON):\n" + json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if config["provider"] == "google":
        endpoint = "https://generativelanguage.googleapis.com/v1beta/models/" + config["model"] + ":generateContent"
        payload = {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                   "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                   "generationConfig": {"maxOutputTokens": max_output_tokens,
                                        "thinkingConfig": {"thinkingLevel": effort},
                                        "responseMimeType": "application/json",
                                        "responseJsonSchema": ENVELOPE_SCHEMA}}
    else:
        endpoint = "https://api.anthropic.com/v1/messages"
        payload = {"model": config["model"], "max_tokens": max_output_tokens,
                   "system": SYSTEM_PROMPT, "messages": [{"role": "user", "content": prompt}],
                   "thinking": {"type": "adaptive"},
                   "output_config": {"effort": effort,
                                     "format": {"type": "json_schema", "schema": ENVELOPE_SCHEMA}}}
    return endpoint, payload


def _actual_model(provider, body, expected):
    actual = body.get("modelVersion") if provider == "google" else body.get("model")
    normalized = actual.removeprefix("models/") if isinstance(actual, str) else None
    if normalized != expected:
        raise InferenceError("model_mismatch", f"Provider returned unexpected model {actual!r}")
    return actual


def _decode_body(provider, body, request):
    if provider == "google" and body.get("promptFeedback", {}).get("blockReason"):
        raise InferenceError("refusal", "Gemini blocked the request")
    actual = _actual_model(provider, body, request["expected_model"])
    if provider == "google":
        candidates = body.get("candidates", [])
        if len(candidates) != 1:
            raise InferenceError("provider_protocol", "Expected one Gemini candidate")
        candidate = candidates[0]
        finish = candidate.get("finishReason")
        if finish == "MAX_TOKENS":
            raise InferenceError("truncated_output", "Gemini exhausted the output token budget")
        if finish != "STOP":
            raise InferenceError("refusal" if finish in {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"}
                                 else "malformed_output", f"Gemini finish reason: {finish!r}")
        parts = candidate.get("content", {}).get("parts", [])
        if not isinstance(parts, list) or any(not isinstance(part, dict) or
                (not part.get("thought") and set(part) - {"text", "thought", "thoughtSignature"}) for part in parts):
            raise InferenceError("malformed_output", "Gemini returned unsupported content")
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        usage = body.get("usageMetadata")
        provider_id = body.get("responseId")
    else:
        finish = body.get("stop_reason")
        if finish == "refusal":
            raise InferenceError("refusal", "Anthropic refused the request")
        if finish == "max_tokens":
            raise InferenceError("truncated_output", "Anthropic exhausted the output token budget")
        if finish != "end_turn":
            raise InferenceError("malformed_output", f"Anthropic stop reason: {finish!r}")
        blocks = body.get("content", [])
        if not isinstance(blocks, list) or any(not isinstance(block, dict) or block.get("type") not in
                                              {"text", "thinking", "redacted_thinking"} for block in blocks):
            raise InferenceError("malformed_output", "Anthropic returned unsupported content")
        text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
        usage = body.get("usage")
        provider_id = body.get("id")
    try:
        envelope = json.loads(text)
        _validate(envelope, ENVELOPE_SCHEMA)
        response = json.loads(envelope["plan_json"])
        _validate(response, request["response_schema"])
    except (ValueError, TypeError, ControllerError) as exc:
        raise InferenceError("malformed_output", f"Invalid model action JSON: {exc}") from None
    for response_key, request_key in (("request_id", "request_id"), ("model", "expected_model"),
                                       ("reasoning_effort", "expected_reasoning_effort")):
        if response.get(response_key) != request.get(request_key):
            raise InferenceError("binding_mismatch", f"Model output {response_key} does not match this request")
    return response, {"model_actual": actual, "provider_response_id": provider_id,
                      "finish_reason": finish, "usage": usage}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # Never forward credential headers to a redirect destination.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def infer(request, profile, *, timeout_s=180, max_attempts=3, max_output_tokens=32768,
          opener=None, sleep_fn=time.sleep, clock_fn=time.time):
    """Make an official paid inference call, with retries only for 429/5xx.

    A timeout is not retried: the remote generation may already have been billed.
    Invalid or refused completions are retained, never repaired by another call.
    ``opener`` is injectable for offline tests and accepts ``(Request, timeout=)``.
    """
    config = profile_config(profile)
    endpoint, payload = build_payload(request, profile, max_output_tokens=max_output_tokens)
    if not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise InferenceError("configuration", "timeout_s must be positive and finite")
    if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
        raise InferenceError("configuration", "max_attempts must be from 1 to 5")
    key = os.environ.get(config["api_key_env"], "").strip()
    if not key:
        raise InferenceError("missing_credentials", f"Set {config['api_key_env']} in the broker environment")
    secrets = tuple(filter(None, (os.environ.get(name) for name in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY"))))
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if config["provider"] == "google":
        headers["x-goog-api-key"] = key
    else:
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    started = clock_fn()
    expires = request.get("expires_at", started + timeout_s)
    if not isinstance(expires, (int, float)) or not math.isfinite(expires):
        raise InferenceError("configuration", "Request expires_at must be a finite timestamp")
    deadline = min(started + timeout_s, expires)
    artifacts = {"provider_request": redact(payload, secrets)}
    receipt = {"schema": RECEIPT_SCHEMA, "status": "started", "profile": profile,
               "provider": config["provider"], "endpoint": endpoint, "transport": "official_https_json",
               "request_id": request["request_id"], "model": config["model"],
               "reasoning_effort": request["expected_reasoning_effort"],
               "request_sha256": sha256(json_bytes(request)),
               "prompt_sha256": sha256(SYSTEM_PROMPT.encode()),
               "output_mode": "json_envelope_local_full_validation", "started_unix": started,
               "max_output_tokens": max_output_tokens, "timeout_s": timeout_s,
               "max_attempts": max_attempts, "attempts": []}
    transport = opener or urllib.request.build_opener(_NoRedirect()).open
    try:
        for index in range(max_attempts):
            remaining = deadline - clock_fn()
            if remaining <= 0:
                raise InferenceError("timeout", "Inference deadline expired")
            http_request = urllib.request.Request(endpoint, data=json_bytes(payload), headers=headers, method="POST")
            attempt = {"attempt": index + 1, "started_unix": clock_fn()}
            receipt["attempts"].append(attempt)
            retry_after = None
            try:
                with transport(http_request, timeout=remaining) as result:
                    raw = result.read(MAX_HTTP_BYTES + 1)
                    status = result.status
                    attempt["http_status"] = status
                    attempt["provider_request_id"] = result.headers.get("request-id") or result.headers.get("x-request-id")
                    if status != 200:
                        raise InferenceError("http_error", f"Unexpected provider HTTP status {status}")
                if len(raw) > MAX_HTTP_BYTES:
                    attempt["wire_response_sha256"] = sha256(raw)
                    artifacts[f"provider_response_{index + 1:02d}"] = redact(
                        {"unparsed_text": raw[:MAX_HTTP_BYTES].decode("utf-8", "replace"),
                         "truncated_by_broker": True}, secrets)
                    raise InferenceError("provider_protocol", "Provider response exceeds 8 MB")
                attempt["wire_response_sha256"] = sha256(raw)
                try:
                    body = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    artifacts[f"provider_response_{index + 1:02d}"] = redact({"unparsed_text": raw.decode("utf-8", "replace")}, secrets)
                    raise InferenceError("provider_protocol", "Provider returned invalid JSON") from None
                artifacts[f"provider_response_{index + 1:02d}"] = redact(body, secrets)
                if not isinstance(body, dict):
                    raise InferenceError("provider_protocol", "Provider response must be an object")
                receipt.update(model_actual=body.get("modelVersion") if config["provider"] == "google" else body.get("model"),
                               provider_response_id=body.get("responseId") if config["provider"] == "google" else body.get("id"),
                               finish_reason=(body.get("candidates") or [{}])[0].get("finishReason")
                               if config["provider"] == "google" else body.get("stop_reason"),
                               usage=body.get("usageMetadata") if config["provider"] == "google" else body.get("usage"))
                if clock_fn() > deadline:
                    raise InferenceError("timeout", "Provider response arrived after the inference deadline")
                response, details = _decode_body(config["provider"], body, request)
                response = redact(response, secrets)
                _validate(response, request["response_schema"])
                receipt.update(details, status="ok", finished_unix=clock_fn(),
                               response_sha256=sha256(json_bytes(response)))
                return InferenceResult(response, redact(receipt, secrets), artifacts)
            except urllib.error.HTTPError as exc:
                raw = exc.read(MAX_HTTP_BYTES + 1)
                attempt.update(http_status=exc.code, wire_response_sha256=sha256(raw))
                artifacts[f"provider_response_{index + 1:02d}"] = redact(
                    {"http_status": exc.code, "body": raw[:MAX_HTTP_BYTES].decode("utf-8", "replace")}, secrets)
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if exc.code != 429 and not 500 <= exc.code <= 599:
                    raise InferenceError("http_error", f"Provider HTTP {exc.code}; inspect sanitized response artifact") from None
                if index + 1 == max_attempts:
                    raise InferenceError("rate_limit" if exc.code == 429 else "provider_unavailable",
                                         f"Provider HTTP {exc.code} after {max_attempts} attempts") from None
            except (TimeoutError, socket.timeout):
                raise InferenceError("timeout", "Provider request timed out; no automatic retry") from None
            except urllib.error.URLError as exc:
                kind = "timeout" if isinstance(exc.reason, (TimeoutError, socket.timeout)) else "network_error"
                raise InferenceError(kind, "Provider connection failed; no automatic retry") from None
            delay = min(2 ** index, 16)
            if retry_after:
                try:
                    delay = max(delay, min(max(float(retry_after), 0), 60))
                except ValueError:
                    pass
            if deadline - clock_fn() <= delay:
                raise InferenceError("timeout", "Insufficient deadline remaining for provider retry")
            attempt["retry_delay_s"] = delay
            sleep_fn(delay)
    except InferenceError as exc:
        receipt.update(status="error", kind="policy" if exc.kind in POLICY_ERRORS else "infrastructure",
                       error_kind=exc.kind, error=redact(str(exc), secrets), finished_unix=clock_fn())
        exc.receipt = redact(receipt, secrets)
        exc.artifacts = artifacts
        exc.args = (redact(str(exc), secrets),)
        raise
    except (TypeError, KeyError, AttributeError, IndexError, UnicodeError, ControllerError) as exc:
        error = InferenceError("provider_protocol", "Malformed provider response (" + type(exc).__name__ + ")")
        receipt.update(status="error", kind="infrastructure", error_kind=error.kind, error=str(error), finished_unix=clock_fn())
        error.receipt, error.artifacts = redact(receipt, secrets), artifacts
        raise error from None


def broker_request(request_path, response_path, profile, **kwargs):
    """Publish evidence before the matching response, with request/file hashes."""
    request_path, response_path = Path(request_path), Path(response_path)
    if response_path.exists() or response_path.with_suffix(".broker-error.json").exists():
        raise InferenceError("already_processed", "Refusing to overwrite an existing broker result")
    request = {}
    request_raw = b""
    try:
        request_raw = request_path.read_bytes()
        parsed = json.loads(request_raw)
        if not isinstance(parsed, dict):
            raise InferenceError("configuration", "File-RPC request must be an object")
        request = parsed
        result = infer(request, profile, **kwargs)
    except (InferenceError, OSError, ValueError) as exc:
        if not isinstance(exc, InferenceError):
            exc = InferenceError("invalid_request", f"Cannot read file-RPC request ({type(exc).__name__})")
        receipt = dict(exc.receipt)
        # A failure before infer() creates transport evidence is a preflight
        # receipt, never an attested API call. Reporters can retain the error
        # while excluding this distinct schema from their inference-call scan.
        receipt.update(schema=RECEIPT_SCHEMA if exc.receipt else "persona_robot_bench.official_model_preflight/1",
                       status="error", request_id=request.get("request_id"),
                       model=request.get("expected_model"), reasoning_effort=request.get("expected_reasoning_effort"),
                       request_file=_receipt_reference(request_path, response_path), request_file_sha256=sha256(request_raw),
                       receipt_file=_receipt_reference(response_path.with_suffix(".receipt.json"), response_path),
                       response_file=_receipt_reference(response_path, response_path),
                       kind="policy" if exc.kind in POLICY_ERRORS else "infrastructure",
                       error_kind=exc.kind, error=str(exc))
        _publish_artifacts(response_path, receipt, exc.artifacts)
        atomic_json(response_path.with_suffix(".receipt.json"), receipt)
        atomic_json(response_path.with_suffix(".broker-error.json"),
                    {"request_id": request.get("request_id"), "kind": receipt["kind"], "error_kind": exc.kind,
                     "receipt_file": receipt["receipt_file"], "error": str(exc)})
        raise exc
    result.receipt["request_file_sha256"] = sha256(request_raw)
    result.receipt.update(request_file=_receipt_reference(request_path, response_path),
                          response_file=_receipt_reference(response_path, response_path),
                          receipt_file=_receipt_reference(response_path.with_suffix(".receipt.json"), response_path))
    _publish_artifacts(response_path, result.receipt, result.artifacts)
    # external_controller.atomic_json uses ASCII escaping; hash the actual bytes
    # it will publish rather than the provider's JSON or a canonicalized variant.
    response_bytes = (json.dumps(result.response, allow_nan=False, sort_keys=True) + "\n").encode()
    result.receipt["response_sha256"] = sha256(response_bytes)
    atomic_json(response_path.with_suffix(".receipt.json"), result.receipt)
    atomic_json(response_path, result.response)
    return result


def _receipt_reference(path, response_path):
    """Bind paths relative to the receipt so copied evidence remains verifiable."""
    return Path(os.path.relpath(Path(path).resolve(), response_path.parent.resolve())).as_posix()


def _publish_artifacts(response_path, receipt, artifacts):
    directory = response_path.parent / (response_path.stem + ".inference")
    receipt["artifacts"] = {}
    for name, value in artifacts.items():
        path = directory / (name + ".json")
        atomic_json(path, value)
        receipt["artifacts"][name] = {"path": _receipt_reference(path, response_path),
                                      "sha256": sha256(path.read_bytes())}

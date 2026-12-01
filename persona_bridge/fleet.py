"""Model-fleet adapter: every benchmark model through the agent gateway.

One OpenAI-compatible ``POST /v1/chat/completions`` transport for the whole
fleet. There is no vendor SDK and no per-model client code: a model is a
registry entry (canonical benchmark name -> ordered gateway ids). The client
walks that chain, records which id actually answered, and never substitutes a
different model silently -- an unavailable model is reported as unavailable.

Gateway base URL and key come from the environment only:

* ``PRB_GATEWAY_BASE_URL`` (default ``http://127.0.0.1:8320/v1``)
* ``PRB_GATEWAY_API_KEY``, else ``AGENT_GATEWAY_API_KEY``, else the key file at
  ``PRB_GATEWAY_KEY_FILE`` (default ``~/.config/agent-gateway/agents-private.key``)

The key never enters a request body, a saved artifact or an error message.
See the config repo ``skills/agent-gateway`` for classes, privacy and keys.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
import time
from urllib import error, parse, request


DEFAULT_BASE_URL = "http://127.0.0.1:8320/v1"
BASE_URL_ENV = "PRB_GATEWAY_BASE_URL"
KEY_ENVS = ("PRB_GATEWAY_API_KEY", "AGENT_GATEWAY_API_KEY")
KEY_FILE_ENV = "PRB_GATEWAY_KEY_FILE"
DEFAULT_KEY_FILE = "~/.config/agent-gateway/agents-private.key"


class FleetError(ValueError):
    """Gateway transport, availability or response-contract failure."""


@dataclass(frozen=True)
class ModelSpec:
    """One benchmark-visible model name and the gateway ids that may serve it."""

    name: str
    candidates: tuple[str, ...]
    gateway_class: str
    kind: str
    note: str = ""


# Benchmark names first, then the ids the gateway serves today. A canonical
# name keeps the bench stable while the fleet moves; ``candidates`` is the
# ordered resolution chain and every attempt is recorded in the result.
REGISTRY = {
    spec.name: spec for spec in (
        ModelSpec("gpt-6.2-sol",
                  ("gpt-6.2-sol", "vexcloud/gpt-6.2-sol"), "pro-zdr", "fleet",
                  "Newest GPT id in the fleet roster (owner 2026-11-21)."),
        ModelSpec("gpt-6.2-astra",
                  ("gpt-6.2-astra", "vexcloud/gpt-6.2-astra"), "pro-zdr", "fleet",
                  "Planning/arbitration GPT id; the visual demo still uses the legacy "
                  "Responses-API path (see docs/model_fleet.md)."),
        ModelSpec("claude-opus-5-5",
                  ("claude-opus-5-5", "vexcloud/claude-opus-5-5"), "pro-zdr", "fleet",
                  "Strongest Claude id on the VexCloud pool."),
        ModelSpec("zai/glm-5.3",
                  ("zai/glm-5.3",), "pro-zdr", "baseline",
                  "Served member of the pro-zdr class; the class default today."),
        ModelSpec("zai/glm-5.3-flash",
                  ("zai/glm-5.3-flash",), "flash-zdr", "baseline",
                  "Served member of the flash-zdr class."),
        ModelSpec("opencode-go/deepseek-v4.1-flash",
                  ("opencode-go/deepseek-v4.1-flash",), "flash-zdr", "baseline",
                  "Overflow member; paid Go quota."),
    )
}

DEFAULT_MODELS = ("gpt-6.2-sol", "gpt-6.2-astra", "claude-opus-5-5",
                  "zai/glm-5.3", "zai/glm-5.3-flash")


def model_spec(name):
    try:
        return REGISTRY[name]
    except KeyError:
        raise FleetError(f"Unknown benchmark model {name!r}; registered: "
                         + ", ".join(sorted(REGISTRY))) from None


def _normalize_base_url(base_url):
    parsed = parse.urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise FleetError("Gateway base URL must be an absolute http(s) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise FleetError("Gateway base URL must not carry credentials, query or fragment")
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    return parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def resolve_api_key():
    for name in KEY_ENVS:
        value = os.environ.get(name)
        if value:
            return value.strip()
    path = Path(os.environ.get(KEY_FILE_ENV, DEFAULT_KEY_FILE)).expanduser()
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        value = ""
    if not value:
        raise FleetError("No gateway key: set " + " or ".join(KEY_ENVS)
                         + " or write the team key file " + str(path))
    return value


@dataclass(frozen=True)
class ChatResult:
    model: str
    served_model: str
    text: str
    latency_s: float
    usage: dict
    attempts: tuple
    request_sha256: str
    candidate: str
    finish_reason: str = ""


def build_request_body(model_id, messages, *, max_tokens=512, temperature=0.0, seed=20261123):
    """Deterministic request bytes: sorted keys, fixed separators."""
    if not isinstance(messages, list) or not messages:
        raise FleetError("messages must be a nonempty list")
    body = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "stream": False,
    }
    return json.dumps(body, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def parse_chat_response(raw) -> tuple[str, str, dict, str]:
    """Validate one OpenAI-compatible response.

    Returns (text, served model, usage, finish reason).
    """
    try:
        data = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise FleetError("Gateway returned malformed JSON") from exc
    if not isinstance(data, dict):
        raise FleetError("Gateway response must be a JSON object")
    if data.get("error"):
        raise FleetError("Gateway response carries an error object")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise FleetError("Gateway response has no choices")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    if not isinstance(message, dict):
        raise FleetError("Gateway response choice has no message")
    content = message.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise FleetError("Gateway message content is not text")
    usage_raw = data.get("usage")
    usage = usage_raw if isinstance(usage_raw, dict) else {}
    return content, str(data.get("model") or ""), usage, str(first.get("finish_reason") or "")


class GatewayClient:
    """OpenAI-compatible chat client for the agent gateway."""

    def __init__(self, *, base_url=None, api_key=None, timeout_s=120.0,
                 max_retries=1, max_tokens=512, seed=20261123):
        self.base_url = _normalize_base_url(
            base_url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL)
        self._endpoint = self.base_url + "/chat/completions"
        self._api_key = (api_key or "").strip() or None
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise FleetError("timeout_s must be a positive number")
        if type(max_retries) is not int or not 0 <= max_retries <= 3:
            raise FleetError("max_retries must be an integer in 0..3")
        if type(max_tokens) is not int or max_tokens < 16:
            raise FleetError("max_tokens must be an integer of at least 16")
        self.timeout_s = float(timeout_s)
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.seed = seed

    def _key(self):
        if self._api_key is None:
            self._api_key = resolve_api_key()
        return self._api_key

    def chat(self, model, messages, *, max_tokens=None, temperature=0.0):
        """Call one benchmark model through its candidate chain.

        ``model`` is a registry name. Every candidate attempt is recorded. Raises
        FleetError only when every candidate failed; the message lists statuses
        and never the key or request headers.
        """
        spec = model_spec(model)
        tokens = max_tokens or self.max_tokens
        attempts = []
        for candidate in spec.candidates:
            body = self.build_body(candidate, messages, max_tokens=tokens, temperature=temperature)
            started = time.monotonic()
            try:
                raw, headers = self._post(body)
            except error.HTTPError as exc:
                detail = _error_detail(exc)
                attempts.append({"candidate": candidate, "status": exc.code,
                                 "error": detail, "latency_s": round(time.monotonic() - started, 3)})
                exc.close()
                continue
            except (error.URLError, TimeoutError) as exc:
                attempts.append({"candidate": candidate, "status": None,
                                 "error": type(exc).__name__,
                                 "latency_s": round(time.monotonic() - started, 3)})
                continue
            elapsed = time.monotonic() - started
            try:
                text, served, usage, finish_reason = parse_chat_response(raw)
            except FleetError as exc:
                attempts.append({"candidate": candidate, "status": 200,
                                 "error": str(exc), "latency_s": round(elapsed, 3)})
                continue
            attempts.append({"candidate": candidate, "status": 200, "error": "",
                             "latency_s": round(elapsed, 3)})
            return ChatResult(
                model=spec.name,
                served_model=served or headers.get("X-Agent-Next-Served-Model", "") or candidate,
                text=text,
                latency_s=elapsed,
                usage={k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                       if isinstance(usage.get(k), int)},
                attempts=tuple(attempts),
                request_sha256=hashlib.sha256(body).hexdigest(),
                candidate=candidate,
                finish_reason=finish_reason,
            )
        summary = "; ".join(
            f"{a['candidate']} -> {a['status'] or 'network'} {a['error']}".strip()
            for a in attempts)
        raise FleetError(f"Model {spec.name!r} is not reachable through the gateway: {summary}")

    def build_body(self, candidate, messages, *, max_tokens, temperature):
        return build_request_body(candidate, messages, max_tokens=max_tokens,
                                  temperature=temperature, seed=self.seed)

    def _post(self, body):
        outgoing = request.Request(self._endpoint, data=body, method="POST", headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self._key(),
            "X-Worker-Id": "persona-robot-bench/model-fleet",
        })
        last: error.HTTPError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with request.urlopen(outgoing, timeout=self.timeout_s) as incoming:
                    return incoming.read(), dict(incoming.headers)
            except error.HTTPError as exc:
                last = exc
                if exc.code != 429 and not 500 <= exc.code <= 599:
                    raise
                if attempt >= self.max_retries:
                    raise
                retry_after = exc.headers.get("Retry-After", "")
                exc.close()
                try:
                    delay = max(1.0, min(20.0, float(retry_after)))
                except ValueError:
                    delay = 2.0 ** attempt
                time.sleep(delay)
        raise FleetError("Gateway request failed: " + (str(last) if last else "no attempt"))


def _error_detail(exc):
    """Short provider text for the receipt; never headers or credentials."""
    try:
        raw = exc.read()
    except Exception:  # pragma: no cover - body already consumed
        return ""
    try:
        data = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError):
        return raw[:160].decode("utf-8", "replace")
    payload = data.get("error") if isinstance(data, dict) else None
    if isinstance(payload, dict):
        message = payload.get("message") or payload.get("code") or ""
        return str(message)[:200]
    return str(data)[:200]

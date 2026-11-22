"""Select the real planner transport without putting credentials in artifacts."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import urlsplit
from scripts.v2d_model_config import DEEPSEEK, DEEPSEEK_PROTOCOL, validate_identity

# Default actors by transport; API can also select the validated DeepSeek adapter.
# claude_code uses the operator's own Claude Code subscription login.
ACTORS = {"codex": ("gpt-6-astra", "medium"), "api": ("gpt-6-astra", "medium"),
          "claude_code": ("claude-opus-5-5", "medium")}


def claude_code_login(executable):
    """Login state only; the account e-mail and organisation are never read into a record."""
    env = {key: value for key, value in os.environ.items() if not key.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_"))}
    status = subprocess.run([executable, "auth", "status"], capture_output=True, text=True, env=env, timeout=120)
    try:
        value = json.loads(status.stdout)
    except ValueError:
        raise ValueError("Claude Code login status is unreadable") from None
    if status.returncode != 0 or value.get("loggedIn") is not True:
        raise ValueError("Claude Code is not logged in")
    if value.get("authMethod") != "claude.ai" or value.get("apiProvider") != "firstParty":
        raise ValueError("The claude_code transport uses the operator's own Claude subscription login")

GEMINI_MODEL = "gemini-robotics-er-2-preview"
GEMINI_CONTACT_CLIPS = frozenset((177, 196))


def settings(args, *, require_credentials=False):
    backend = getattr(args, "backend", "codex")
    if backend not in ACTORS:
        raise ValueError("V2D requires backend codex, api or claude_code")
    if backend == "claude_code":
        if (args.model, args.reasoning_effort) != ACTORS["claude_code"]:
            raise ValueError("The claude_code transport runs claude-opus-5-5 / medium only")
    else:
        validate_identity(args.model, args.reasoning_effort, backend, v2d=True)
    deepseek = args.model == DEEPSEEK
    key_env = getattr(args, "api_key_env", None) or os.environ.get("PRB_ASTRA_API_KEY_ENV", "DEEPSEEK_API_KEY" if deepseek else "OPENAI_API_KEY")
    url_env = getattr(args, "api_base_url_env", None) or os.environ.get("PRB_ASTRA_API_BASE_URL_ENV", "DEEPSEEK_BASE_URL" if deepseek else "OPENAI_BASE_URL")
    for name in (key_env, url_env):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("API configuration selectors must be environment variable names")
    if backend == "api":
        url = os.environ.get(url_env, "https://api.deepseek.com" if deepseek else "https://api.openai.com/v1")
        try:
            parsed = urlsplit(url)
            valid = (parsed.scheme == "https" and bool(parsed.hostname) and parsed.username is None
                     and parsed.password is None and not parsed.query and not parsed.fragment
                     and not any(c.isspace() for c in url))
            _ = parsed.port
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("API base URL must be HTTPS without credentials, query, fragment or whitespace")
        if require_credentials and not os.environ.get(key_env, "").strip():
            raise ValueError("API credentials unavailable: set environment variable " + key_env)
    config = dict(backend=backend, model=args.model, reasoning_effort=args.reasoning_effort,
                  api_key_env=key_env if backend == "api" else None,
                  api_base_url_env=url_env if backend == "api" else None)
    if backend == "claude_code":
        found = shutil.which(os.environ.get("PRB_CLAUDE_BIN", "claude"))
        if found is None:
            raise ValueError("Claude Code CLI not found: set PRB_CLAUDE_BIN or put claude on PATH")
        config["claude_executable"] = str(Path(found).absolute())
        if require_credentials:
            claude_code_login(config["claude_executable"])
    if backend == "codex":
        retries = int(os.environ.get("PRB_CODEX_IDENTITY_RETRIES", "0"))
        if retries not in (0, 1):
            raise ValueError("Codex identity retries must be 0 or 1")
        config["max_identity_retries"] = retries
    if backend == "api":
        protocol = DEEPSEEK_PROTOCOL if deepseek else os.environ.get("PRB_ASTRA_API_PROTOCOL", "responses")
        if protocol not in ((DEEPSEEK_PROTOCOL,) if deepseek else ("responses", "chat_completions")):
            raise ValueError("Unsupported planner API protocol")
        config["api_protocol"] = protocol
        if protocol in ("chat_completions", DEEPSEEK_PROTOCOL):
            if protocol == DEEPSEEK_PROTOCOL:
                from scripts.astra_provider import completion_limit
                maximum = completion_limit(protocol)
            else:
                try:
                    maximum = int(os.environ.get("PRB_ASTRA_API_MAX_COMPLETION_TOKENS", "4096"))
                except ValueError:
                    raise ValueError("API completion-token cap must be a positive integer") from None
                if not 32 <= maximum <= 32768:
                    raise ValueError("API completion-token cap must be between 32 and 32768")
            config["max_completion_tokens"] = maximum
            config["reasoning_attestation"] = f"Requested {args.reasoning_effort}; served effort is only known if returned by provider"
    return config


@contextmanager
def environment(args):
    """The CLI runs sequentially; scope backend selection to this one dispatch.

    Native child launchers inherit the transport choice. The API secret itself
    already lives in the caller environment and is never copied to a record.
    """
    config = settings(args)
    values = {"PRB_ASTRA_BACKEND": config["backend"],
              "PRB_V2D_MODEL": config["model"],
              "PRB_V2D_REASONING_EFFORT": config["reasoning_effort"]}
    if config["backend"] == "claude_code":
        values["PRB_CLAUDE_BIN"] = config["claude_executable"]
    if config["backend"] == "api":
        values.update(PRB_ASTRA_API_KEY_ENV=config["api_key_env"],
                      PRB_ASTRA_API_BASE_URL_ENV=config["api_base_url_env"],
                      PRB_ASTRA_API_PROTOCOL=config["api_protocol"])
    for attribute, name in (("runtime_root", "PRB_RUNTIME_ROOT"), ("staging_root", "PRB_DATA_ROOT")):
        if getattr(args, attribute, None) is not None:
            values[name] = str(getattr(args, attribute))
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def broker_arguments(args):
    config = settings(args)
    result = ["--backend", config["backend"]]
    if config["backend"] == "codex":
        result += ["--identity-retries", str(config["max_identity_retries"])]
    if config["backend"] == "api":
        result += ["--api-key-env", config["api_key_env"], "--api-base-url-env", config["api_base_url_env"]]
    if config["backend"] == "claude_code":
        result += ["--claude", config["claude_executable"]]
    return result

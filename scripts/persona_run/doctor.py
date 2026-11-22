#!/usr/bin/env python3
"""Read-only preflight for the unified persona run; never starts a model or Isaac.

A successful preflight establishes local prerequisites only. Per-clip preparation
still validates source identity, scene packages, contracts and required assets.
Authentication output is inspected in memory and is never printed or persisted.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def probe(command, *, env=None, timeout=30):
    """Keep raw tool output private; callers extract only approved fields."""
    try:
        result = subprocess.run(list(map(str, command)), env=env, cwd=ROOT,
            capture_output=True, text=True, timeout=timeout, check=False)
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return None, "", "TIMEOUT"
    except OSError:
        return None, "", "UNAVAILABLE"


def check(name, status, reason, **details):
    return dict(name=name, status=status, reason=reason, **details)


def tool(name, environ):
    return shutil.which(name, path=environ.get("PATH"))


def module_discovery(runtime, root, environ, *, require_isaac=True):
    names = ("numpy", "scipy", "isaacsim")
    code = ("import importlib.util,json,sys; "
            "print(json.dumps({'python_version':list(sys.version_info[:3]),"
            "'modules':{n:importlib.util.find_spec(n) is not None "
            "for n in ('numpy','scipy','isaacsim')}}))")
    rc, stdout, _ = probe([runtime.python, "-c", code],
                         env=runtime.environment(root, environ=environ))
    try:
        result = json.loads(stdout) if rc == 0 else {}
    except (ValueError, TypeError):
        result = {}
    modules, version = result.get("modules", {}), result.get("python_version", [])
    if (set(modules) != set(names) or any(type(modules[n]) is not bool for n in names)
            or len(version) != 3 or any(type(x) is not int for x in version)):
        return check("runtime_modules", "FAIL", "Runtime interpreter could not complete module discovery; no simulator was started")
    # Discovery of a top-level spec does not import or initialize Isaac Sim.
    required = names if require_isaac else ("numpy", "scipy")
    return check("runtime_modules", "PASS" if all(modules[n] for n in required) and version >= [3, 10, 0] else "FAIL",
                 "Module discovery only; Isaac loading and assets remain untested", modules=modules,
                 required_modules=list(required), python_version=".".join(map(str, version)))


def launcher_modules(runtime, discovered):
    """The CLI also imports numerical packages before spawning its runtime."""
    modules = {}
    for name in ("numpy", "scipy"):
        try:
            modules[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            modules[name] = False
    worker = discovered.get("modules", {})
    mismatch = [name for name in modules if type(worker.get(name)) is bool and worker[name] != modules[name]]
    missing = [name for name, present in modules.items() if not present]
    return check("launcher_modules", "WARN" if missing or mismatch else "PASS",
        "The CLI imports numpy/scipy before its runtime worker; select PRB_RUN_PYTHON with these packages" if missing or mismatch else
        "Launcher numerical modules are discoverable; runtime readiness is checked separately",
        launcher_python=sys.executable, runtime_python=str(getattr(runtime, "python", sys.executable)),
        modules=modules, differs_from_runtime=mismatch)


def gpu_check(runtime, root, environ):
    binary = tool("nvidia-smi", environ)
    if not binary:
        return check("nvidia_gpu", "FAIL", "nvidia-smi is unavailable")
    command = ([runtime.wrapper] if runtime.wrapper else []) + [binary,
        "--query-gpu=index,name,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"]
    rc, stdout, _ = probe(command, env=runtime.environment(root, environ=environ))
    devices = []
    if rc == 0:
        try:
            for row in csv.reader(stdout.splitlines()):
                if len(row) != 5:
                    raise ValueError("Unexpected GPU schema")
                index, name, driver, total, free = (v.strip() for v in row)
                if not re.fullmatch(r"[0-9.]+", driver) or len(name) > 160:
                    raise ValueError("Unexpected driver/device metadata")
                devices.append(dict(index=int(index), name=name, driver=driver,
                                    memory_total_mib=int(total), memory_free_mib=int(free)))
        except (ValueError, TypeError):
            devices = []
    if not devices:
        return check("nvidia_gpu", "FAIL", "NVIDIA query failed; check the existing runtime/driver wrapper", exit_code=rc)
    return check("nvidia_gpu", "PASS", "Device query only; no simulator allocation or compatibility test", devices=devices)


def codex_check(args, environ):
    binary = str(args.codex_binary) if args.codex_binary else tool("codex", environ)
    if not binary:
        return check("codex_login", "FAIL", "Codex CLI is unavailable; install/configure the existing authenticated runner")
    rc, stdout, stderr = probe([binary, "login", "status"], env=environ)
    # Some CLI versions write status to stderr and may include credential text.
    # Only classify the authentication mode; never return that output.
    text = (stdout + "\n" + stderr).lower()
    if rc != 0:
        return check("codex_login", "FAIL", "Codex login status is unavailable or not authenticated; run codex login", exit_code=rc)
    if "api key" in text or "api_key" in text:
        return check("codex_login", "FAIL", "API-key login detected; this workflow expects the authenticated included-plan Codex account", authentication_mode="api_key")
    if not re.search(r"(?m)^logged in using chatgpt\b", text):
        return check("codex_login", "FAIL", "Could not verify the expected ChatGPT account login; inspect codex login status locally", authentication_mode="unverified")
    return check("codex_login", "PASS", "ChatGPT account login detected; model availability and quota have not been tested", authentication_mode="chatgpt")


def api_check(args, environ):
    """Inspect configuration in memory without a request or credential output."""
    key_name = (getattr(args, "api_key_env", None)
                or environ.get("PRB_ASTRA_API_KEY_ENV", "OPENAI_API_KEY"))
    base_name = (getattr(args, "api_base_url_env", None)
                 or environ.get("PRB_ASTRA_API_BASE_URL_ENV", "OPENAI_BASE_URL"))
    # Invalid selectors may themselves contain pasted credentials. Never echo
    # them, nor any endpoint value (even for a malformed URL).
    if any(not isinstance(name, str) or len(name) > 128
           or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
           for name in (key_name, base_name)):
        return check("api_configuration", "FAIL", "API environment selectors must be valid environment variable names")
    details = dict(api_key_env=key_name, api_base_url_env=base_name)
    base_url = environ.get(base_name, "https://api.openai.com/v1")
    try:
        parsed = urlsplit(base_url)
        endpoint_valid = (isinstance(base_url, str) and bool(base_url)
            and not any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in base_url)
            and parsed.scheme == "https" and bool(parsed.hostname)
            and not parsed.username and not parsed.password
            and "@" not in parsed.netloc and not parsed.query and not parsed.fragment
            and "?" not in base_url and "#" not in base_url
            and (parsed.port is None or parsed.port > 0))
    except (ValueError, TypeError, AttributeError):
        endpoint_valid = False
    present = isinstance(environ.get(key_name), str) and bool(environ[key_name].strip())
    if not endpoint_valid:
        return check("api_configuration", "FAIL",
            "API base URL must be HTTPS with a host and without credentials, query, fragment or whitespace",
            endpoint_valid=False, credential_present=present, **details)
    return check("api_configuration", "PASS" if present else "FAIL",
        "Credential presence and HTTPS configuration only; authentication, model access and quota have not been tested" if present else
        "API credential is absent; export the configured key environment variable before live execution",
        endpoint_valid=True, credential_present=present, **details)


def source_checks(args, root, environ):
    checks = []
    index = root / "motion_player/index.json"
    try:
        rows = json.loads(index.read_text())["samples"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("Empty source index")
        datasets = sorted({r["dataset"] for r in rows})
        missing = [d for d in datasets if not (root / "manifests" / (d + ".json")).is_file()]
        checks.append(check("source_catalogs", "FAIL" if missing else "PASS",
            "Catalog presence only; individual motion/video files are validated by per-clip preparation",
            indexed_samples=len(rows), datasets=datasets, missing_manifests=missing))
    except (OSError, ValueError, TypeError, KeyError):
        datasets = []
        checks.append(check("source_catalogs", "FAIL", "Missing or invalid motion_player/index.json source catalog"))
    if args.profile_handoff:
        try:
            public = json.loads(Path(args.profile_handoff).read_text())
            present = public.get("schema_version") == "persona_bridge.v2d_handoff.v1"
        except (OSError, ValueError, TypeError):
            present = False
        checks.append(check("source_context", "PASS" if present else "FAIL",
            "Provided handoff is readable; clip/user binding still requires per-clip preparation" if present else "Missing or invalid public profile handoff"))
    else:
        source = Path(args.staging_root or environ.get("PRB_DATA_ROOT", root)).expanduser().resolve()
        enrich = source / "data/enrichment100"
        present = enrich.is_dir() and any(enrich.glob("*.json"))
        checks.append(check("source_context", "PASS" if present else "FAIL",
            "Source enrichment directory exists; this is not a check of all dataset assets" if present else
            "Set PRB_DATA_ROOT/--staging-root to a root containing data/enrichment100, or provide --profile-handoff",
            source_root=str(source)))
        if present:
            absent = [d for d in datasets if not (enrich / (d + ".json")).is_file()]
            if absent:
                checks.append(check("enrichment_coverage", "WARN", "Some datasets need enrichment before their clips can be prepared", missing_datasets=absent))
    return checks


def inspect(args, *, root=ROOT, environ=None):
    root = Path(root).resolve()
    environ = dict(os.environ if environ is None else environ)
    if args.runtime_root:
        environ["PRB_RUNTIME_ROOT"] = str(args.runtime_root)
    checks = [check("python", "PASS" if sys.version_info >= (3, 10) else "FAIL",
                    "Doctor and unified CLI require Python 3.10 or later", version=".".join(map(str, sys.version_info[:3]))),
              check("entrypoint", "PASS" if (root / "persona_bridge/run.py").is_file() else "FAIL",
                    "Unified persona entrypoint presence", path=str(root / "persona_bridge/run.py"))]
    runtime_record = None
    if args.subtask == "v2d":
        if args.backend not in ("codex", "api"):
            checks.append(check("backend", "FAIL", "V2D execution requires the codex or api backend; rules is synthetic-only"))
        checks.extend(source_checks(args, root, environ))
        try:
            from scripts.components_runtime import resolve_runtime
            runtime = resolve_runtime(root, environ=environ)
            runtime_record = runtime.record()
            checks.append(check("runtime_paths", "PASS", "Configured runtime paths resolved; no installation was changed"))
            discovered = module_discovery(runtime, root, environ, require_isaac=not args.prepare_only)
            checks.append(discovered)
            if args.prepare_only and discovered.get("modules", {}).get("isaacsim") is False:
                checks.append(check("future_isaac_execution", "WARN",
                    "Isaac Sim is absent; CPU preparation is allowed, but install/configure it before live execution"))
            checks.append(launcher_modules(runtime, discovered))
            if not args.prepare_only:
                checks.append(gpu_check(runtime, root, environ))
        except (OSError, ValueError, ImportError) as exc:
            checks.append(check("runtime_paths", "FAIL", "Runtime configuration is invalid; check PRB_RUNTIME_ROOT/PRB_ISAAC_PYTHON and optional wrapper/deps paths", error_type=type(exc).__name__))
    else:
        source = root / "shared_desk"
        alternate = root / "tasks/shared_desk"
        layout = alternate if (alternate / "config/task.json").is_file() else source
        required = [layout / name for name in ("config/task.json", "config/personas.json", "task_logic.py")]
        required += [root / "examples/persona_bridge/shared_desk_memory" / name
                     for name in ("public/mira.json", "private/contracts.json")]
        missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
        checks.append(check("default_task100_mapping", "FAIL" if missing else "PASS",
            "Default Task 1 mapping source presence; an explicit robot policy needs separate runtime preparation", missing_files=missing))
    if args.prepare_only:
        checks.append(check("model_authentication", "SKIP", "Preparation does not call a model or require authentication"))
        checks.append(check("gpu_and_render", "SKIP", "Preparation does not start Isaac or render a video"))
    else:
        if args.backend == "codex":
            checks.append(codex_check(args, environ))
        elif args.backend == "api":
            checks.append(api_check(args, environ))
        if args.subtask == "v2d" and args.render:
            for name in ("ffmpeg", "ffprobe"):
                binary = tool(name, environ)
                rc, _, _ = probe([binary, "-version"], env=environ) if binary else (None, "", "")
                checks.append(check(name, "PASS" if rc == 0 else "FAIL", name + " executable check; replay still requires per-clip validation"))
    passed = all(c["status"] != "FAIL" for c in checks)
    return dict(schema_version="persona_run.preflight.v1", status="PASS" if passed else "BLOCKED",
        readiness=("CPU_PREPARATION_READY" if args.prepare_only else "PREFLIGHT_PASSED_NOT_EXECUTED") if passed else "NOT_READY",
        subtask=args.subtask, backend=args.backend, prepare_only=args.prepare_only, checks=checks,
        runtime=runtime_record, model_calls=0, simulator_calls=0, valid_executions=0,
        scope="Environment prerequisites only. No scene load, physics, model inference, asset closure, task success or persona success was validated.")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subtask", choices=("task100", "v2d"), default="v2d")
    p.add_argument("--backend", choices=("codex", "api", "rules"), default="codex")
    p.add_argument("--api-key-env", help="API key environment variable name; defaults to PRB_ASTRA_API_KEY_ENV or OPENAI_API_KEY")
    p.add_argument("--api-base-url-env", help="API base URL environment variable name; defaults to PRB_ASTRA_API_BASE_URL_ENV or OPENAI_BASE_URL")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--render", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--runtime-root", type=Path)
    p.add_argument("--staging-root", type=Path)
    p.add_argument("--profile-handoff", type=Path)
    p.add_argument("--codex-binary", type=Path)
    p.add_argument("--output", type=Path, help="Optional fresh JSON report path; existing reports are preserved")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.output and args.output.exists():
        p.error("--output already exists; use a fresh report filename")
    result = inspect(args)
    serialized = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(serialized)
    print(serialized, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

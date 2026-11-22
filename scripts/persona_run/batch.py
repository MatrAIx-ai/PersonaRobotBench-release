#!/usr/bin/env python3
"""Run an explicit V2D case list sequentially through persona_bridge.run.

Each case keeps its own immutable report and logs. A task FAIL is a measured
outcome, not a launcher failure; missing/blocked runs remain outside rates.
Use --prepare-only to validate packages without model or simulator execution.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import json
import hashlib
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import uuid
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FIELDS = {"clip_id", "name", "authored_persona", "embodiment", "implementation",
          "contract", "source_persona_criteria", "profile_handoff", "backend", "model",
          "reasoning_effort", "api_key_env", "api_base_url_env", "staging_root", "runtime_root",
          "prepared_scene", "controls_manifest", "runtime_files_manifest"}
PATH_FIELDS = {"contract", "source_persona_criteria", "profile_handoff", "staging_root", "runtime_root",
               "prepared_scene", "controls_manifest", "runtime_files_manifest"}
DEFAULTS = {"authored_persona": "A", "embodiment": "g1", "implementation": "current"}
CHOICES = {"authored_persona": {"A", "B"}, "embodiment": {"g1", "fixture"},
           "implementation": {"current", "b05"}, "backend": {"codex", "api"}}


def rooted(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def storage_slug(value):
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("._-")
    if not slug or len(slug) > 128:
        raise ValueError("Archive labels must be nonempty short path components")
    return slug


def provider_identity(case, args):
    """Describe the transport without ever reading or recording a key value."""
    effective = {**case, **{k: getattr(args, k) for k in FORWARDED if getattr(args, k, None) is not None}}
    backend = effective.get("backend", "codex")
    config = {k: effective.get(k) for k in ("backend", "model", "reasoning_effort", "api_key_env", "api_base_url_env")}
    default_id = backend
    if backend == "api":
        endpoint = os.environ.get(effective.get("api_base_url_env", "OPENAI_BASE_URL")) or "https://api.openai.com/v1"
        endpoint_hash = hashlib.sha256(endpoint.encode()).hexdigest()
        parsed = urlsplit(endpoint)
        # Only record ordinary URL routing fields. Misconfigured credentials or
        # query strings are never copied to a publication artifact.
        safe_url = urlunsplit((parsed.scheme, parsed.hostname or "", parsed.path, "", "")) if (
            parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password
            and not parsed.query and not parsed.fragment) else None
        if safe_url and parsed.port:
            safe_url = urlunsplit((parsed.scheme, f"{parsed.hostname}:{parsed.port}", parsed.path, "", ""))
        config.update(endpoint=safe_url, endpoint_sha256=endpoint_hash,
            protocol=os.environ.get("PRB_ASTRA_API_PROTOCOL", "responses"))
        default_id = "api-" + endpoint_hash[:12]
    requested = getattr(args, "api_id", None)
    if requested is not None and (storage_slug(requested) != requested or requested in {".", ".."}):
        raise ValueError("--api-id must be a short alphanumeric/underscore/hyphen/dot label")
    config["api_id"] = requested or default_id
    from scripts.v2d_action_archive import model_slug
    config["model_slug"] = model_slug(config.get("model") or "unknown")
    return config


def release_annotations(rows, selection, *, root=ROOT):
    """Add retention decisions separately from current runtime preflight."""
    path = Path(root) / "manifests/v2d_release/criterion_retention.json"
    if not path.is_file() and selection == "explicit":
        return rows
    value = json.loads(path.read_text())
    selection_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    catalog = {r["clip_id"]: r for r in value["samples"]}
    if len(catalog) != len(value["samples"]):
        raise ValueError("Duplicate clip in the criterion-retention inventory")
    result = []
    for original in rows:
        row = dict(original)
        source = catalog.get(row["clip_id"])
        if source is None:
            raise ValueError("Selected clip is missing from the criterion-retention inventory")
        retained = source.get("retained_for_evaluation") is True
        issue = source.get("human_review_issue") or {}
        exclusion = None if retained else issue.get("reason") or (
            "Task/persona criterion definition not located" if not source.get("criterion_available_for_retention")
            else "Excluded by the recorded human-review selection")
        row.update(retained_for_evaluation=retained, evaluation_track=source.get("evaluation_track"),
            release_selection=selection, exclusion_reason=exclusion,
            selection_evidence=str(path.relative_to(root)), selection_evidence_sha256=selection_hash,
            human_review_status=source.get("human_review_status"),
            human_review_evidence=issue.get("evidence", []))
        if selection == "active" and not retained:
            raise ValueError("Active selection unexpectedly includes an excluded clip")
        if selection == "all700" and not retained:
            reasons = list(row.get("unresolved_reasons", [])) + ["Release exclusion: " + exclusion]
            row.update(preflight_status="BLOCKED", unresolved_reasons=reasons, unresolved_reason="; ".join(reasons))
        result.append(row)
    return result


def validate_cases(raw):
    if not isinstance(raw, list) or not raw:
        raise ValueError("Provide a nonempty list of cases")
    normalized, seen, names = [], set(), set()
    for item in raw:
        if not isinstance(item, dict) or set(item) - FIELDS:
            raise ValueError("Case fields must be: " + ", ".join(sorted(FIELDS)))
        number = item.get("clip_id")
        if type(number) is not int or number <= 0:
            raise ValueError("Each clip_id must be a positive integer")
        case = {**BACKEND_DEFAULTS, **DEFAULTS, **item}
        for key, options in CHOICES.items():
            if key not in case:
                continue
            if not isinstance(case[key], str) or case[key] not in options:
                raise ValueError(f"Invalid {key}: choose {sorted(options)}")
        for key in ("model", "reasoning_effort", "api_key_env", "api_base_url_env"):
            if key in case and (not isinstance(case[key], str) or not case[key].strip()):
                raise ValueError(key + " must be a nonempty string")
        for key in ("api_key_env", "api_base_url_env"):
            if key in case and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", case[key]):
                raise ValueError(key + " must name an environment variable, never contain a credential")
        name = case.get("name", f"clip{number}_{case['authored_persona']}")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
            raise ValueError("Case name must be a short alphanumeric/underscore/hyphen slug")
        case["name"] = name
        for key in PATH_FIELDS & case.keys():
            if not isinstance(case[key], str) or not case[key].strip():
                raise ValueError(key + " must be a nonempty file path")
            case[key] = str(rooted(case[key]))
        identity = json.dumps({k: v for k, v in case.items() if k != "name"}, sort_keys=True)
        if identity in seen:
            raise ValueError(f"Duplicate exact condition for clip {number}; a different name is not a new condition")
        if name in names:
            raise ValueError("Case names must be unique within a batch")
        names.add(name)
        seen.add(identity)
        normalized.append(case)
    return normalized


FORWARDED = ("backend", "model", "reasoning_effort", "api_key_env", "api_base_url_env", "staging_root", "runtime_root",
             "prepared_scene", "controls_manifest", "runtime_files_manifest")
BACKEND_DEFAULTS = dict(backend="codex", model="gpt-6-astra", reasoning_effort="medium",
                        api_key_env="OPENAI_API_KEY", api_base_url_env="OPENAI_BASE_URL")


def case_command(case, out, args):
    command = [sys.executable, "-m", "persona_bridge.run", "--subtask", "v2d",
               "--clip-id", str(case["clip_id"]), "--output", str(out), "--timeout", str(args.timeout)]
    effective = dict(case)
    for key in FORWARDED:
        if getattr(args, key, None) is not None:
            effective[key] = getattr(args, key)
    for key in sorted((FIELDS - {"clip_id", "name"}) & effective.keys()):
        command += ["--" + key.replace("_", "-"), str(effective[key])]
    if args.prepare_only:
        command.append("--prepare-only")
    if not args.render:
        command.append("--no-render")
    return command


def stop_owned(process):
    """Signal only this launcher's process group; let the CLI clean its children."""
    for signum, grace in ((signal.SIGINT, 20), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def execute_child(command, log):
    with Path(log).open("x") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait()
        finally:
            if process.poll() is None:
                stop_owned(process)


def outcome_row(case, run, returncode, command, log):
    row = dict(clip_id=case["clip_id"], name=case["name"], command=command,
        returncode=returncode, run_dir=str(run), log=str(log), report=None,
        status="RUNNER_ERROR", execution_status="UNKNOWN", valid_executions=0,
        runner_error=True, failure_reason="Launcher produced no run.json")
    report = run / "run.json"
    if not report.is_file():
        return row
    try:
        value = json.loads(report.read_text())
        if (not isinstance(value, dict) or value.get("subtask") != "v2d"
                or value.get("clip_id") != case["clip_id"]):
            raise ValueError("Report source/track does not match the launched case")
        count = value.get("valid_executions")
        if type(count) is not int or count not in (0, 1):
            raise ValueError("Invalid per-trial valid_executions")
        for key in ("task_success", "persona_success", "physical_quality", "personalized_goal_state_success"):
            if value.get(key) is not None and type(value[key]) is not bool:
                raise ValueError("Invalid boolean/null outcome: " + key)
        status = value.get("status", "UNKNOWN")
        executed = (count == 1 and value.get("execution_status") == "EXECUTED"
            and status not in ("BLOCKED", "ERROR", "ABORTED")
            and type(value.get("task_success")) is bool)
        if count == 1 and not executed:
            raise ValueError("A valid trial requires completed execution and a measured task outcome")
        if count == 0 and any(value.get(k) is not None for k in (
                "task_success", "persona_success", "physical_quality", "personalized_goal_state_success")):
            raise ValueError("Unexecuted cases must retain null outcomes")
        # Native measured FAIL may carry a nonzero exit. Keep that result and
        # its real exit code instead of dropping it from the evaluation cohort.
        error = status in ("BLOCKED", "ERROR", "ABORTED") or (returncode != 0 and not executed)
        row.update(report=str(report), status=status, execution_status=value.get("execution_status"),
            valid_executions=count, runner_error=error,
            failure_reason=value.get("failure_reason", value.get("reason")),
            task_success=value.get("task_success"), persona_success=value.get("persona_success"),
            physical_quality=value.get("physical_quality"),
            personalized_goal_state_success=value.get("personalized_goal_state_success"))
    except (OSError, ValueError, TypeError) as exc:
        row.update(status="INVALID_REPORT", failure_reason=str(exc))
    return row


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=4)
def _hash_code_files(signature):
    return {relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            for relative, size, modified_ns in signature}


def code_fingerprint():
    """Hash relevant local implementation/config once, including new files.

    Do not scan outputs, raw datasets, credentials, or local environment files.
    A dirty working tree flag alone cannot distinguish two implementations.
    """
    prefixes = ("astra", "v2d", "components_", "component_", "arctic_", "prepare_", "audit_",
                "score_", "render_contact", "b09_", "interaction_", "object_state", "motion_criteria",
                "contact_", "experiment_", "run_v2d", "verify_", "build_v2d", "b01_", "b05_")
    paths = {p for p in (ROOT / "scripts").glob("*.py") if p.name.startswith(prefixes)}
    for folder, patterns in (("persona_bridge", ("*.py", "*.json")),
            ("persona_robot_bench", ("*.py",)), ("scripts/persona_run", ("*.py", "*.sh")),
            ("success_check", ("*.py", "*.json")), ("configs/tasks", ("*.json",)),
            ("configs/signing_semantics", ("*.json",))):
        for pattern in patterns:
            paths.update((ROOT / folder).rglob(pattern))
    signature = tuple((str(p.relative_to(ROOT)), p.stat().st_size, p.stat().st_mtime_ns)
                      for p in sorted(paths) if p.is_file())
    files = _hash_code_files(signature)
    try:
        process = subprocess.Popen(["git", "rev-parse", "HEAD"], cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        commit, _ = process.communicate(timeout=10)
        commit = commit.strip() if process.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        commit = None
    return dict(commit=commit, content_sha256=digest(files), files=files,
        scope="Relevant local adapters, native routes/checkers, launcher, broker, source-conditioning code and task configs; excludes data, outputs and credentials")


def condition_identity(case, args, inventory_row=None, *, code=None):
    """Bind resume to the condition, backend and exact small input documents."""
    configuration = {key: str(getattr(args, key)) if isinstance(getattr(args, key, None), Path)
        else getattr(args, key, None) for key in FORWARDED}
    configuration.update(timeout=args.timeout, prepare_only=args.prepare_only, render=args.render,
                         inventory_only=getattr(args, "inventory_only", False),
                         whole_corpus=getattr(args, "all", False),
                         release_selection=getattr(args, "release_selection", "explicit"),
                         api_id=getattr(args, "api_id", None))
    files = {}
    effective = {**case, **{k: v for k, v in configuration.items() if v is not None}}
    if effective.get("backend") == "api":
        selector = effective.get("api_base_url_env", "OPENAI_BASE_URL")
        endpoint = os.environ.get(selector) or "https://api.openai.com/v1"
        configuration["api_endpoint_sha256"] = hashlib.sha256(endpoint.encode()).hexdigest()
    # Paths/settings that native wrappers inherit affect execution identity.
    # API key values are deliberately excluded, even from hashes.
    configuration["native_environment"] = {key: os.environ.get(key) for key in (
        "PRB_ISAAC_PYTHON", "PRB_ISAAC_WRAPPER", "PRB_RUNTIME_ROOT", "PRB_RUNTIME_DEPS",
        "PRB_WALKING_CONTROLS", "PRB_WALKING_ASSETS", "PRB_GESTURE_CONTROLS", "PRB_GESTURE_ASSETS",
        "PRB_ASTRA_API_PROTOCOL", "PRB_ASTRA_API_MAX_COMPLETION_TOKENS",
        "PERSONA_SHARPA_USD")}
    for key in ("contract", "source_persona_criteria", "profile_handoff", "controls_manifest", "runtime_files_manifest"):
        if effective.get(key):
            path = rooted(effective[key])
            files[key] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    source = None if inventory_row is None else {k: inventory_row.get(k) for k in (
        "dataset", "sample_id", "user_id", "action", "source_record_sha256", "route", "native_runner",
        "retained_for_evaluation", "selection_evidence_sha256")}
    condition = dict(case=case, configuration=configuration, input_sha256=files, source=source,
                     code={k: code[k] for k in ("commit", "content_sha256")} if code else None)
    return {"condition": condition, "condition_sha256": digest(condition)}


def inventory_report(case, entry, run, *, inventory_only=False):
    """Record honest file-presence preflight, not native package preparation."""
    run.mkdir(parents=True, exist_ok=False)
    blocked = entry["preflight_status"] == "BLOCKED"
    result = dict(schema_version="1.0", subtask="v2d", clip_id=case["clip_id"],
        status="BLOCKED" if blocked else "INVENTORIED", execution_status="NOT_RUN",
        valid_executions=0, task_success=None, persona_success=None, physical_quality=None,
        personalized_goal_state_success=None, metrics={}, evidence={},
        failure_reason=entry["unresolved_reason"] if blocked else None,
        preflight=entry, preparation_scope="Read-only identity/catalog/file-presence checks; native package not prepared",
        reason="Native per-case preparation is still required before execution")
    write_json(run / "run.json", result)
    return 1 if blocked else 0


def update_totals(state):
    rows = state["runs"]
    valid = [r for r in rows if r["valid_executions"] == 1]
    persona = [r for r in valid if type(r.get("persona_success")) is bool]
    completed = {r["name"]: r for r in rows}
    for item in state.get("cohort", []):
        outcome = completed.get(item["name"])
        item.update(status=outcome["status"] if outcome else "NOT_ATTEMPTED",
                    execution_status=outcome.get("execution_status", "NOT_RUN") if outcome else "NOT_RUN",
                    valid_executions=outcome["valid_executions"] if outcome else 0,
                    task_success=outcome.get("task_success") if outcome else None,
                    persona_success=outcome.get("persona_success") if outcome else None,
                    failure_reason=outcome.get("failure_reason") if outcome else None,
                    archive_error=outcome.get("archive_error") if outcome else None,
                    archive=outcome.get("archive") if outcome else None)
    state.update(planned_cases=len(state["cases"]), completed_cases=len(rows),
        unattempted_cases=len(state["cases"]) - len(rows),
        unattempted_case_names=[c["name"] for c in state["cases"] if c["name"] not in completed],
        preflight_blocked_cases=sum(c.get("preflight_status") == "BLOCKED" for c in state.get("cohort", [])),
        blocked_cases=sum(r["status"] == "BLOCKED" for r in rows),
        valid_executions=len(valid), valid_persona_executions=len(persona),
        successful_task_executions=sum(r.get("task_success") is True for r in valid),
        task_success_rate_percent=100 * sum(r.get("task_success") is True for r in valid) / len(valid) if valid else None,
        persona_success_rate_percent=100 * sum(r.get("task_success") is True and r.get("persona_success") is True for r in persona) / len(persona) if persona else None)


def save_archive_plan(state, args):
    """Keep pending/excluded conditions visible beside the per-case artifacts."""
    archive_root = getattr(args, "archive_root", None)
    if not archive_root or args.prepare_only or getattr(args, "inventory_only", False):
        return
    groups = {}
    cohort_by_name = {c["name"]: c for c in state["cohort"]}
    for case in state["cases"]:
        provider = provider_identity(case, args)
        key = (provider["api_id"], provider["model_slug"])
        group = groups.setdefault(key, {"provider": provider, "cases": []})
        group["cases"].append(cohort_by_name[case["name"]])
    for (api_id, model), group in groups.items():
        folder = rooted(archive_root) / api_id / model / state["archive_run_id"]
        folder.mkdir(parents=True, exist_ok=True)
        existing = folder / "batch_manifest.json"
        if existing.is_file():
            previous = json.loads(existing.read_text())
            if (previous.get("source_batch") != state["batch_path"] or
                    previous.get("condition_set_sha256") != state["condition_set_sha256"]):
                raise ValueError("Archive run ID belongs to another batch; choose a unique output directory name")
        # Mutable queue summary; each attempt's checksummed manifest is immutable.
        write_json(folder / "batch_manifest.json", dict(schema_version="v2d_action_batch.v1",
            status=state["status"], run_id=state["archive_run_id"],
            source_batch=state["batch_path"], condition_set_sha256=state["condition_set_sha256"],
            code_fingerprint=state["code_fingerprint"], provider=group["provider"],
            cases=group["cases"], planned_cases=len(group["cases"]),
            note="Queue bookkeeping only. NOT_ATTEMPTED/BLOCKED are not generated actions or model failures."))


def archive_case(case, run, row, identity, args, state):
    """Archive after the durable outcome row, before launching another case."""
    archive_root = getattr(args, "archive_root", None)
    if not archive_root or args.prepare_only or getattr(args, "inventory_only", False):
        return None
    from scripts.v2d_action_archive import archive_run
    run.mkdir(parents=True, exist_ok=True)
    provider = provider_identity(case, args)
    write_json(run / "condition_receipt.json", dict(case=case, condition=identity, api_configuration=provider))
    write_json(run / "execution_receipt.json", dict(case=case, outcome=row,
        condition_sha256=identity["condition_sha256"], api_configuration=provider))
    extras = {"runner.log": Path(row["log"])} if Path(row["log"]).is_file() else {}
    prepared_path = run / 'job/prepared.json'
    if prepared_path.is_file():
        prepared = json.loads(prepared_path.read_text())
        for relative, expected in prepared.get('source_files', {}).items():
            # Prepared component jobs can link shared criteria directories.
            # Export only these explicit, hash-bound scoring inputs, never an
            # arbitrary path from a model response or an unpinned shared catalog.
            logical = Path(relative)
            if (logical.is_absolute() or '..' in logical.parts or logical.suffix != '.json'
                    or not (relative.startswith('success_check/configs/')
                            or relative == 'motion_player/success_criteria.json')):
                continue
            path = (run / 'job' / relative).resolve(strict=True)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError('Frozen criterion changed before archival: ' + relative)
            extras['job/' + relative] = path
    return archive_run(run, rooted(archive_root), api_id=provider["api_id"],
        run_id=state["archive_run_id"], condition=case["name"], expected_clip_id=case["clip_id"],
        extra_files=extras,
        max_file_bytes=getattr(args, 'archive_max_file_mib', 64) * 1024 * 1024,
        max_decoded_file_bytes=getattr(args, 'archive_max_decoded_mib', 64) * 1024 * 1024)


def run_batch(args, cases, inventory=None):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    provider = provider_identity(cases[0], args)
    out = rooted(args.output_root or Path("outputs/persona_bridge_runs") / provider["api_id"] /
                 provider["model_slug"] / f"batch-{stamp}-{uuid.uuid4().hex[:8]}")
    selected = {(r["clip_id"], r.get("case_name")): r for r in inventory or []}
    def entry_for(case):
        return selected.get((case["clip_id"], case["name"]), selected.get((case["clip_id"], None)))
    code = code_fingerprint()
    identities = [condition_identity(c, args, entry_for(c), code=code) for c in cases]
    signature = digest(identities)
    resumed = getattr(args, "resume", False)
    if resumed:
        if not (out / "batch.json").is_file():
            raise ValueError("--resume requires an existing batch.json in --output-root")
        state = json.loads((out / "batch.json").read_text())
        if state.get("condition_set_sha256") != signature or state.get("cases") != cases:
            raise ValueError("Resume condition/source/config differs; prior evidence is immutable")
        if len({r["name"] for r in state["runs"]}) != len(state["runs"]):
            raise ValueError("Invalid duplicate run records in resume batch")
        for row in state["runs"]:
            case_index = next((i for i, c in enumerate(cases) if c["name"] == row["name"]), None)
            if case_index is None or row.get("condition_sha256") != identities[case_index]["condition_sha256"]:
                raise ValueError("Resume run condition does not match its recorded case")
            report_path = Path(row["report"]) if row.get("report") else None
            if report_path is not None and (not report_path.is_file() or
                    hashlib.sha256(report_path.read_bytes()).hexdigest() != row.get("report_sha256")):
                raise ValueError("Completed report changed or disappeared; refusing resume")
        state["resumed_at_utc"] = stamp
        # Recorded terminal outcomes, including measured FAIL and BLOCKED, are
        # preserved. Resume advances the unfinished queue, never retries scores.
    else:
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError("Batch output directory must be fresh or empty: " + str(out))
        out.mkdir(parents=True, exist_ok=True)
        state = dict(schema_version="persona_run_batch.v2", status="RUNNING", created_at_utc=stamp,
            subtask="v2d", cases=cases, prepare_only=args.prepare_only, render=args.render,
            timeout_s=args.timeout, stop_on_error=args.stop_on_error, runs=[],
            condition_set_sha256=signature, conditions=identities, code_fingerprint=code,
            note="Sequential independent cases. Resume preserves every terminal result, including FAIL/BLOCKED; no automatic retries.")
        if inventory is not None:
            from persona_bridge.v2d_registry import write_inventory
            write_inventory(out, inventory, staging_root=getattr(args, "staging_root", None))
            state["inventory"] = str(out / "inventory.json")
    state["status"] = "RUNNING"
    state.setdefault("archive_run_id", storage_slug(out.name))
    state["batch_path"] = str(out / "batch.json")
    state["archive_root"] = str(rooted(args.archive_root)) if getattr(args, "archive_root", None) else None
    state["cohort"] = [dict(clip_id=c["clip_id"], name=c["name"],
        preflight_status=(entry_for(c) or {}).get("preflight_status", "NOT_CHECKED"),
        preflight_reason=(entry_for(c) or {}).get("unresolved_reason"),
        retained_for_evaluation=(entry_for(c) or {}).get("retained_for_evaluation"),
        evaluation_track=(entry_for(c) or {}).get("evaluation_track"),
        exclusion_reason=(entry_for(c) or {}).get("exclusion_reason"),
        dataset=(entry_for(c) or {}).get("dataset"),
        condition_sha256=identities[i]["condition_sha256"]) for i, c in enumerate(cases)]
    if resumed and getattr(args, "archive_root", None):
        # A process can stop between persisting the outcome and exporting it.
        # Recover artifacts only; never repeat a completed model episode.
        for row in state["runs"]:
            if row.get("archive") is not None:
                from scripts.v2d_action_archive import load_archive
                try:
                    archived = load_archive(row["archive"]["archive_dir"])
                    manifest = archived.manifest
                    if (manifest.get("clip_id") != row["clip_id"] or
                            manifest.get("condition") != row["name"] or
                            manifest.get("run_id") != state["archive_run_id"]):
                        raise ValueError("Archive identity does not match its completed condition")
                    if row.get("report_sha256"):
                        saved_report = archived.files.get("run.json")
                        if not saved_report or saved_report["source_sha256"] != row["report_sha256"]:
                            raise ValueError("Archived report does not match its completed report")
                except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
                    raise ValueError(f"Cannot resume: stored action archive for {row['name']} is missing, corrupt, or mismatched; "
                                     f"no new case was executed ({type(exc).__name__}: {exc})") from exc
                continue
            case_index = next(i for i, c in enumerate(cases) if c["name"] == row["name"])
            receipt = archive_case(cases[case_index], Path(row["run_dir"]), row,
                                   identities[case_index], args, state)
            if receipt is not None:
                row["archive"] = receipt
                row.pop("archive_error", None)
        if not any(r.get("archive_error") for r in state["runs"]):
            state.pop("archive_error", None)
    update_totals(state)
    write_json(out / "batch.json", state)
    save_archive_plan(state, args)
    interrupted = False
    done = {r["name"] for r in state["runs"]}
    for index, case in enumerate(cases, 1):
        if case["name"] in done:
            continue
        run = out / f"{index:03d}_{case['name']}"
        log = out / f"{index:03d}_{case['name']}.log"
        command = case_command(case, run, args)
        identity = identities[index - 1]
        marker = out / f"{index:03d}_{case['name']}.condition.json"
        state["current"] = dict(index=index, clip_id=case["clip_id"], command=command, log=str(log))
        write_json(out / "batch.json", state)
        recovered = resumed and marker.is_file()
        try:
            if recovered:
                if json.loads(marker.read_text()) != identity:
                    raise ValueError("Interrupted condition changed")
                # A crash after writing run.json can be recovered without a
                # second episode. Missing reports remain an explicit error.
                code = 0 if (run / "run.json").is_file() else 130
            else:
                write_json(marker, identity)
                entry = entry_for(case)
                cheap_preflight = getattr(args, "inventory_only", False) or (getattr(args, "all", False) and args.prepare_only)
                if entry is not None and (cheap_preflight or entry["preflight_status"] == "BLOCKED"):
                    code = inventory_report(case, entry, run, inventory_only=cheap_preflight)
                    log.write_text(entry["unresolved_reason"] + "\n")
                else:
                    code = execute_child(command, log)
        except KeyboardInterrupt:
            interrupted = True
            code = 130
        except OSError as exc:
            code = 127
            state["current"]["launch_error"] = str(exc)
        row = outcome_row(case, run, code, command, log)
        if interrupted and row["valid_executions"] == 0 and row["report"] is None:
            row.update(status="INTERRUPTED", execution_status="NOT_COMPLETED", failure_reason="Owned runner interrupted before a valid final report")
        row.update(condition_sha256=identity["condition_sha256"], recovered_after_interruption=recovered,
                   report_sha256=hashlib.sha256(Path(row["report"]).read_bytes()).hexdigest() if row["report"] else None)
        state["runs"].append(row)
        update_totals(state)
        write_json(out / "batch.json", state)
        try:
            receipt = archive_case(case, run, row, identity, args, state)
            if receipt is not None:
                row["archive"] = receipt
        except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
            row["archive_error"] = f"{type(exc).__name__}: {exc}"
            state["archive_error"] = row["archive_error"]
        update_totals(state)
        write_json(out / "batch.json", state)
        save_archive_plan(state, args)
        print(f"[{index}/{len(cases)}] clip {case['clip_id']}: {row['status']} "
              f"task={row.get('task_success')} valid={row['valid_executions']}", flush=True)
        if interrupted or row.get("archive_error") or (args.stop_on_error and row["runner_error"]):
            break
    state.pop("current", None)
    state["status"] = "INTERRUPTED" if interrupted else "ARCHIVE_ERROR" if state.get("archive_error") else (
        "COMPLETED_WITH_ERRORS" if any(r["runner_error"] for r in state["runs"]) else "COMPLETED")
    update_totals(state)
    write_json(out / "batch.json", state)
    save_archive_plan(state, args)
    reports = [r["report"] for r in state["runs"] if r["report"]]
    if reports:
        suffix = "" if not resumed else "-resume-" + uuid.uuid4().hex[:8]
        summary_dir, summary_log = out / ("summary" + suffix), out / ("summary" + suffix + ".log")
        command = [sys.executable, str(ROOT / "scripts/persona_run/summarize.py"),
                   *reports, "--output-dir", str(summary_dir)]
        with summary_log.open("x") as log:
            summary = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        state["summary"] = dict(returncode=summary.returncode, output_dir=str(summary_dir), log=str(summary_log))
        if summary.returncode:
            state["status"] = "INTERRUPTED" if interrupted else "SUMMARY_ERROR"
        write_json(out / "batch.json", state)
        save_archive_plan(state, args)
    print("Batch record: " + str(out / "batch.json"), flush=True)
    if reports:
        print("Summary: " + str(summary_dir / "summary.md"), flush=True)
    return 130 if interrupted else 0 if state["status"] == "COMPLETED" else 1


def configure_cases(raw, args, defaults=None, inventory=None):
    defaults = {**BACKEND_DEFAULTS, **(defaults or {})}
    rows = {r["clip_id"]: r for r in inventory or []}
    resolved = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each case must be a JSON object")
        row = rows.get(item.get("clip_id"))
        automatic = {}
        if row:
            automatic["embodiment"] = row["recommended_embodiment"]
            for key in ("contract", "source_persona_criteria"):
                if row.get(key):
                    automatic[key] = row[key]
        case = {**automatic, **defaults, **item}
        for key in FORWARDED:
            if getattr(args, key, None) is not None:
                case[key] = str(getattr(args, key))
        resolved.append(case)
    return validate_cases(resolved)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--clips", type=int, nargs="+")
    selected.add_argument("--cases", type=Path, help="JSON object with cases; file paths are repository-relative")
    selected.add_argument("--all", action="store_true", help="Exactly all 700 unique released source identities")
    parser.add_argument("--source-config", type=Path, help="JSON defaults plus optional per-clip cases overrides")
    parser.add_argument("--release-selection", choices=("explicit", "active", "all700"), default="explicit",
                        help="Retention metadata; all700 keeps excluded IDs visible but never executes them")
    parser.add_argument("--output-root", type=Path, help="Fresh directory, or the same batch directory with --resume")
    parser.add_argument("--api-id", help="Endpoint/provider archive label; default backend plus endpoint hash")
    parser.add_argument("--archive-root", type=Path, default=Path("results/v2d"),
                        help="Small per-condition action archive; inventory/prepare never produce model-action archives")
    parser.add_argument('--archive-max-file-mib', type=int, default=64,
                        help='Explicit per-source evidence limit; use 512 for complete native food traces')
    parser.add_argument('--archive-max-decoded-mib', type=int, default=64,
                        help='Explicit decoded gzip evidence limit; use 512 for complete native food traces')
    parser.add_argument("--resume", action="store_true", help="Continue matching unfinished conditions; preserve terminal FAIL/BLOCKED outcomes")
    parser.add_argument("--prepare-only", action="store_true", help="With --all: low-cost catalog/source-file preflight; native packages remain unprepared")
    parser.add_argument("--inventory-only", action="store_true", help="Catalog/source-file checks only; never call native preparation or models")
    parser.add_argument("--backend", choices=("codex", "api"), default=os.environ.get("PRB_ASTRA_BACKEND", os.environ.get("PRB_BACKEND")))
    parser.add_argument("--model", default=os.environ.get("PRB_MODEL"))
    parser.add_argument("--reasoning-effort", "--effort", default=os.environ.get("PRB_REASONING_EFFORT"))
    parser.add_argument("--api-key-env", default=os.environ.get("PRB_ASTRA_API_KEY_ENV", os.environ.get("PRB_API_KEY_ENV")))
    parser.add_argument("--api-base-url-env", default=os.environ.get("PRB_ASTRA_API_BASE_URL_ENV", os.environ.get("PRB_API_BASE_URL_ENV")))
    parser.add_argument("--staging-root", type=Path, default=os.environ.get("PRB_DATA_ROOT"))
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--prepared-scene", type=Path)
    parser.add_argument("--controls-manifest", type=Path)
    parser.add_argument("--runtime-files-manifest", type=Path)
    parser.add_argument("--render", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--stop-on-error", action="store_true", help="Stop on BLOCKED/launcher errors; not on measured task FAIL")
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("Timeout must be finite and positive")
        if min(args.archive_max_file_mib, args.archive_max_decoded_mib) < 1:
            raise ValueError('Archive size limits must be positive MiB values')
        if args.resume and args.output_root is None:
            raise ValueError("--resume requires --output-root")
        for key in ("staging_root", "runtime_root", "prepared_scene", "controls_manifest", "runtime_files_manifest"):
            if getattr(args, key, None):
                setattr(args, key, rooted(getattr(args, key)))
        config = json.loads(rooted(args.source_config).read_text()) if args.source_config else {}
        if not isinstance(config, dict) or set(config) - {"defaults", "cases", "description"}:
            raise ValueError("Source config allows defaults, cases and description")
        defaults = config.get("defaults", {})
        if not isinstance(defaults, dict) or set(defaults) - (FIELDS - {"clip_id", "name"}):
            raise ValueError("Source config defaults contain unsupported fields")
        from persona_bridge.v2d_registry import case_inventory, load_inventory
        inventory = load_inventory(staging_root=args.staging_root or defaults.get("staging_root"))
        if args.cases:
            document = json.loads(rooted(args.cases).read_text())
            if not isinstance(document, dict):
                raise ValueError("Case manifest must be a JSON object with cases")
            raw = document.get("cases")
        else:
            raw = [dict(clip_id=n) for n in ([r["clip_id"] for r in inventory] if args.all else args.clips)]
        if not isinstance(raw, list) or not raw:
            raise ValueError("Provide a nonempty list of cases")
        overrides = config.get("cases", [])
        if overrides:
            validate_cases(overrides)
            if len({c["clip_id"] for c in overrides}) != len(overrides):
                raise ValueError("Source config must have at most one override per clip")
            by_id = {c["clip_id"]: c for c in overrides}
            raw = [{**by_id.get(c.get("clip_id"), {}), **c} for c in raw]
        cases = configure_cases(raw, args, defaults, inventory)
        ids = {c["clip_id"] for c in cases}
        by_clip = {r["clip_id"]: r for r in inventory if r["clip_id"] in ids}
        if len(by_clip) != len(ids):
            raise ValueError("A selected clip is not in the released source ledger")
        selected_inventory = [dict(case_inventory(by_clip[c["clip_id"]], c,
            staging_root=args.staging_root), case_name=c["name"]) for c in cases]
        selected_inventory = release_annotations(selected_inventory, args.release_selection)
        return run_batch(args, cases, selected_inventory)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, "batch: " + str(exc) + "\n")


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(main())

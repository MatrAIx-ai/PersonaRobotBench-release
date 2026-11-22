#!/usr/bin/env python3
"""Immutable V2D action/evidence archives; never calls a model or simulator.

Every stored evidence file retains its original bytes (possibly gzip wrapped).
``actions.jsonl`` is an index into that evidence, not a reconstructed trajectory.
Missing evidence stays explicit. ARCHIVED means evidence coverage, not task PASS.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from typing import Any

SCHEMA_VERSION = "v2d-action-archive/1"
DEFAULT_ARCHIVE_ROOT = Path(__file__).resolve().parents[1] / "results" / "v2d"
SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".txt", ".log", ".yaml", ".yml", ".toml", ".usda", ".md"}
OMIT_DIRS = {".git", ".venv", "__pycache__", "raw", "datasets", "weights", "checkpoints", "model_cache", "assets"}
SECRET_PATTERNS = (
    rb"\bsk-[A-Za-z0-9_-]{20,}", rb"\bgh[pousr]_[A-Za-z0-9]{20,}",
    rb"\bhf_[A-Za-z0-9]{20,}", rb"(?i)bearer\s+[A-Za-z0-9._-]{12,}",
    rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    rb'(?i)["\']?(?:api_key|api-key|password|access_token|refresh_token|authorization)["\']?\s*[:=]\s*["\']?(?!null\b|none\b|false\b|redacted\b|<redacted>)[A-Za-z0-9_./+@-]{6,}',
    rb"https?://[^\s/]+:[^\s/@]+@",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _slug(value: str, label: str) -> str:
    if not isinstance(value, str) or not SLUG.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"Invalid {label}: use letters, digits, dots, hyphens or underscores")
    return value


def _model_slug(model: str) -> str:
    # A namespace slash is legitimate in a model ID, but never a path component.
    base = re.sub(r"[^A-Za-z0-9._-]", "-", model).strip(".-_")[:90] or "unknown"
    if base != model:
        base += "-" + digest(model.encode())[:10]
    return _slug(base, "model slug")


model_slug = _model_slug


def _safe_path(path: Path) -> Path:
    path = Path(os.path.abspath(path.expanduser()))
    for ancestor in [path, *path.parents]:
        if ancestor.is_symlink():
            raise ValueError("Symlink paths are not accepted for archives or evidence")
    return path


def _relative(value: str) -> str:
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or "\\" in value or str(p) != value:
        raise ValueError("Unsafe relative archive path")
    return value


def _secret_check(data: bytes) -> None:
    if any(re.search(pattern, data) for pattern in SECRET_PATTERNS):
        # Deliberately do not reveal the match or surrounding evidence text.
        raise ValueError("Potential credential found; archive aborted without copying evidence")
    try:
        document = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return

    def inspect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.lower().replace("-", "_") in {"api_key", "password", "access_token", "refresh_token", "authorization"}:
                    if isinstance(item, str) and item.strip().lower() not in {"", "redacted", "<redacted>", "none", "null"}:
                        raise ValueError("Potential credential found; archive aborted without copying evidence")
                inspect(item)
        elif isinstance(value, list):
            for item in value: inspect(item)
    inspect(document)


def _parse(data: bytes, name: str) -> Any:
    try:
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in data.splitlines() if line.strip()]
        return json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return None


def _semantic_name(name: str) -> str:
    return name[:-3] if name.endswith(".gz") else name


def _roles(name: str) -> list[str]:
    name = _semantic_name(name)
    base = PurePosixPath(name).name.lower()
    parts = PurePosixPath(name).parts
    roles = []
    if base == "run.json": roles.append("run")
    if base == "response.json" or "responses" in parts and base.endswith(".json") and not base.endswith(".receipt.json"):
        roles.append("model_response")
    if base in {"raw_response.json", "api_response.json", "response.raw.json", "provider-response.json"}:
        roles.append("raw_provider_response")
    if base in {"invocation.json"} or base.endswith(".receipt.json"):
        roles.append("inference_receipt")
    if base == "request.json" or "requests" in parts: roles.append("model_request")
    if base == "provider-request.json": roles.append("raw_provider_request")
    if base == "provider-http.json": roles.append("provider_http_receipt")
    if base in {"prompt.txt", "prompt.json"}: roles.append("model_prompt")
    if base in {"model_actions.json", "planned_actions.json"}: roles.append("exported_model_actions")
    if base in {"events.json", "autonomous_events.json", "action_events.json", "execution_events.json", "actions.jsonl"}:
        roles.append("execution_events")
    if base == "events.jsonl" and "inference" in parts: roles.append("provider_events")
    if base in {"trace.json", "trace.jsonl", "measurements.json", "scorer_input.json"}:
        roles.append("measured_trace")
    if base == "verification.json": roles.append("verification")
    if base in {"task_score.json", "checker_results.json", "original_checker_report.json", "checker_recheck.json"}: roles.append("task_checker")
    # The B10 adapter preserves both independent native checks in this one file.
    # This classifies stored evidence; it does not assert that either check passed.
    if base == "checker_recheck.json": roles.append("persona_checker")
    if "persona" in base and any(t in base for t in ("score", "results", "audit")): roles.append("persona_checker")
    if "criter" in base or base == "checker_config.json": roles.append("criteria")
    if any(parts[i:i+2] == ('success_check', 'configs') for i in range(len(parts)-1)) and base.endswith('.json'):
        roles.append('criteria')
    if any(t in base for t in ("profile", "handoff", "binding")) or base == "public_context.json": roles.append("profile_context")
    if base in {"protocol.json", "prepared.json", "controls.json", "condition_receipt.json", "execution_receipt.json", "experiment_plan.json"}: roles.append("configuration")
    if base in {"physical_quality.json", "final_evidence_audit.json", "provider_audit.json"}: roles.append("audit")
    return roles or ["supporting_evidence"]


def _discover(root: Path, extras: dict[str, Path]) -> tuple[list[tuple[str, Path]], list[dict]]:
    candidates, excluded = [], []
    if root.exists():
        for current, dirs, files in os.walk(root, followlinks=False):
            dirs.sort(); files.sort()
            for name in list(dirs):
                path = Path(current) / name
                if path.is_symlink():
                    excluded.append({"source_relative": str(path.relative_to(root)), "reason": "external_directory_symlink_not_followed"})
                    dirs.remove(name)
                    continue
                _safe_path(path)
                if name in OMIT_DIRS:
                    excluded.append({"source_relative": str(path.relative_to(root)), "reason": "dataset_asset_or_cache_directory"})
                    dirs.remove(name)
            for name in files:
                path = Path(current) / name
                relative = path.relative_to(root).as_posix()
                if path.is_symlink():
                    roles = _roles(relative)
                    # Prepared jobs copy selected source metadata and link the
                    # remaining shared catalogs. Treat these input-only links
                    # like resource directory links, without reading a target.
                    # Episode evidence and explicit supplemental files remain
                    # strict, even when placed inside a metadata directory.
                    shared_catalog = (path.parent.name == "manifests" and
                                      path.suffix == ".json" and roles == ["supporting_evidence"])
                    shared_criteria = path.parts[-2:] == ("motion_player", "success_criteria.json")
                    if shared_catalog or shared_criteria:
                        link = os.readlink(path)
                        target = Path(os.path.abspath(path.parent / link))
                        if not target.is_relative_to(root):
                            excluded.append({"source_relative": relative,
                                "reason": "external_resource_file_symlink_not_followed",
                                "roles": roles, "symlink_target_sha256": digest(os.fsencode(link))})
                            continue
                path = _safe_path(path)
                if not path.is_file():
                    raise ValueError("Evidence must consist of regular files")
                if name == ".env" or name.startswith(".env.") or name.lower().endswith((".pem", ".key")):
                    raise ValueError("Private credential file found; archive aborted")
                candidates.append((relative, path))
    for name, path in sorted(extras.items()):
        original_name = _relative(name)
        name = "supplemental/" + original_name
        path = _safe_path(Path(path))
        if not path.is_file():
            raise ValueError("Explicit supplemental evidence file is missing")
        candidates.append((name, path))
        for item in excluded:
            if (item['source_relative'] == original_name
                    and item['reason'] == 'external_resource_file_symlink_not_followed'):
                link = root / original_name
                target = Path(os.path.abspath(link.parent / os.readlink(link)))
                if target == path:
                    item['explicit_supplement'] = name
    return candidates, excluded


def _provider(documents: dict[str, Any]) -> dict:
    candidates = []
    for name in sorted(documents, key=lambda p: (PurePosixPath(p).name != "run.json", p)):
        d = documents[name]
        if not isinstance(d, dict): continue
        config = d.get("provider_configuration")
        if isinstance(config, dict): candidates.append((name, "/provider_configuration", config))
        if PurePosixPath(name).name in {"protocol.json", "invocation.json", "experiment_plan.json", "summary.json"}:
            candidates.append((name, "", d))
        if PurePosixPath(name).name == "condition_receipt.json":
            case = d.get("configuration", {}).get("case", {})
            if isinstance(case, dict): candidates.append((name, "/configuration/case", case))
            if isinstance(d.get("case"), dict): candidates.append((name, "/case", d["case"]))
        if PurePosixPath(name).name == "execution_receipt.json" and isinstance(d.get("case"), dict):
            candidates.append((name, "/case", d["case"]))
    for name, pointer, d in candidates:
        if isinstance(d.get("model"), str) and d["model"]:
            return {"model": d["model"], "backend": d.get("backend"), "reasoning_effort": d.get("reasoning_effort"),
                    "configuration_source": name, "json_pointer": pointer,
                    "model_identity_scope": "requested configuration; served model only established by provider receipt"}
    return {"model": "unknown", "backend": None, "reasoning_effort": None, "configuration_source": None,
            "model_identity_scope": "configuration unavailable"}


def _action_index(documents: dict[str, Any], files: list[dict], clip_id: int, original_attempt: str | None) -> list[dict]:
    rows = []
    by_name = {f["source_relative"]: f for f in files}
    for name in sorted(documents):
        entry = by_name[name]
        roles = entry["roles"]
        d = documents[name]
        if "execution_events" in roles:
            records = d if isinstance(d, list) else (d.get("events", []) if isinstance(d, dict) else [])
            prefix = "" if isinstance(d, list) else "/events"
            for i, event in enumerate(records):
                if isinstance(event, dict) and "action" in event:
                    rows.append({"kind": "executed_or_rejected", "source_relative": name,
                                 "json_pointer": f"{prefix}/{i}/action", "evidence_pointer": f"{prefix}/{i}",
                                 "source_sha256": entry["decoded_sha256"], "request_id": event.get("request_id"),
                                 "action": event["action"], "result": event.get("result"),
                                 "start_s": event.get("start_s"), "end_s": event.get("end_s")})
        if not ({"model_response", "exported_model_actions"} & set(roles)): continue
        invocation_name = str(PurePosixPath(name).parent / "invocation.json")
        invocation = documents.get(invocation_name, {})
        records = [("", d)] if isinstance(d, dict) else [(f"/{i}", item) for i, item in enumerate(d if isinstance(d, list) else [])]
        for pointer, item in records:
            if not isinstance(item, dict): continue
            if "clip_id" in item and item["clip_id"] != clip_id: continue
            if item.get("attempt") and item["attempt"] != original_attempt: continue
            content = item.get("content", item)
            content_pointer = pointer + ("/content" if "content" in item else "")
            # Exported text content is retained raw; do not invent JSON pointers into strings.
            if not isinstance(content, dict): continue
            for i, step in enumerate(content.get("steps", [])):
                if not isinstance(step, dict) or "action" not in step: continue
                rows.append({"kind": "planned", "source_relative": name,
                             "json_pointer": f"{content_pointer}/steps/{i}/action",
                             "evidence_pointer": f"{content_pointer}/steps/{i}",
                             "source_sha256": entry["decoded_sha256"],
                             "request_id": item.get("request_id", content.get("request_id")),
                             "action": step["action"], "receipt_status": invocation.get("status", item.get("receipt_status")),
                             # A saved response alone cannot establish controller acceptance.
                             # Explicitly mark rejected attempts; execution rows retain the
                             # evidence of which accepted actions actually ran.
                             "authorized_for_execution": False if invocation and
                                 (invocation.get("status") == "failed" or invocation.get("request_id") !=
                                  item.get("request_id", content.get("request_id"))) else None,
                             "representation": "exported" if "exported_model_actions" in roles else "native_response"})
    # Different exact files may contain duplicate representations of one decision.
    # Preserve every pointer, and mark equivalence rather than merging provenance away.
    for row in rows:
        row["action_fingerprint"] = digest(_json_bytes({k: row.get(k) for k in ("kind", "request_id", "action")}))
    return rows


def _references(run: dict, root: Path, names: set[str]) -> list[dict]:
    results = []
    original = run.get("output_dir")
    for key, value in (run.get("evidence") or {}).items():
        if not isinstance(value, str): continue
        path = Path(value)
        relative = value if not path.is_absolute() else None
        if path.is_absolute() and original:
            try: relative = path.relative_to(original).as_posix()
            except ValueError: pass
        if path.is_absolute():
            try: relative = path.relative_to(root).as_posix()
            except ValueError: pass
        matches = [n for n in names if relative and (n == relative or n == relative + ".gz" or n.startswith(relative.rstrip("/") + "/"))]
        # Historical report exports flatten evidence. An unambiguous basename is evidence,
        # but explicitly does not assert byte identity with an unavailable original.
        scope = "relative_path"
        if not matches:
            matches = [n for n in names if PurePosixPath(_semantic_name(n)).name == path.name]
            scope = "flattened_name_only_unverified_original_identity"
        results.append({"key": key, "original_reference": value, "archived_candidates": matches,
                        "status": "PRESENT" if matches else "MISSING_OR_EXTERNAL", "mapping_scope": scope})
    return results


def archive_run(run_dir: Path | str, archive_root: Path | str = DEFAULT_ARCHIVE_ROOT, *, api_id: str,
                run_id: str, condition: str, expected_clip_id: int | None = None,
                extra_files: dict[str, Path] | None = None, max_file_bytes: int = 64 * 1024 * 1024,
                max_decoded_file_bytes: int | None = None) -> dict:
    """Archive one completed, failed, interrupted or blocked V2D attempt, without inference.

    ``api_id`` labels the actual provider/account route without credentials. It is not
    a model identity claim. ``extra_files`` explicitly imports known report exports;
    never automatically follow absolute paths from run.json. A new attempt directory
    is always allocated, so retries cannot replace historical evidence.
    """
    api_id, run_id, condition = (_slug(api_id, "api_id"), _slug(run_id, "run_id"), _slug(condition, "condition"))
    root, destination = _safe_path(Path(run_dir)), _safe_path(Path(archive_root))
    if root == destination or destination.is_relative_to(root):
        raise ValueError("Archive destination must not be inside the source run")
    if root.exists() and not root.is_dir(): raise ValueError("Source run must be a directory")
    if max_file_bytes < 1: raise ValueError("max_file_bytes must be positive")
    if max_decoded_file_bytes is None:
        max_decoded_file_bytes = max_file_bytes
    if max_decoded_file_bytes < 1:
        raise ValueError("max_decoded_file_bytes must be positive")
    candidates, excluded = _discover(root, extra_files or {})
    files, documents, payloads, warnings = [], {}, {}, []
    for relative, path in candidates:
        semantic = _semantic_name(relative)
        if Path(semantic).suffix.lower() not in TEXT_SUFFIXES:
            excluded.append({"source_relative": relative, "bytes": path.stat().st_size, "reason": "non_evidence_binary_or_source_file"})
            continue
        size = path.stat().st_size
        if size > max_file_bytes:
            excluded.append({"source_relative": relative, "bytes": size, "reason": "file_exceeds_archive_limit"})
            continue
        raw = path.read_bytes()
        # Cap decompression to avoid untrusted gzip expansion or accidental huge evidence.
        if relative.endswith(".gz"):
            import io
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                decoded = gz.read(max_decoded_file_bytes + 1)
            if len(decoded) > max_decoded_file_bytes:
                excluded.append({"source_relative": relative, "reason": "decoded_file_exceeds_archive_limit"})
                continue
        else: decoded = raw
        _secret_check(decoded)
        value = _parse(decoded, semantic) if Path(semantic).suffix in {".json", ".jsonl"} else None
        roles = _roles(relative)
        # Native material and source-history routes use their own retained
        # report schemas. Availability never changes PASS/FAIL/N/A values.
        if (PurePosixPath(semantic).name == 'result.json' and isinstance(value, dict)
                and value.get('is_astra_evaluation') is True and value.get('status') == 'COMPLETED'
                and isinstance(value.get('parameters'), dict)
                and isinstance(value.get('task'), dict)
                and value['task'].get('outcome') in {'PASS', 'FAIL'} and value['task'].get('checks')):
            roles += ['verification', 'task_checker']
        if (PurePosixPath(semantic).name == 'sign_history_amplitude_candidate.json' and isinstance(value, dict)
                and value.get('schema') in {'sign_history_amplitude.v1', 'sign_history_amplitude.v2'}
                and value.get('status') in {'PASS', 'FAIL'} and value.get('criterion_sha256')
                and value.get('checks') and value.get('evidence')):
            roles.append('persona_checker')
        if PurePosixPath(semantic).name == "verification.json" and isinstance(value, dict):
            component_checker = value.get('task_checker')
            if (value.get('status') == 'EXECUTED'
                    and isinstance(value.get('parameters'), dict)
                    and value['parameters'].get('mode') == 'astra'
                    and isinstance(value.get('source_sample'), dict)
                    and isinstance(component_checker, dict)
                    and component_checker.get('outcome') in {'PASS', 'FAIL'}
                    and component_checker.get('checks')):
                # Food components embed the unchanged task checker here.
                # Designed A/B preferences must not become source-persona evidence.
                roles.append('task_checker')
                authored = value.get('persona_checker')
                if (isinstance(authored, dict)
                        and authored.get('source') == 'designed_explicit_preference_not_source_identity'
                        and authored.get('outcome') in {'PASS', 'FAIL'}):
                    roles.append('authored_persona_checker')
            scoring = value.get("scoring")
            if isinstance(scoring, dict) and scoring.get("outcome") in {"PASS", "FAIL"} and scoring.get("checks"):
                roles.append("task_checker")
            elif (isinstance(scoring, dict) and scoring.get('version') == 'AUTSL-TREE211-SOURCE-MANUAL-DEVELOPMENT-1'
                    and scoring.get('outcome') in {'PASS', 'FAIL'}
                    and isinstance(scoring.get('final_form_terms'), dict) and scoring['final_form_terms']
                    and isinstance(scoring.get('physical'), dict)):
                # The frozen development TREE producer names its measured
                # manual terms explicitly; keep its original schema/verdict.
                roles.append('task_checker')
            # Full-G1 ARCTIC embeds its original measured checker here, with a
            # different schema from sign components. This records evidence
            # availability, including FAIL, without changing the verdict.
            checker = value.get("checker")
            if (value.get("schema_version") == "arctic.full_g1_astra_execution/1"
                    and isinstance(checker, dict)
                    and checker.get("task_outcome") in {"PASS", "FAIL"}
                    and checker.get("checks") and isinstance(checker.get("checker_input"), dict)):
                roles.append("task_checker")
        compressed = not relative.endswith(".gz") and ("measured_trace" in roles or len(raw) > 256 * 1024)
        stored = gzip.compress(raw, mtime=0) if compressed else raw
        archive_relative = "files/" + relative + (".gz" if compressed else "")
        if archive_relative in payloads: raise ValueError("Duplicate archive evidence destination")
        payloads[archive_relative] = stored
        files.append({"source_relative": relative, "original_path": str(path), "archive_relative": archive_relative,
                      "source_sha256": digest(raw), "decoded_sha256": digest(decoded), "stored_sha256": digest(stored),
                      "source_bytes": len(raw), "decoded_bytes": len(decoded), "stored_bytes": len(stored),
                      "encoding": "gzip_added" if compressed else ("gzip_original" if relative.endswith(".gz") else "identity"),
                      "roles": roles})
        if Path(semantic).suffix in {".json", ".jsonl"}:
            documents[relative] = value
            if documents[relative] is None:
                warnings.append({"source_relative": relative, "reason": "invalid_or_partial_json_preserved_exactly"})
    run = documents.get("run.json")
    if not isinstance(run, dict): run = {}
    if run.get("subtask") not in {None, "v2d"}: raise ValueError("Input is not a V2D run")
    clip_id = run.get("clip_id", expected_clip_id)
    if isinstance(clip_id, bool) or not isinstance(clip_id, int) or clip_id < 1:
        raise ValueError("A positive actual or expected clip_id is required")
    if expected_clip_id is not None and clip_id != expected_clip_id: raise ValueError("Run clip_id does not match expected clip_id")
    provider = _provider(documents)
    _secret_check(_json_bytes(provider))
    original_attempt = Path(run["output_dir"]).name if run.get("output_dir") else root.name
    actions = _action_index(documents, files, clip_id, original_attempt)
    role_counts = Counter(role for entry in files for role in entry["roles"])
    refs = _references(run, root, set(documents) | {f["source_relative"] for f in files})
    required = ("run", "model_response", "inference_receipt", "model_request", "execution_events", "measured_trace", "verification", "task_checker", "persona_checker", "criteria", "profile_context", "configuration")
    not_applicable = []
    if (run.get("valid_executions", 0) > 0 and run.get("persona_success") is None
            and isinstance(run.get("metrics"), dict) and run["metrics"].get("valid_persona_executions") == 0
            and not str(run["metrics"].get("source_persona", "")).startswith("PENDING_")):
        # An explicitly task-only result needs no nonexistent persona checker.
        # N/A is retained in the archive and cannot turn into a persona PASS.
        not_applicable.append("persona_checker")
    missing = [role for role in required if role not in not_applicable and not role_counts[role]]
    # A shared criteria catalog can also be a checker input. Its exclusion must
    # remain visible even when another criteria document satisfies role coverage.
    missing.extend("excluded_evidence:" + item["source_relative"] for item in excluded
                   if item["reason"] == "external_resource_file_symlink_not_followed"
                   and item["roles"] != ["supporting_evidence"]
                   and item.get('explicit_supplement') not in {f['source_relative'] for f in files})
    if provider["backend"] == "api" and not role_counts["raw_provider_response"]:
        missing.append("raw_provider_response")
    if provider["model"] == "unknown": missing.append("model_configuration")
    missing.extend("referenced_evidence:" + r["key"] for r in refs if r["status"] != "PRESENT")
    if warnings: missing.append("parseable_json_evidence")
    if any("limit" in item["reason"] for item in excluded): missing.append("oversize_evidence_not_archived")
    valid = run.get("valid_executions", 0)
    has_activity = bool(actions) or any(role_counts[role] for role in (
        "model_response", "raw_provider_response", "inference_receipt", "provider_events", "measured_trace"))
    status = "ARCHIVED" if not missing and run.get("execution_status") == "EXECUTED" else ("PARTIAL" if has_activity or valid else "NOT_RUN")
    action_data = b"".join((json.dumps(a, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode() for a in actions)
    payloads["actions.jsonl"] = action_data
    manifest = {
        "schema_version": SCHEMA_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "api_id": api_id, "provider": provider, "run_id": run_id, "clip_id": clip_id, "condition": condition,
        "source_run_dir": str(root), "original_attempt": original_attempt, "status": status,
        "run_status": run.get("status", "MISSING_RUN_RECORD"), "execution_status": run.get("execution_status", "UNKNOWN"),
        "valid_executions": valid, "task_success": run.get("task_success"), "persona_success": run.get("persona_success"),
        "physical_quality": run.get("physical_quality"), "code": run.get("code"), "source_binding": run.get("source_binding"),
        "failure_reason": run.get("failure_reason"), "files": files, "excluded": excluded, "missing_evidence": missing,
        "warnings": warnings, "evidence_references": refs, "role_counts": dict(role_counts),
        "size_limits": {"stored_source_file_bytes": max_file_bytes, "decoded_file_bytes": max_decoded_file_bytes},
        "not_applicable_evidence": not_applicable,
        "actions_index": {"path": "actions.jsonl", "sha256": digest(action_data), "rows": len(actions),
                          "counts": dict(Counter(a["kind"] for a in actions)),
                          "meaning": "Exact native action values with file/hash/JSON pointers. Duplicate representations retained; rows are not an action-execution count."},
        "reanalysis": {"measured_trace_available": bool(role_counts["measured_trace"]),
                       "instruction": "Verify hashes, load archived trace/config/profile and run a specified compatible checker into a NEW analysis directory. Missing trace or checker inputs can prevent re-scoring; no model rerun is implied.",
                       "scope": "Evidence availability is separate from task/persona success and physical validity."},
    }
    _secret_check(_json_bytes(manifest))
    parent = destination / api_id / _model_slug(provider["model"]) / run_id / f"clip{clip_id:04d}" / condition
    _safe_path(parent).mkdir(parents=True, exist_ok=True)
    # Lock protects immutable numeric attempts across independent batch finalizers.
    import fcntl
    with _safe_path(parent / ".archive.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        numbers = [int(p.name[7:]) for p in parent.iterdir() if p.name.startswith("attempt") and p.name[7:].isdigit()]
        attempt = f"attempt{max(numbers, default=0) + 1:04d}"
        target = parent / attempt
        manifest["attempt"] = attempt
        temporary = Path(tempfile.mkdtemp(prefix=".archive-tmp-", dir=parent))
        try:
            for relative, data in payloads.items():
                p = temporary / _relative(relative)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            manifest_data = _json_bytes(manifest)
            (temporary / "manifest.json").write_bytes(manifest_data)
            (temporary / "manifest.sha256").write_text(digest(manifest_data) + "  manifest.json\n")
            verify_archive(temporary)
            temporary.rename(target)
        except BaseException:
            shutil.rmtree(temporary)
            raise
    return {"archive_dir": str(target), "manifest_path": str(target / "manifest.json"), "status": status,
            "missing_evidence": missing, "clip_id": clip_id, "actions_index_rows": len(actions)}


def _pointer(document: Any, pointer: str) -> Any:
    if not pointer: return document
    value = document
    for part in pointer.lstrip("/").split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


class ActionArchive:
    """Read-only exact evidence access for an explicitly selected offline checker."""
    def __init__(self, path: Path, manifest: dict):
        self.path, self.manifest = path, manifest
        self.files = {entry["source_relative"]: entry for entry in manifest["files"]}

    def read_bytes(self, source_relative: str, *, decoded: bool = True) -> bytes:
        entry = self.files[_relative(source_relative)]
        data = _safe_path(self.path / _relative(entry["archive_relative"])).read_bytes()
        if entry["encoding"] == "gzip_added" or decoded and entry["encoding"] == "gzip_original":
            data = gzip.decompress(data)
        return data

    def read_json(self, source_relative: str) -> Any:
        return json.loads(self.read_bytes(source_relative))

    def actions(self) -> list[dict]:
        return [json.loads(line) for line in (self.path / "actions.jsonl").read_bytes().splitlines() if line.strip()]


def verify_archive(path: Path | str) -> dict:
    """Verify exact stored/source/decoded bytes and every normalized action pointer."""
    root = _safe_path(Path(path))
    raw = _safe_path(root / "manifest.json").read_bytes()
    expected_manifest = _safe_path(root / "manifest.sha256").read_text().split()[0]
    if digest(raw) != expected_manifest: raise ValueError("Archive manifest checksum mismatch")
    manifest = json.loads(raw)
    if manifest.get("schema_version") != SCHEMA_VERSION: raise ValueError("Unknown archive schema")
    archive = ActionArchive(root, manifest)
    entries = {}
    for entry in manifest["files"]:
        relative = _relative(entry["archive_relative"])
        if not relative.startswith("files/"): raise ValueError("Evidence path must lie under files/")
        stored = _safe_path(root / relative).read_bytes()
        if digest(stored) != entry["stored_sha256"]: raise ValueError("Stored evidence checksum mismatch")
        source = gzip.decompress(stored) if entry["encoding"] == "gzip_added" else stored
        decoded = gzip.decompress(source) if entry["encoding"] == "gzip_original" else source
        if digest(source) != entry["source_sha256"] or digest(decoded) != entry["decoded_sha256"]:
            raise ValueError("Original evidence checksum mismatch")
        entries[entry["source_relative"]] = entry
    action_data = _safe_path(root / "actions.jsonl").read_bytes()
    if digest(action_data) != manifest["actions_index"]["sha256"]: raise ValueError("Action index checksum mismatch")
    parsed = {}
    actions = archive.actions()
    if len(actions) != manifest["actions_index"]["rows"]: raise ValueError("Action index row count mismatch")
    for row in actions:
        name = row["source_relative"]
        if name not in entries or row["source_sha256"] != entries[name]["decoded_sha256"]:
            raise ValueError("Action provenance checksum mismatch")
        if name not in parsed: parsed[name] = _parse(archive.read_bytes(name), _semantic_name(name))
        if _pointer(parsed[name], row["json_pointer"]) != row["action"]: raise ValueError("Action index differs from exact source evidence")
    return {"status": "PASS", "files_verified": len(entries), "action_rows_verified": len(actions), "archive_status": manifest["status"]}


def load_archive(path: Path | str) -> ActionArchive:
    verify_archive(path)
    root = _safe_path(Path(path))
    return ActionArchive(root, json.loads((root / "manifest.json").read_bytes()))


def archive_inventory(path: Path | str) -> dict:
    """Verify one immutable attempt or every finalized attempt below an archive root."""
    root = _safe_path(Path(path))
    if not root.is_dir(): raise ValueError("Archive directory does not exist")
    if (root / "manifest.json").is_file():
        attempts = [root]
    else:
        attempts = []
        candidates = sorted((p for p in root.rglob("manifest.json")
            if not any(part.startswith(".") for part in p.relative_to(root).parts)),
            key=lambda p: (len(p.parts), str(p)))
        for candidate in candidates:
            # A stored source manifest is evidence inside an already discovered
            # attempt, not another archive. Still verify the outer attempt even
            # when its checksum is missing/corrupt; never silently skip damage.
            if not any(parent in candidate.parents for parent in attempts):
                attempts.append(candidate.parent)
    if not attempts: raise ValueError("No finalized action archives found")
    rows = []
    for attempt in attempts:
        verification = verify_archive(attempt)
        manifest = json.loads((attempt / "manifest.json").read_bytes())
        rows.append({"archive_dir": str(attempt), "api_id": manifest["api_id"],
                     "model": manifest["provider"]["model"], "run_id": manifest["run_id"],
                     "clip_id": manifest["clip_id"], "condition": manifest["condition"],
                     "attempt": manifest["attempt"], "status": manifest["status"],
                     "run_status": manifest["run_status"], "valid_executions": manifest["valid_executions"],
                     "task_success": manifest["task_success"], "persona_success": manifest["persona_success"],
                     "missing_evidence": manifest["missing_evidence"], "integrity": verification})
    return {"status": "PASS", "scope": "archive integrity, not task success or dataset readiness",
            "attempts_verified": len(rows), "archive_status_counts": dict(Counter(r["status"] for r in rows)),
            "attempts": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("archive", help="Import exact existing evidence; no model or simulator")
    archive.add_argument("--run-dir", required=True, type=Path)
    archive.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    archive.add_argument("--api-id", required=True)
    archive.add_argument("--run-id", required=True)
    archive.add_argument("--condition", required=True)
    archive.add_argument("--clip-id", type=int)
    archive.add_argument("--extra-file", action="append", default=[], metavar="NAME=PATH")
    archive.add_argument("--max-decoded-file-mib", type=int, default=64,
                         help="Explicit bounded allowance for a known compressed trace; stored files remain capped at 64 MiB")
    for command in ("verify", "inventory"):
        commands.add_parser(command).add_argument("--archive", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "archive":
            extras = {}
            for item in args.extra_file:
                name, sep, value = item.partition("=")
                if not sep or name in extras: raise ValueError("Extra files require distinct NAME=PATH arguments")
                extras[name] = Path(value)
            result = archive_run(args.run_dir, args.archive_root, api_id=args.api_id, run_id=args.run_id,
                                 condition=args.condition, expected_clip_id=args.clip_id, extra_files=extras,
                                 max_decoded_file_bytes=args.max_decoded_file_mib * 1024 * 1024)
        elif args.command == "verify": result = archive_inventory(args.archive)
        elif (args.archive / "manifest.json").is_file(): result = load_archive(args.archive).manifest
        else: result = archive_inventory(args.archive)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        # Exceptions are structural; never echo evidence values or secret matches.
        print(json.dumps({"status": "ARCHIVE_ERROR", "error": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

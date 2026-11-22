"""Hash-verified model rollout reporting without simulator or model imports.

Native usability and experiment success are distinct: a genuine model policy
error counts as a scored failure even if final cleanup happens to satisfy native
checks. Missing/invalid infrastructure evidence never becomes an ordinary zero.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import zipfile

FINAL = {"completed", "infra_error", "policy_error"}
STATUSES = FINAL | {"planned", "running"}
SCORE_NAMES = ("physics", "evaluation_fixture", "personalized_success", "process_valid", "faithful", "timeout")


class ReportValidationError(ValueError):
    """Evidence is inconsistent with its immutable plan or retained artifacts."""


def _fail(message):
    raise ReportValidationError(message)


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ReportValidationError(f"Cannot read JSON evidence {path}: {error}") from error


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan_fingerprint(plan):
    """Canonical plan ID: SHA256 of all fields except ``plan_id`` itself."""
    return hashlib.sha256(json.dumps({k: v for k, v in plan.items() if k != "plan_id"},
                                    sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _identity(row, expected, names, context):
    if not isinstance(row, dict):
        _fail(f"{context}: expected an identity object")
    for name in names:
        if row.get(name) != expected.get(name):
            _fail(f"{context}: {name} mismatch")


def _validate_plan(plan):
    if plan.get("schema_version") != 1 or plan.get("plan_id") != plan_fingerprint(plan):
        _fail("Plan fingerprint/schema mismatch")
    seeds = plan.get("protocol", {}).get("seeds")
    if (not isinstance(seeds, list) or len(seeds) != 10
            or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != 10):
        _fail("The release evaluation requires ten distinct nonnegative integer seeds")
    models = {m["alias"]: m for m in plan["models"]}
    tasks = {t["task_id"]: t for t in plan["tasks"]}
    if len(models) != len(plan["models"]) or not models:
        _fail("Duplicate or empty model aliases")
    if len(tasks) != len(plan["tasks"]) or set(tasks) != set(range(1, 101)):
        _fail("The release report requires exactly100 distinct task IDs1-100")
    for alias, model in models.items():
        if not all(isinstance(model.get(k), str) and model[k] for k in ("alias", "provider", "model")):
            _fail(f"Invalid model configuration {alias}")
    slots = set()
    attempts = {}
    for task in tasks.values():
        if not task["personas"] or len(set(task["personas"])) != len(task["personas"]):
            _fail("Empty or duplicate task personas")
    for attempt in plan["attempts"]:
        aid = attempt["attempt_id"]
        if not isinstance(aid, str) or not aid or Path(aid).name != aid or aid in (".", "..") or aid in attempts:
            _fail("Invalid or duplicate attempt ID")
        alias, number = attempt["model_alias"], attempt["task_id"]
        if alias not in models or number not in tasks:
            _fail("Attempt references an unknown task/model")
        task, model = tasks[number], models[alias]
        if (attempt["model"] != model["model"] or attempt["task_key"] != task["key"]
                or attempt["task_folder"] != task["folder"] or attempt["persona"] not in task["personas"]
                or type(attempt["seed"]) is not int or attempt["seed"] not in seeds):
            _fail("Attempt model/task/persona/seed mapping mismatch")
        slot = (alias, number, attempt["persona"], attempt["seed"])
        if slot in slots:
            _fail("Duplicate task/persona/seed/model slot")
        attempts[aid] = attempt
        slots.add(slot)
    expected = {(alias, number, p, seed) for alias in models for number, t in tasks.items()
                for p in t["personas"] for seed in seeds}
    if slots != expected:
        _fail("Plan omits or adds release task/persona/seed/model slots")
    return models, tasks, attempts


def _artifact_paths(folder, hashes):
    if not isinstance(hashes, dict):
        _fail("Status artifacts must be a relative path to SHA256 map")
    base = folder.resolve()
    files = {}
    for name, digest in hashes.items():
        path = Path(name)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            _fail(f"Artifact path must stay inside its attempt: {name}")
        path = (base / path).resolve()
        if not path.is_relative_to(base) or not path.is_file() or _digest(path) != digest:
            _fail(f"Artifact is missing, changed or outside attempt: {name}")
        files[path] = digest
    return files


def _reference(value, folder, receipt, files, digest=None):
    """Resolve broker references while requiring status-level artifact coverage."""
    path = Path(value)
    candidates = [path.resolve()] if path.is_absolute() else [(folder / path).resolve(), (receipt.parent / path).resolve()]
    candidates = [p for p in candidates if p in files and (digest is None or files[p] == digest)]
    if len(set(candidates)) != 1:
        _fail(f"Broker reference is not uniquely covered by artifact hashes: {value}")
    return candidates[0]


def _model_calls(plan, attempt, model, folder, files, outcome_status):
    receipts = []
    ids = set()
    for path in sorted(files):
        if not path.name.endswith(".receipt.json"):
            continue
        receipt = _read(path)
        if receipt.get("schema") != "persona_robot_bench.official_model_inference/1":
            continue
        _identity(receipt, model, ("provider", "model"), "Provider receipt")
        if receipt.get("transport") != "official_https_json":
            _fail("Model evidence must be an official HTTPS provider receipt")
        request = _read(_reference(receipt["request_file"], folder, path, files, receipt["request_file_sha256"]))
        rid = receipt.get("request_id")
        if not isinstance(rid, str) or not rid or rid in ids or request.get("request_id") != rid:
            _fail("Missing, duplicated or mismatched RPC request identity")
        if request.get("expected_model") != model["model"]:
            _fail("RPC request model differs from the model being evaluated")
        if request.get("episode_id") != attempt["attempt_id"] or request.get("task", {}).get("key") != attempt["task_key"]:
            _fail("RPC request belongs to a different episode/task")
        effort = plan["protocol"].get("effort")
        if request.get("expected_reasoning_effort") != effort or receipt.get("reasoning_effort") != effort:
            _fail("Inference effort differs from the frozen plan")
        for binding in (request.get("model_benchmark"), request.get("benchmark_binding")):
            if binding is not None:
                _identity(binding, {**attempt, "plan_id": plan["plan_id"]},
                          ("plan_id", "attempt_id", "model_alias", "task_id", "persona", "seed"), "RPC binding")
        raw_artifacts = {}
        for name, artifact in receipt.get("artifacts", {}).items():
            raw_artifacts[name] = _reference(artifact["path"], folder, path, files, artifact["sha256"])
        if not receipt.get("artifacts"):
            _fail("Inference receipt does not preserve its actual HTTP artifacts")
        from .model_providers import build_payload, profile_config, _decode_body
        try:
            profile = receipt.get("profile")
            config = profile_config(profile)
            endpoint, payload = build_payload(request, profile,
                max_output_tokens=plan["protocol"].get("max_output_tokens", 32768))
        except Exception as error:
            raise ReportValidationError(f"Cannot verify provider request contract: {error}") from error
        if (config["provider"] != model["provider"] or config["model"] != model["model"]
                or receipt.get("endpoint") != endpoint
                or "provider_request" not in raw_artifacts
                or _read(raw_artifacts["provider_request"]) != payload):
            _fail("Preserved official endpoint/request payload differs from its RPC/plan")
        canonical_request = (json.dumps(request, sort_keys=True, allow_nan=False) + "\n").encode()
        if receipt.get("request_sha256") != hashlib.sha256(canonical_request).hexdigest():
            _fail("Canonical provider request identity differs from its RPC")
        successful_http = any(type(a.get("http_status")) is int and 200 <= a["http_status"] < 300
                              for a in receipt.get("attempts", []))
        candidates = sorted((name, p) for name, p in raw_artifacts.items() if name.startswith("provider_response_"))
        if successful_http and not candidates:
            _fail("Actual inference call lacks a preserved provider response")
        if receipt.get("status") == "ok":
            response = _read(_reference(receipt["response_file"], folder, path, files, receipt["response_sha256"]))
            if response.get("request_id") != rid or response.get("model") != model["model"]:
                _fail("RPC response differs from its model/request")
            if not successful_http:
                _fail("Successful inference receipt lacks an HTTP success")
            try:
                decoded, metadata = _decode_body(model["provider"], _read(candidates[-1][1]), request)
            except Exception as error:
                raise ReportValidationError(f"Preserved HTTP body cannot produce the accepted RPC response: {error}") from error
            if decoded != response or any(metadata.get(key) != receipt.get(key) for key in
                    ("model_actual", "provider_response_id", "finish_reason", "usage")):
                _fail("Preserved provider response differs from accepted RPC response/model")
        elif receipt.get("status") != "error":
            _fail("Unknown inference receipt status")
        elif receipt.get("kind") not in ("policy", "infrastructure"):
            _fail("Inference error lacks its policy/infrastructure classification")
        elif receipt.get("kind") == "policy":
            from .model_providers import InferenceError, POLICY_ERRORS
            if not successful_http:
                _fail("A provider policy error requires a retained HTTP success response")
            try:
                _decode_body(model["provider"], _read(candidates[-1][1]), request)
            except InferenceError as error:
                if error.kind not in POLICY_ERRORS or receipt.get("error_kind") != error.kind:
                    _fail("Claimed policy error differs from the preserved provider response")
            except Exception as error:
                raise ReportValidationError(f"Unverifiable provider policy failure: {error}") from error
            else:
                _fail("Claimed provider policy error decodes as a valid model response")
        if receipt.get("status") == "error" and outcome_status == "completed":
            _fail("Completed model episode contains an unresolved inference error")
        if receipt.get("kind") == "infrastructure" and outcome_status == "policy_error":
            _fail("Infrastructure inference errors cannot become scored policy failures")
        if successful_http:
            if receipt.get("status") == "ok" and not receipt.get("model_actual"):
                _fail("Successful model HTTP evidence lacks its actual model identity")
            receipts.append({"request_id": rid, "receipt": str(path), "provider": model["provider"],
                             "model": model["model"], "model_actual": receipt.get("model_actual"),
                             "status": receipt["status"], "usage": receipt.get("usage"),
                             "finish_reason": receipt.get("finish_reason"), "kind": receipt.get("kind"),
                             "error_kind": receipt.get("error_kind")})
        ids.add(rid)
    return receipts


def _episode_header(path):
    """Read only the native NPZ Unicode header, never unpickle trajectory data."""
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("__header__.npy")
            if info.file_size > 16 * 1024 ** 2:
                _fail("Native episode header is unexpectedly large")
            raw = archive.read(info)
            if raw[:6] != b"\x93NUMPY" or raw[6] not in (1, 2, 3):
                _fail("Invalid native episode header array")
            size = 2 if raw[6] == 1 else 4
            length = struct.unpack("<H" if size == 2 else "<I", raw[8:8 + size])[0]
            start = 8 + size
            header = ast.literal_eval(raw[start:start + length].decode("utf8" if raw[6] == 3 else "latin1"))
            dtype = header["descr"]
            if header["shape"] != () or dtype[:2] not in ("<U", ">U"):
                _fail("Native episode metadata must be scalar Unicode")
            result = json.loads(raw[start + length:].decode("utf-32-le" if dtype[0] == "<" else "utf-32-be").rstrip("\0"))
            if not {"time.npy", "robot__joint_positions.npy"}.issubset(archive.namelist()):
                _fail("Native episode lacks its time/robot trajectory")
    except (OSError, ValueError, KeyError, IndexError, struct.error, zipfile.BadZipFile) as error:
        raise ReportValidationError(f"Invalid native recording {path}: {error}") from error
    if result.get("format") != "persona_robot_bench.episode/1" or not isinstance(result.get("meta"), dict):
        _fail("Native recording format mismatch")
    return result


def _native_scores(plan, attempt, folder, files, status):
    result_path, episode_path = (folder / "result.json").resolve(), (folder / "episode.npz").resolve()
    if result_path not in files or episode_path not in files:
        _fail("A scored physical completion requires hashed result.json and episode.npz")
    result, header = _read(result_path), _episode_header(episode_path)
    if result.get("format") != "persona_robot_bench.result/1" or header.get("outcome") != result:
        _fail("Native result and preserved episode outcome disagree")
    binding = {**attempt, "plan_id": plan["plan_id"]}
    fields = ("plan_id", "attempt_id", "model_alias", "task_id", "task_key", "task_folder", "persona", "seed")
    _identity(result.get("model_benchmark", {}), binding, fields, "Native result binding")
    _identity(header["meta"].get("model_benchmark", {}), binding, fields, "Native trajectory binding")
    expected = {"task": attempt["task_key"], "persona": attempt["persona"], "seed": attempt["seed"],
                "policy": "external", "conditioning": "structured", "track": "skill", "physics": True,
                "scope": "runtime"}
    for evidence in (result, header["meta"]):
        _identity(evidence, expected, tuple(expected), "Native episode")
    if result.get("episode_id") != header["meta"].get("episode_id"):
        _fail("Native result/recording episode IDs differ")
    scores = {"physics": result["physics"], "evaluation_fixture": bool(result.get("evaluation_fixture")),
              "personalized_success": result.get("outcome", {}).get("personalized_success"),
              "process_valid": result.get("process", {}).get("validity"),
              "faithful": result.get("execution", {}).get("faithful"), "timeout": result.get("timeout")}
    if any(type(scores[name]) is not bool for name in SCORE_NAMES) or scores["evaluation_fixture"]:
        _fail("Synthetic or incomplete native score is not physical model evidence")
    if status.get("status") == "completed" or status.get("scores") is not None:
        _identity(status.get("scores") or {}, scores, SCORE_NAMES, "Status/native scores")
    scores["process_preference_success"] = result.get("process", {}).get("preference_success")
    scores["controller_error"] = (result.get("controller") or {}).get("error")
    scores["native_usable"] = scores["personalized_success"] and scores["faithful"]
    scores["strict_success"] = (scores["native_usable"] and scores["process_valid"]
                                and not scores["timeout"] and not scores["controller_error"])
    return scores


def build_report(plan, out):
    """Validate a fixed100-task plan and return separate per-model coverage/rates.

    Only completed and evidenced policy_error slots are scored. Infra, missing,
    planned and running slots keep both full100 macro and micro rates null.
    """
    models, tasks, attempts = _validate_plan(plan)
    out = Path(out)
    unexpected = [p for p in out.glob("*/status.json") if p.parent.name not in attempts]
    if unexpected:
        _fail(f"Unplanned/duplicate attempt directories: {unexpected}")
    rows, used_requests = [], {}
    for aid, attempt in attempts.items():
        folder = out / aid
        path = folder / "status.json"
        row = {**attempt, "status": "missing", "scored": False, "success": None,
               "native_scores": None, "model_api_calls": 0, "receipts": []}
        if path.exists():
            status = _read(path)
            expected = {**attempt, "plan_id": plan["plan_id"]}
            _identity(status, expected, ("plan_id", "attempt_id", "model_alias", "task_id", "persona", "seed"), "Attempt status")
            if status.get("status") not in STATUSES:
                _fail(f"Unknown attempt status: {status.get('status')}")
            for key in ("model", "task_key", "task_folder"):
                if key in status and status[key] != expected[key]:
                    _fail(f"Attempt status {key} mismatch")
            row.update(status=status["status"], error=status.get("error"), reason=status.get("reason"))
            if status["status"] in FINAL:
                files = _artifact_paths(folder, status.get("artifacts", {}))
                receipts = _model_calls(plan, attempt, models[attempt["model_alias"]], folder, files, status["status"])
                if type(status.get("model_api_calls")) is not int or status["model_api_calls"] != len(receipts):
                    _fail("Claimed model_api_calls disagrees with retained actual HTTP evidence")
                for receipt in receipts:
                    rid = receipt["request_id"]
                    if rid in used_requests and used_requests[rid] != aid:
                        _fail("One model request/receipt was reused for multiple attempts")
                    used_requests[rid] = aid
                row.update(model_api_calls=len(receipts), receipts=receipts)
                if status["status"] in ("completed", "policy_error") and any(r.get("kind") == "infrastructure" for r in receipts):
                    _fail("Infrastructure inference errors cannot be scored as policy completions")
                if status["status"] == "completed" and any(r["status"] != "ok" for r in receipts):
                    _fail("Completed model episode contains an unresolved inference error")
                if status["status"] in ("completed", "policy_error"):
                    if not receipts:
                        _fail("A scored model attempt requires a verifiable real inference call")
                    if status["status"] == "completed" or (folder / "result.json").exists():
                        row["native_scores"] = _native_scores(plan, attempt, folder, files, status)
                    row["scored"] = True
                    row["success"] = (row["native_scores"]["strict_success"] if status["status"] == "completed" else False)
        rows.append(row)
    per_model = []
    for alias, model in models.items():
        selected = [r for r in rows if r["model_alias"] == alias]
        task_rows = []
        for number, task in sorted(tasks.items()):
            persona_rows = []
            for persona in task["personas"]:
                trials = [r for r in selected if r["task_id"] == number and r["persona"] == persona]
                scored = [r for r in trials if r["scored"]]
                complete = len(scored) == 10
                successes = sum(r["success"] is True for r in scored)
                components = {}
                for name in ("personalized_success", "faithful", "process_valid", "timeout", "controller_error", "native_usable", "strict_success"):
                    observed = [r["native_scores"][name] for r in trials if r["native_scores"] is not None]
                    if name == "controller_error":
                        observed = [bool(value) for value in observed]
                    components[name] = {"true": sum(v is True for v in observed), "observed": len(observed)}
                persona_rows.append({"persona": persona, "expected_attempts": 10, "scored_attempts": len(scored),
                    "successes": successes, "complete": complete, "success_rate": successes / 10 if complete else None,
                    "observed_scored_success_rate": successes / len(scored) if scored else None,
                    "statuses": {s: sum(r["status"] == s for r in trials) for s in sorted(STATUSES | {"missing"})},
                    "components": components})
            complete = all(p["complete"] for p in persona_rows)
            task_rows.append({"task_id": number, "task_key": task["key"], "task_folder": task["folder"],
                "personas": persona_rows, "complete": complete,
                "success_rate": sum(p["success_rate"] for p in persona_rows) / len(persona_rows) if complete else None})
        covered = [t for t in task_rows if t["complete"]]
        scored = [r for r in selected if r["scored"]]
        successes = sum(r["success"] is True for r in scored)
        complete = len(covered) == 100
        per_model.append({**model, "complete": complete, "expected_tasks": 100, "covered_tasks": len(covered),
            "expected_personas": sum(len(t["personas"]) for t in tasks.values()),
            "covered_personas": sum(p["complete"] for t in task_rows for p in t["personas"]),
            "expected_attempts": len(selected), "scored_attempts": len(scored), "successes": successes,
            "statuses": {s: sum(r["status"] == s for r in selected) for s in sorted(STATUSES | {"missing"})},
            "model_api_calls": sum(r["model_api_calls"] for r in selected),
            "macro_success_rate_100_tasks": sum(t["success_rate"] for t in covered) / 100 if complete else None,
            "micro_success_rate_all_planned": successes / len(selected) if complete else None,
            "covered_subset_task_macro_success_rate": sum(t["success_rate"] for t in covered) / len(covered) if covered else None,
            "observed_scored_trial_success_rate": successes / len(scored) if scored else None,
            "tasks": task_rows})
    return {"schema": "persona_robot_bench.model_evaluation_report/1", "plan_id": plan["plan_id"],
        "source": plan["source"], "protocol": plan["protocol"], "models": per_model, "attempts": rows,
        "metric": "physical nonfixture personalized_success AND process_valid AND faithful AND NOT timeout AND NOT controller_error; evidenced policy_error is a scored failure",
        "aggregation": "mean over100 tasks(mean over authored personas(successes/10))",
        "notes": ["Primary success requires physical nonfixture runtime evidence, personalized_success, process validity, faithful execution, no timeout and no controller error.",
            "Native usable=personalized_success AND execution.faithful is an auxiliary diagnostic, not the primary rate.",
            "Policy-error trials with an actual verified model HTTP call remain scored failures even when cleanup passes native checks.",
            "Missing, running and infrastructure-error slots are explicit; neither full100 macro nor full-denominator micro is published until every slot is scored.",
            "Covered-subset and observed-scored rates are labelled partial and must not be reported as the full100 benchmark rate.",
            "Process/timeout/controller flags may overlap native success and are diagnostic components, not an exclusive failure partition.",
            "Model identities and plans remain separate; successful scripted or historical runs cannot fill this model's trial slots."]}


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_report(report, destination):
    """Write JSON, persona CSV and a compact model/coverage Markdown table."""
    directory = Path(destination)
    paths = {"json": directory / "report.json", "csv": directory / "personas.csv", "markdown": directory / "report.md"}
    _atomic_text(paths["json"], json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    columns = ["model_alias", "provider", "model", "task_id", "task_folder", "persona", "scored_attempts",
               "expected_attempts", "successes", "success_rate", "complete", "infra_error", "policy_error", "missing", "running",
               "native_observed", "goal_true", "process_valid_true", "faithful_true", "timeout_true", "controller_error_true", "native_usable_true"]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for model in report["models"]:
        for task in model["tasks"]:
            for persona in task["personas"]:
                row = {"model_alias": model["alias"], "provider": model["provider"], "model": model["model"],
                       "task_id": task["task_id"], "task_folder": task["task_folder"],
                       **{k: persona[k] for k in ("persona", "scored_attempts", "expected_attempts", "successes", "success_rate", "complete")},
                       **{k: persona["statuses"][k] for k in ("infra_error", "policy_error", "missing", "running")},
                       "native_observed": persona["components"]["personalized_success"]["observed"],
                       "goal_true": persona["components"]["personalized_success"]["true"],
                       **{k + "_true": persona["components"][k]["true"] for k in
                          ("process_valid", "faithful", "timeout", "controller_error", "native_usable")}}
                writer.writerow(row)
    _atomic_text(paths["csv"], stream.getvalue())
    lines = ["# Model rollout evaluation", "", "| Model | Tasks covered | Trials scored | Successes | Full100 macro | Full-plan micro | Infra | Policy error |",
             "|---|---|---|---|---|---|---|---|"]
    for model in report["models"]:
        def rate(value):
            return "pending" if value is None else f"{100 * value:.2f}%"
        lines.append(f"| {model['alias']} ({model['model']}) | {model['covered_tasks']}/100 | {model['scored_attempts']}/{model['expected_attempts']} | {model['successes']} | {rate(model['macro_success_rate_100_tasks'])} | {rate(model['micro_success_rate_all_planned'])} | {model['statuses']['infra_error']} | {model['statuses']['policy_error']} |")
    lines += ["", *["- " + note for note in report["notes"]]]
    _atomic_text(paths["markdown"], "\n".join(lines) + "\n")
    return {k: str(v) for k, v in paths.items()}

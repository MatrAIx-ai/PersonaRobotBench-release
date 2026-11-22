"""Frozen information-sufficiency studies for user-profile persona inference.

Keep private latent preferences separate from what public evidence identifies.
Model settings and completed predictions remain fixed across transport recovery.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .context_study import _load_study, _select
from .editor_study import _lock, _ram_guard, _write, _write_rows, _rows
from .memory import build_inference_request, infer_preferences
from .memory_pipeline import build_legacy_handoff, file_hash, json_hash, read_json
from .profile_information import CONDITIONS, transform_profile
from .profile_information_metrics import score, summarize

VERSION = "profile-information-study/1.0"
RETRYABLE = {"cli_failed", "timeout", "network_error", "provider_unavailable", "rate_limit", "io_error"}
FATAL = {"quota_exhausted", "authentication", "routing", "invalid_schema", "request_rejected",
         "configuration", "invalid_cache", "launch_budget", "missing_credentials"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def implementation_hashes():
    root = Path(__file__).parent
    names = ("information_study.py", "profile_information.py", "profile_information_metrics.py",
             "memory.py", "memory_astra.py", "memory_pipeline.py", "context_study.py",
             "profile_editor.py", "profile_editor_astra.py", "editor_study.py", "study_analysis.py")
    return {name: file_hash(root / name) for name in names}


def prepare(source_study, output_dir, *, selection_size=8, seed=20261105,
            conditions=CONDITIONS, exclude_user_ids=(), variants=(0, 1, 2)):
    if type(seed) is not int:
        raise ValueError("Selection seed must be an integer")
    conditions, variants = tuple(conditions), tuple(variants)
    if not conditions or len(set(conditions)) != len(conditions) or set(conditions)-set(CONDITIONS):
        raise ValueError("Select distinct supported conditions")
    if not variants or any(type(v) is not int or v < 0 for v in variants):
        raise ValueError("Select nonnegative integer wording variants")
    exclusions = set(exclude_user_ids)
    if any(not isinstance(u, str) or not u for u in exclusions):
        raise ValueError("Excluded user IDs must be nonempty strings")
    source_manifest, pairs = _load_study(source_study)
    eligible = [(q,c) for q,c in pairs if c["user_id"] not in exclusions]
    selected, selection = _select(eligible, selection_size, seed, 0, 1, ("context_default",))
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Preparation output must be empty")
    queries, contracts, requests, audits = [], [], [], []
    for index, (base, contract) in enumerate(selected):
        variant = variants[index % len(variants)]
        for condition in conditions:
            query, private, audit = transform_profile(base, contract, condition, variant=variant)
            # Query metadata never enters build_inference_request.
            identifier = f"information-{index:06d}-{condition}"
            query["query_id"] = private["query_id"] = identifier
            query["condition"] = private["condition"] = condition
            query["template_variant"] = private["template_variant"] = variant
            request = build_inference_request(query["evidence"], query["instruction"])
            queries.append(query); contracts.append(private)
            requests.append({"query_id": identifier, "request": request, "request_sha256": json_hash(request)})
            audits.append({"query_id": identifier, "audit": audit})
    files = {"public/queries.jsonl": queries, "private/contracts.jsonl": contracts,
             "public/mapper_requests.jsonl": requests, "private/authoring_audits.jsonl": audits}
    for name, rows in files.items():
        _write_rows(root/name, rows)
    _write(root/"private/selection.json", selection)
    manifest = {"protocol": VERSION, "frozen_before_inference": True, "target": "accuracy_on_answerable_profiles",
        "desired_answerable_accuracy": 0.75, "target_is_not_an_observed_result": True,
        "users": len(selected), "queries": len(queries), "conditions": list(conditions),
        "variants": list(variants), "seed": seed,
        "source_manifest_sha256": json_hash(source_manifest),
        "source_cohort_sha256": source_manifest.get("source_cohort_sha256"),
        "source_users": source_manifest["users"], "excluded_users": len(exclusions),
        "excluded_user_ids_sha256": json_hash(sorted(exclusions)),
        "selection_summary": {k:selection[k] for k in ("method", "global_strata", "selection_size")},
        "implementation_sha256": implementation_hashes(), "input_modality": "text",
        "new_robot_executions": 0, "new_simulator_runs": 0,
        "files": {name:file_hash(root/name) for name in (*files, "private/selection.json")},
        "scoring": "Answerable accuracy excludes insufficient-evidence cases; latent recovery and clarification are reported separately",
        "data_note": "Source-derived profiles remain local research artifacts under upstream terms"}
    _write(root/"manifest.json", manifest)
    return manifest


def _load(study_dir):
    root = Path(study_dir)
    manifest = read_json(root/"manifest.json")
    if manifest.get("protocol") != VERSION or manifest["implementation_sha256"] != implementation_hashes():
        raise ValueError("Frozen study implementation changed; prepare a new study")
    expected = {"public/queries.jsonl", "private/contracts.jsonl", "public/mapper_requests.jsonl",
                "private/authoring_audits.jsonl", "private/selection.json"}
    if set(manifest["files"]) != expected:
        raise ValueError("Frozen file list differs")
    for name, digest in manifest["files"].items():
        if file_hash(root/name) != digest:
            raise ValueError("Frozen study file changed: " + name)
    queries, contracts, requests = (_rows(root/p) for p in
        ("public/queries.jsonl", "private/contracts.jsonl", "public/mapper_requests.jsonl"))
    if not len(queries) == len(contracts) == len(requests) == manifest["queries"]:
        raise ValueError("Frozen query counts differ")
    seen, pairs = set(), []
    for query, contract, item in zip(queries, contracts, requests):
        identifier = query["query_id"]
        if (identifier in seen or identifier != contract["query_id"] or identifier != item["query_id"]
                or query["evidence"]["user_id"] != contract["user_id"]):
            raise ValueError("Frozen query/user identities differ")
        request = build_inference_request(query["evidence"], query["instruction"])
        if item["request"] != request or item["request_sha256"] != json_hash(request):
            raise ValueError("Actual assembled mapper request changed")
        seen.add(identifier); pairs.append((query, contract))
    return manifest, pairs


def inspect(study_dir):
    manifest, pairs = _load(study_dir)
    conditions = {}
    for condition in manifest["conditions"]:
        contracts = [c for q,c in pairs if q["condition"] == condition]
        answerable = sum(c["public_target_identifiable"] for c in contracts)
        conditions[condition] = {"queries":len(contracts), "answerable":answerable,
                                 "requires_clarification":len(contracts)-answerable}
    return {"protocol": VERSION, "users":manifest["users"], "queries":manifest["queries"],
            "conditions":conditions, "target":manifest["target"], "desired_answerable_accuracy":0.75,
            "model_calls":0, "ground_truth_frozen_before_predictions":True,
            "interpretation":"No expected reasoning accuracy follows from these condition counts"}


def _identity(resolver, backend, model, effort):
    return {"backend":backend, "model":getattr(resolver,"model",model) if backend == "astra" else None,
            "effort":getattr(resolver,"reasoning_effort",effort) if backend == "astra" else None,
            "namespace":getattr(resolver,"namespace",None), "class":type(resolver).__name__ if resolver else None}


def _error_kind(error, receipts, resolver):
    kind = getattr(error, "kind", type(error).__name__)
    if receipts and kind == "cli_failed":
        # Parse fixed diagnostic categories locally; never surface raw logs.
        from .profile_editor_astra import _safe_cli_diagnostics
        latest = receipts[-1]
        for key in ("events_artifact", "stderr_artifact"):
            name = latest.get(key)
            if name and Path(name).name == name:
                path = Path(resolver.cache_dir)/name
                if path.is_file() and path.stat().st_size <= 2_000_000:
                    candidate = _safe_cli_diagnostics(path.read_text(errors="replace"))["kind"]
                    if candidate:
                        return candidate
    return kind


def _retryable(record):
    if record.get("status") != "error" or record.get("error_kind") not in RETRYABLE:
        return False
    receipts = record.get("mapper_receipts", [])
    return all(not (r.get("completed_turns",0) or r.get("agent_messages",0) or r.get("tool_events",0)) for r in receipts)


def _execution(records, total, stopped=None, active=None):
    counts = Counter(r["status"] for r in records.values())
    completed = [r.get("finished_at_utc") for r in records.values() if r["status"] == "completed"]
    return {"completed":counts["completed"], "error":counts["error"], "pending":total-len(records),
            "active_query":active["query_id"] if active else None,
            "active_started_at_utc":active["started_at_utc"] if active else None,
            "last_completed_at_utc":max((x for x in completed if x),default=None),
            "updated_at_utc":_now(), "stopped_reason":stopped}


def _report(manifest, pairs, records, config, stopped=None, history=0):
    rows = [{"query":q,"contract":c,"record":records.get(q["query_id"])} for q,c in pairs]
    result = summarize(rows)
    result["run_config"] = config
    result["execution"] = {**_execution(records,len(pairs),stopped),"retained_transport_attempts":history}
    result["study"] = {k:manifest[k] for k in ("protocol","users","queries","conditions","target","desired_answerable_accuracy","source_users","seed")}
    result["new_robot_executions"] = 0
    return result


def evaluate(study_dir, output_dir, *, backend="rules", resolver=None, model="gpt-6-astra", effort="medium",
             max_launches=None, timeout_s=180, min_ram_gib=2, retry_errors=False, max_new_requests=None):
    if backend not in ("rules","astra"):
        raise ValueError("Unknown backend")
    if backend == "astra" and (type(max_launches) is not int or max_launches < 1):
        raise ValueError("Astra needs an explicit positive max_launches budget")
    if max_new_requests is not None and (type(max_new_requests) is not int or max_new_requests < 1):
        raise ValueError("max_new_requests must be positive")
    _ram_guard(min_ram_gib)
    manifest, pairs = _load(study_dir)
    out = Path(output_dir)
    if out.resolve() == Path(study_dir).resolve():
        raise ValueError("Use a separate result directory")
    if backend == "astra" and resolver is None:
        from .memory_astra import AstraMemoryResolver
        resolver = AstraMemoryResolver(model=model, reasoning_effort=effort, cache_dir=out/"mapper_cache",
                                       max_launches=max_launches, timeout_s=timeout_s)
    config = {"protocol":VERSION, "study_manifest_sha256":json_hash(manifest),
              "mapper":_identity(resolver,backend,model,effort), "implementation_sha256":implementation_hashes()}
    expected = {q["query_id"]:json_hash({"config":config,"query":q}) for q,c in pairs}
    with _lock(out):
        path = out/"run_config.json"
        if path.exists() and read_json(path) != config:
            raise ValueError("Frozen mapper configuration changed")
        _write(path,config)
        records = {}
        for path in (out/"records").glob("*.json"):
            record = read_json(path); identifier = record.get("query_id")
            if identifier not in expected or record.get("fingerprint") != expected[identifier] or identifier in records:
                raise ValueError("Existing result fingerprint differs")
            records[identifier] = record
        history = list((out/"attempt_history").glob("*.json"))
        for path in history:
            old = read_json(path)
            if old.get("fingerprint") != expected.get(old.get("query_id")) or not _retryable(old):
                raise ValueError("Archived transport attempt is invalid")
        stopped, failures, called = None, 0, 0
        for query, contract in pairs:
            identifier = query["query_id"]; old = records.get(identifier)
            if old is not None and (not retry_errors or not _retryable(old)):
                continue
            if max_new_requests is not None and called >= max_new_requests:
                stopped = "request_pass_limit"; break
            if not _ram_guard(min_ram_gib):
                stopped = "ram_admission_guard"; break
            if old is not None:
                archive = out/"attempt_history"/(identifier+"-"+json_hash(old)+".json")
                if archive.exists() and read_json(archive) != old:
                    raise ValueError("Archived transport attempt changed")
                _write(archive,old)
                if archive not in history:history.append(archive)
            record = {"query_id":identifier,"user_id":contract["user_id"],"condition":query["condition"],
                      "fingerprint":expected[identifier],"started_at_utc":_now()}
            _write(out/"progress.json", {"protocol":VERSION,"execution":_execution(records,len(pairs),active=record)})
            before = len(getattr(resolver,"receipts",[])) if resolver else 0
            started = time.monotonic(); called += 1
            try:
                inference = infer_preferences(query["evidence"],task_instruction=query["instruction"],resolver=resolver)
                record.update(status="completed",inference=inference,score=score(inference,contract),
                              handoff=build_legacy_handoff(inference)); failures = 0
            except (OSError,RuntimeError,ValueError) as error:
                receipts = deepcopy(getattr(resolver,"receipts",[])[before:]) if resolver else []
                kind = _error_kind(error,receipts,resolver)
                record.update(status="error",error_type=type(error).__name__,error_kind=kind)
                failures += 1
                if kind in FATAL:stopped = kind
                elif failures >= 2:stopped = "consecutive_backend_errors"
            record.update(finished_at_utc=_now(),elapsed_seconds=round(time.monotonic()-started,6),
                          mapper_receipts=deepcopy(getattr(resolver,"receipts",[])[before:]) if resolver else [])
            _write(out/"records"/(identifier+".json"),record); records[identifier] = record
            _write(out/"progress.json", {"protocol":VERSION,"execution":_execution(records,len(pairs),stopped)})
            if stopped:break
        result = _report(manifest,pairs,records,config,stopped,len(history))
        _write(out/"report.json",result); _write(out/"progress.json",result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source-study",required=True); p.add_argument("--output",required=True)
    p.add_argument("--users",type=int,default=8); p.add_argument("--seed",type=int,default=20261105)
    p.add_argument("--conditions",nargs="+",choices=CONDITIONS,default=list(CONDITIONS))
    p.add_argument("--variants",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--exclude-selection",action="append",default=[],help="Prior selection JSON file(s) to exclude")
    p = sub.add_parser("inspect"); p.add_argument("--study",required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--study",required=True); p.add_argument("--output",required=True)
    p.add_argument("--backend",choices=("rules","astra"),required=True)
    p.add_argument("--model",default="gpt-6-astra"); p.add_argument("--effort",default="medium")
    p.add_argument("--max-launches",type=int); p.add_argument("--timeout",type=float,default=180)
    p.add_argument("--min-ram-gib",type=float,default=2); p.add_argument("--retry-errors",action="store_true")
    p.add_argument("--max-new-requests",type=int)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        exclude = set()
        for name in args.exclude_selection:
            selection = read_json(name)
            ids = selection.get("global_user_ids",selection.get("user_ids"))
            if not isinstance(ids,list):parser.error("Selection file needs global_user_ids or user_ids")
            exclude.update(ids)
        result = prepare(args.source_study,args.output,selection_size=args.users,seed=args.seed,
                         conditions=args.conditions,variants=args.variants,exclude_user_ids=exclude)
    elif args.command == "inspect":result = inspect(args.study)
    else:
        if args.backend == "astra" and not args.max_launches:
            parser.error("Astra needs an explicit --max-launches budget")
        result = evaluate(args.study,args.output,backend=args.backend,model=args.model,effort=args.effort,
                          max_launches=args.max_launches,timeout_s=args.timeout,min_ram_gib=args.min_ram_gib,
                          retry_errors=args.retry_errors,max_new_requests=args.max_new_requests)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":main()

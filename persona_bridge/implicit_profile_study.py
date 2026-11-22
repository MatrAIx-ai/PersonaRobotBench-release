"""Frozen, blind-reviewed implicit-profile pilot; no automatic bulk execution.

The model sees one anonymous plain-text profile fact through the unchanged Astra
adapter. Source identities, authoring records, targets and review decisions stay
private. A real, complete LOW Astra pilot is required for bulk eligibility.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from . import information_study as base
from .context_study import _load_study, _select
from .memory import DEFAULT_INSTRUCTION, PREFERENCE_VALUES, build_inference_request, infer_preferences
from .memory_pipeline import file_hash, json_hash, read_json
from .profile_information_metrics import score, summarize, validate_contract

VERSION = "implicit-profile-study/1.0"
REVIEW_VERSION = "implicit-profile-blind-review/1.0"
PUBLIC_REVIEW_VERSION = "implicit-profile-public-review/1.0"
GATE_VERSION = "implicit-profile-pilot-gate/1.0"
CONDITIONS = ("implicit_history", "partial_history", "no_relevant_history")
MODEL, EFFORT = "gpt-6-astra", "low"
ANONYMOUS_USER = "synthetic:anonymous"
BASE_FILES = ("public/queries.jsonl", "private/contracts.jsonl", "public/mapper_requests.jsonl",
              "private/authoring_audits.jsonl", "private/selection.json")


def implementation_hashes():
    root = Path(__file__).parent
    return {name: file_hash(root / name) for name in ("implicit_profile_study.py", "implicit_profiles.py")}


def _fresh_write(path, value):
    path = Path(path)
    if path.exists():
        raise ValueError("Refusing to overwrite frozen artifact: " + str(path))
    base._write(path, value)


def _public_payload(case):
    from .implicit_profiles import build_mapper_request
    payload = build_mapper_request({key: case[key] for key in ("instruction", "background", "history")})
    if (set(payload) != {"instruction", "background", "history"}
            or payload["instruction"] != DEFAULT_INSTRUCTION
            or any(not isinstance(payload[key], list) or
                   any(not isinstance(item, str) or not item.strip() for item in payload[key])
                   for key in ("background", "history"))):
        raise ValueError("Mapper payload must contain only the shared instruction and plain string lists")
    return payload


def _envelope(payload):
    text = "\n".join(payload["background"] + payload["history"])
    if not text.strip():
        raise ValueError("A public profile must contain background text")
    return {"schema_version": "1.0", "user_id": ANONYMOUS_USER,
            "synthetic": True, "history_mode": "support_set",
            "profile": [{"evidence_id": "public-profile", "key": "background", "value": text,
                         "source_kind": "authored_synthetic"}], "memories": []}


def _support(case):
    from .implicit_profiles import derive_supported_preferences
    value = derive_supported_preferences(case)
    # The compiler also returns a public-evidence trace for review; it is never
    # included in the mapper envelope.
    return value[0] if isinstance(value, tuple) else value


def excluded_users(paths=(), user_ids=()):
    if isinstance(user_ids, str):
        raise ValueError("Excluded user IDs must be a collection")
    excluded, pins = set(user_ids), []
    for name in paths:
        item = read_json(name)
        users = item.get("global_user_ids", item.get("user_ids"))
        if not isinstance(users, list):
            raise ValueError("Selection file needs global_user_ids or user_ids")
        excluded.update(users)
        pins.append({"sha256": file_hash(name), "users": len(set(users))})
    if any(not isinstance(user, str) or not user for user in excluded):
        raise ValueError("Excluded user IDs must be nonempty strings")
    return excluded, pins


def prepare(source_study, output_dir, *, selection_size=8, seed=202611063,
            exclude_user_ids=(), exclude_selection_paths=(), variants=tuple(range(8))):
    """Freeze eight new source users and four paired insufficient-evidence controls."""
    from .implicit_profiles import compile_profile
    if selection_size != 8 or type(selection_size) is not int:
        raise ValueError("The initial pilot requires exactly eight source users")
    variants = tuple(variants)
    if (type(seed) is not int or not variants or len(set(variants)) != len(variants)
            or any(type(v) is not int or v < 0 for v in variants)):
        raise ValueError("Use an integer seed and distinct nonnegative wording variants")
    excluded, exclusion_pins = excluded_users(exclude_selection_paths, exclude_user_ids)
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Preparation output must be empty")
    source_manifest, pairs = _load_study(source_study)
    eligible = [(q, c) for q, c in pairs if c["user_id"] not in excluded]
    selected, selection = _select(eligible, 8, seed, 0, 1, ("context_default",))
    source_users = [c["user_id"] for _, c in selected]
    if len(set(source_users)) != 8 or set(source_users) & excluded:
        raise ValueError("Pilot source selection must be distinct and excluded-user disjoint")
    queries, contracts, requests, audits = [], [], [], []
    for index, (original, original_contract) in enumerate(selected):
        conditions = ["implicit_history"]
        if index < 2:
            conditions.append("partial_history")
        elif index < 4:
            conditions.append("no_relevant_history")
        for condition in conditions:
            variant = variants[index % len(variants)]
            case, contract, audit = compile_profile(original, original_contract, variant=variant, condition=condition)
            payload = _public_payload(case)
            if (not isinstance(audit.get("native_source_facts"), list)
                    or len(audit["native_source_facts"]) != 20
                    or audit.get("native_profile_facts_preserved_privately") != 20):
                raise ValueError("Private provenance must preserve the twenty original native facts")
            supported = _support(payload)
            contract = deepcopy(contract)
            contract["source_user_id"] = original_contract["user_id"]
            contract["source_stratum"] = original_contract["axis"] + "/" + original_contract["default_case"]
            contract["user_id"] = ANONYMOUS_USER
            if supported != contract["supported_preferences"]:
                raise ValueError("Public-only support differs from the private contract")
            validate_contract(contract)
            if contract["public_target_identifiable"] != (condition == "implicit_history"):
                raise ValueError("Pilot condition has incorrect answerability")
            identifier = "q-" + json_hash({"payload": payload, "seed": seed, "ordinal": len(queries)})[:20]
            query = {**payload, "evidence": _envelope(payload), "query_id": identifier,
                     "condition": condition, "template_variant": variant}
            contract.update(query_id=identifier, condition=condition, template_variant=variant)
            request = build_inference_request(query["evidence"], query["instruction"])
            queries.append(query)
            contracts.append(contract)
            requests.append({"query_id": identifier, "request": request, "request_sha256": json_hash(request)})
            audits.append({"query_id": identifier, "audit": audit,
                           "plain_payload_sha256": json_hash(payload), "request_sha256": json_hash(request)})
    files = {BASE_FILES[0]: queries, BASE_FILES[1]: contracts, BASE_FILES[2]: requests, BASE_FILES[3]: audits}
    for name, rows in files.items():
        base._write_rows(root / name, rows)
    base._write(root / BASE_FILES[4], selection)
    manifest = {"protocol": base.VERSION, "implicit_protocol": VERSION, "phase": "pilot",
                "frozen_before_inference": True, "target": "accuracy_on_answerable_profiles",
                "desired_answerable_accuracy": 0.75, "target_is_not_an_observed_result": True,
                "users": 8, "queries": 12, "conditions": list(CONDITIONS),
                "variants": list(variants), "seed": seed,
                "source_manifest_sha256": json_hash(source_manifest),
                "source_cohort_sha256": source_manifest.get("source_cohort_sha256"),
                "source_users": source_manifest["users"], "selected_source_users_sha256": json_hash(source_users),
                "excluded_users": len(excluded), "excluded_user_ids_sha256": json_hash(sorted(excluded)),
                "exclusion_selection_pins": exclusion_pins,
                "selection_summary": {key: selection[key] for key in ("method", "global_strata", "selection_size")},
                "implementation_sha256": base.implementation_hashes(),
                "implicit_implementation_sha256": implementation_hashes(),
                "input_modality": "text", "new_robot_executions": 0, "new_simulator_runs": 0,
                "files": {name: file_hash(root / name) for name in BASE_FILES},
                "scoring": "Eight answerable profiles scored separately from four ambiguity controls; no fitted mixture.",
                "data_note": "Authored synthetic histories; original native source records are private provenance."}
    _fresh_write(root / "manifest.json", manifest)
    return manifest


def _load(study_dir):
    manifest = read_json(Path(study_dir) / "manifest.json")
    if manifest.get("implicit_protocol") != VERSION:
        raise ValueError("Unsupported implicit profile study")
    if manifest.get("implicit_implementation_sha256") != implementation_hashes():
        raise ValueError("Frozen implicit implementation changed; prepare a new study")
    manifest, pairs = base._load(study_dir)
    selection = read_json(Path(study_dir) / "private/selection.json")
    selected = selection.get("global_user_ids")
    if (not isinstance(selected, list) or len(selected) != 8 or len(set(selected)) != 8
            or json_hash(selected) != selection.get("global_user_ids_sha256")
            or {c.get("source_user_id") for _, c in pairs} != set(selected)):
        raise ValueError("Private source-user selection binding differs")
    implicit = {c["source_user_id"]: c for q, c in pairs if q["condition"] == "implicit_history"}
    if json_hash(list(implicit)) != manifest.get("selected_source_users_sha256"):
        raise ValueError("Private ordered source-user binding differs")
    counts = {condition: sum(q["condition"] == condition for q, _ in pairs) for condition in CONDITIONS}
    if (len(pairs) != 12 or counts != {"implicit_history": 8, "partial_history": 2, "no_relevant_history": 2}
            or set(implicit) != set(selected)):
        raise ValueError("The frozen pilot must retain eight answerable cases and all four controls")
    audits = base._rows(Path(study_dir) / "private/authoring_audits.jsonl")
    if (len(audits) != len(pairs) or any(row.get("query_id") != query["query_id"]
            or len(row.get("audit", {}).get("native_source_facts", [])) != 20
            or row["audit"].get("native_profile_facts_preserved_privately") != 20
            for row, (query, _) in zip(audits, pairs))):
        raise ValueError("Private native-fact provenance differs")
    for query, contract in pairs:
        payload = _public_payload(query)
        if query["evidence"] != _envelope(payload):
            raise ValueError("Public canonical anonymous envelope differs")
        if contract.get("source_user_id") in (None, "", ANONYMOUS_USER):
            raise ValueError("Private source-user provenance is missing")
        if _support(payload) != contract.get("supported_preferences"):
            raise ValueError("Frozen contract differs from public-only support")
        validate_contract(contract)
        if (contract["latent_preferences"] != implicit[contract["source_user_id"]]["latent_preferences"]
                or contract["public_target_identifiable"] != (query["condition"] == "implicit_history")):
            raise ValueError("Paired control truth or answerability differs from its answerable source")
    return manifest, pairs


def _review_public(manifest, pairs):
    return {"protocol": PUBLIC_REVIEW_VERSION, "study_manifest_sha256": json_hash(manifest),
            "items": sorted(({"query_id": q["query_id"], **_public_payload(q)} for q, _ in pairs),
                            key=lambda item: item["query_id"])}


def inspect(study_dir, *, public_review_path=None):
    manifest, pairs = _load(study_dir)
    if public_review_path is not None:
        _fresh_write(public_review_path, _review_public(manifest, pairs))
    result = base.inspect(study_dir)
    result.update(implicit_protocol=VERSION, review_required=True,
                  reviewed=(Path(study_dir) / "private/review_seal.json").is_file(),
                  implicit_implementation_sha256=manifest["implicit_implementation_sha256"])
    return result


def seal_review(study_dir, annotation_path, public_review_path):
    """Seal independently authored predictions only after every public case passes."""
    root = Path(study_dir)
    manifest, pairs = _load(root)
    if (root / "private/review_seal.json").exists():
        raise ValueError("Review is already sealed")
    public = read_json(public_review_path)
    annotation = read_json(annotation_path)
    if public != _review_public(manifest, pairs):
        raise ValueError("Blind review public input differs from frozen public cases")
    if (annotation.get("protocol") != REVIEW_VERSION
            or annotation.get("study_manifest_sha256") != json_hash(manifest)
            or annotation.get("public_review_sha256") != file_hash(public_review_path)
            or annotation.get("decision") != "approve"
            or annotation.get("reviewed_before_inference") is not True
            or not isinstance(annotation.get("reviewer"), str) or not annotation["reviewer"].strip()):
        raise ValueError("Blind review approval and immutable input bindings are required")
    rows = annotation.get("annotations")
    if not isinstance(rows, list) or len(rows) != len(pairs):
        raise ValueError("Blind review must annotate every pilot query")
    by_id = {row.get("query_id"): row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != {q["query_id"] for q, _ in pairs}:
        raise ValueError("Blind review query identities differ")
    for query, contract in pairs:
        row = by_id[query["query_id"]]
        if (row.get("approved") is not True or row.get("predicted_preferences") != _support(_public_payload(query))
                or row.get("predicted_preferences") != contract["supported_preferences"]
                or row.get("expected_clarification") is not contract["expected_clarification"]
                or not isinstance(row.get("rationale"), str) or not row["rationale"].strip()):
            raise ValueError("Blind public prediction, support or explanation failed: " + query["query_id"])
    if (sum(c["public_target_identifiable"] for _, c in pairs) != 8
            or sum(q["condition"] == "partial_history" for q, _ in pairs) != 2
            or sum(q["condition"] == "no_relevant_history" for q, _ in pairs) != 2):
        raise ValueError("Review requires the complete eight-answerable/four-control pilot")
    _fresh_write(root / "private/review_public.json", public)
    _fresh_write(root / "private/review_annotation.json", annotation)
    seal = {"protocol": REVIEW_VERSION, "decision": "approve", "study_manifest_sha256": json_hash(manifest),
            "public_review_sha256": file_hash(root / "private/review_public.json"),
            "annotation_sha256": file_hash(root / "private/review_annotation.json"),
            "source_keys_sha256": manifest["selected_source_users_sha256"],
            "implicit_implementation_sha256": implementation_hashes(), "queries_reviewed": len(rows),
            "sealed_at_utc": base._now()}
    seal["seal_sha256"] = json_hash(seal)
    _fresh_write(root / "private/review_seal.json", seal)
    return seal


def _checked_review(root, manifest):
    root = Path(root)
    try:
        seal = read_json(root / "private/review_seal.json")
        body = {key: value for key, value in seal.items() if key != "seal_sha256"}
        if (seal.get("protocol") != REVIEW_VERSION or seal.get("decision") != "approve"
                or seal.get("study_manifest_sha256") != json_hash(manifest)
                or seal.get("implicit_implementation_sha256") != implementation_hashes()
                or seal.get("source_keys_sha256") != manifest["selected_source_users_sha256"]
                or seal.get("public_review_sha256") != file_hash(root / "private/review_public.json")
                or seal.get("annotation_sha256") != file_hash(root / "private/review_annotation.json")
                or seal.get("seal_sha256") != json_hash(body)):
            raise ValueError("Sealed blind review binding differs")
    except OSError as error:
        raise ValueError("A sealed blind review is required before Astra inference") from error
    return seal


def evaluate_pilot(study_dir, output_dir, *, backend="astra", resolver=None, model=MODEL, effort=EFFORT,
                   max_launches=None, timeout_s=180, min_ram_gib=2, retry_errors=False, max_new_requests=None):
    """Use only the unchanged real Astra adapter, after the sealed public review."""
    if backend != "astra" or resolver is not None or model != MODEL or effort != EFFORT:
        raise ValueError("Pilot requires the actual Astra adapter with gpt-6-astra LOW and no injected resolver")
    if type(max_launches) is not int or max_launches not in (16, 20):
        raise ValueError("Pilot requires an explicit total launch cap of 16 or 20")
    manifest, pairs = _load(study_dir)
    _checked_review(study_dir, manifest)
    if manifest.get("phase") != "pilot" or len(pairs) != 12 or manifest["users"] != 8:
        raise ValueError("Only the frozen initial pilot may use this entry point")
    out = Path(output_dir)
    binding = {"protocol": VERSION, "study_manifest_sha256": json_hash(manifest),
               "review_seal_sha256": file_hash(Path(study_dir) / "private/review_seal.json"),
               "max_launches": max_launches, "model": MODEL, "effort": EFFORT}
    path = out / "pilot_config.json"
    if not path.exists() and ((out / "run_config.json").exists() or any((out / "records").glob("*.json"))):
        raise ValueError("Existing predictions are not bound to this pre-inference review")
    if path.exists() and read_json(path) != binding:
        raise ValueError("Pilot launch cap or sealed review configuration changed")
    base._write(path, binding)
    return base.evaluate(study_dir, output_dir, backend="astra", resolver=None, model=MODEL, effort=EFFORT,
                         max_launches=max_launches, timeout_s=timeout_s, min_ram_gib=min_ram_gib,
                         retry_errors=retry_errors, max_new_requests=max_new_requests)


def _checked_receipts(out, query, record, config, *, transport=False):
    """Verify saved adapter receipts and bytes, without launching a model."""
    from . import memory_astra as astra
    request = build_inference_request(query["evidence"], query["instruction"])
    namespace = json_hash({"model": MODEL, "effort": EFFORT,
                           "prompt_version": astra.PROMPT_VERSION, "execution_flags": ()})
    key = json_hash({"namespace": namespace, "request": request,
                     "instructions": astra.SYSTEM_INSTRUCTIONS, "response_schema": astra.RESPONSE_SCHEMA})
    if config["mapper"].get("namespace") != namespace:
        raise ValueError("Actual Astra namespace differs")
    receipts = record.get("mapper_receipts")
    if not isinstance(receipts, list) or len(receipts) != 1:
        raise ValueError("Each pilot attempt needs exactly one audited Astra receipt")
    receipt = receipts[0]
    expected = {"backend": "codex_cli", "model": MODEL, "reasoning_effort": EFFORT,
                "status": "error" if transport else "completed", "request_sha256": json_hash(request), "cache_key": key,
                "prompt_version": astra.PROMPT_VERSION,
                "prompt_sha256": hashlib.sha256(("Infer the preferences in this public request. Return P4 JSON only.\n" +
                                                     astra._bytes(request).decode()).encode()).hexdigest(),
                "instructions_sha256": hashlib.sha256(astra.SYSTEM_INSTRUCTIONS.encode()).hexdigest(),
                "schema_sha256": json_hash(astra.RESPONSE_SCHEMA), "tool_events": 0,
                "completed_turns": 0 if transport else 1,
                "tool_audit": "not_completed" if transport else "no_tool_events_observed"}
    if (any(receipt.get(k) != v for k, v in expected.items())
            or (transport and receipt.get("agent_messages") != 0)
            or (not transport and (receipt.get("agent_messages", 0) < 1 or receipt.get("cli_exit_code") != 0))):
        raise ValueError("Saved Astra receipt has invalid model/input/audit provenance")
    cache = Path(out) / "mapper_cache"
    artifacts = {}
    response = None
    if not transport:
        response_path = cache / (key + ".response.json")
        response = read_json(response_path)
        if json_hash(response) != receipt.get("response_sha256"):
            raise ValueError("Saved Astra response differs from its receipt")
        reconstructed = infer_preferences(query["evidence"], task_instruction=query["instruction"],
                                         resolver=lambda public: deepcopy(response))
        if reconstructed != record.get("inference"):
            raise ValueError("Saved inference differs from the actual Astra response")
        artifacts[str(response_path.relative_to(out))] = file_hash(response_path)
    receipt_path = cache / (receipt["attempt_id"] + ".receipt.json")
    original = read_json(receipt_path)
    comparable = {key: value for key, value in receipt.items() if key not in ("cache_hit", "source_launches", "launches")}
    if comparable != {key: value for key, value in original.items() if key not in ("cache_hit", "source_launches", "launches")}:
        raise ValueError("Saved record receipt differs from the actual launch receipt")
    artifacts[str(receipt_path.relative_to(out))] = file_hash(receipt_path)
    for field, digest_field in (("events_artifact", "events_sha256"), ("stderr_artifact", "stderr_sha256")):
        name = receipt.get(field)
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("Invalid Astra audit artifact path")
        path = cache / name
        if file_hash(path) != receipt.get(digest_field):
            raise ValueError("Saved Astra audit artifact differs")
        artifacts[str(path.relative_to(out))] = file_hash(path)
    audit = astra._Audit()
    for line in (cache / receipt["events_artifact"]).read_text().splitlines():
        audit.consume(line)
    if (audit.turns != expected["completed_turns"] or audit.tool_events
            or len(audit.agent_messages) != receipt["agent_messages"]
            or audit.usage != receipt.get("usage")):
        raise ValueError("Actual Astra event audit disagrees with its receipt")
    if not transport and (audit.failure or audit.started != 1 or json.loads(audit.agent_messages[-1]) != response):
        raise ValueError("Actual Astra event audit disagrees with the completed response")
    return artifacts


def gate_pilot(study_dir, output_dir, *, gate_path=None):
    """Re-score all frozen contracts and actual saved records; never select a subset."""
    root, out = Path(study_dir), Path(output_dir)
    reasons, artifacts, scores = [], {}, []
    recovered_transports = []
    manifest, pairs = _load(root)
    review = _checked_review(root, manifest)
    binding = {"study_manifest_sha256": json_hash(manifest), "input_sha256": manifest["files"],
               "implementation_sha256": base.implementation_hashes(),
               "implicit_implementation_sha256": implementation_hashes(),
               "review_seal_sha256": file_hash(root / "private/review_seal.json")}
    expected_ids = {q["query_id"] for q, _ in pairs}
    records = {}
    for path in sorted((out / "records").glob("*.json")):
        record = read_json(path)
        identifier = record.get("query_id")
        if identifier in records or identifier not in expected_ids:
            reasons.append("unexpected_or_duplicate_record")
        records[identifier] = record
        artifacts[str(path.relative_to(out))] = file_hash(path)
    if set(records) != expected_ids:
        reasons.append("incomplete_pilot")
    if len(pairs) != 12 or manifest["users"] != 8 or sum(c["public_target_identifiable"] for _, c in pairs) != 8:
        reasons.append("pilot_design_differs")
    config = None
    try:
        config = read_json(out / "run_config.json")
        pilot_config = read_json(out / "pilot_config.json")
        if (config.get("study_manifest_sha256") != json_hash(manifest)
                or config.get("implementation_sha256") != base.implementation_hashes()
                or config.get("mapper", {}).get("backend") != "astra"
                or config["mapper"].get("model") != MODEL or config["mapper"].get("effort") != EFFORT
                or config["mapper"].get("class") != "AstraMemoryResolver"
                or pilot_config.get("max_launches") not in (16, 20)
                or pilot_config.get("study_manifest_sha256") != json_hash(manifest)
                or pilot_config.get("review_seal_sha256") != binding["review_seal_sha256"]):
            reasons.append("actual_model_or_pilot_configuration_differs")
        for path in sorted((out / "attempt_history").glob("*.json")):
            archived = read_json(path)
            artifacts[str(path.relative_to(out))] = file_hash(path)
            query = next((q for q, _ in pairs if q["query_id"] == archived.get("query_id")), None)
            if (query is None or not base._retryable(archived)
                    or archived.get("fingerprint") != json_hash({"config": config, "query": query})
                    or archived.get("user_id") != ANONYMOUS_USER
                    or archived.get("started_at_utc", "") < review["sealed_at_utc"]):
                reasons.append("retained_transport_attempt_invalid")
                continue
            try:
                artifacts.update(_checked_receipts(out, query, archived, config, transport=True))
                recovered_transports.append(archived)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                reasons.append("retained_transport_attempt_provenance_invalid")
        for name in ("run_config.json", "pilot_config.json", "report.json"):
            artifacts[name] = file_hash(out / name)
        ledgers = list((out / "mapper_cache").glob("*.launches.json"))
        if len(ledgers) != 1:
            reasons.append("missing_or_ambiguous_launch_ledger")
        else:
            ledger = read_json(ledgers[0])
            attempts = ledger.get("attempts", [])
            if (ledger.get("namespace") != config["mapper"].get("namespace")
                    or not isinstance(attempts, list) or not 1 <= len(attempts) <= pilot_config["max_launches"]):
                reasons.append("launch_ledger_invalid_or_budget_exceeded")
            artifacts[str(ledgers[0].relative_to(out))] = file_hash(ledgers[0])
            launched = {row.get("attempt_id"): row for row in attempts}
            if len(launched) != len(attempts):
                reasons.append("duplicate_launch_ledger_attempt")
            for attempt_id, attempt in launched.items():
                if not isinstance(attempt_id, str) or Path(attempt_id).name != attempt_id:
                    reasons.append("invalid_launch_attempt_id")
                    continue
                receipt_path = out / "mapper_cache" / (attempt_id + ".receipt.json")
                receipt = read_json(receipt_path)
                artifacts[str(receipt_path.relative_to(out))] = file_hash(receipt_path)
                if receipt.get("status") != "completed" and attempt_id not in {
                        r["attempt_id"] for archived in recovered_transports for r in archived["mapper_receipts"]}:
                    reasons.append("pilot_has_unknown_error_or_incomplete_launch")
                if any(receipt.get(key) != attempt.get(key) for key in ("attempt_id", "cache_key", "request_sha256")):
                    reasons.append("launch_receipt_and_ledger_binding_differs")
            for record in [*records.values(), *recovered_transports]:
                for receipt in record.get("mapper_receipts", []):
                    attempt = launched.get(receipt.get("attempt_id"))
                    if attempt is None or any(receipt.get(key) != attempt.get(key) for key in ("cache_key", "request_sha256")):
                        reasons.append("record_not_bound_to_launch_ledger")
    except (OSError, ValueError, KeyError, TypeError):
        reasons.append("missing_or_invalid_run_provenance")
    for query, contract in pairs:
        record = records.get(query["query_id"])
        if not record or record.get("status") != "completed":
            if record:
                reasons.append("pilot_has_error_or_noncompleted_record")
            continue
        try:
            if config is None or record.get("fingerprint") != json_hash({"config": config, "query": query}):
                raise ValueError("Record fingerprint differs")
            if not isinstance(record.get("started_at_utc"), str) or record["started_at_utc"] < review["sealed_at_utc"]:
                raise ValueError("Prediction was not started after the sealed review")
            rescored = score(record["inference"], contract)
            if record.get("score") != rescored:
                raise ValueError("Saved score differs from frozen-contract re-score")
            artifacts.update(_checked_receipts(out, query, record, config))
            scores.append((contract["public_target_identifiable"], rescored))
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            reasons.append("saved_prediction_or_receipt_provenance_invalid")
    answerable = [s for answerable, s in scores if answerable]
    controls = [s for answerable, s in scores if not answerable]
    accuracy = sum(s["answerable_accuracy"] for s in answerable) / len(answerable) if answerable else None
    if len(answerable) != 8 or len(controls) != 4:
        reasons.append("complete_valid_answerable_and_control_predictions_required")
    if accuracy is None or not 0.5 <= accuracy < 1:
        reasons.append("answerable_accuracy_must_be_at_least_half_and_below_one")
    try:
        report = read_json(out / "report.json")
        rescored_report = summarize([{"query": q, "contract": c, "record": records.get(q["query_id"])} for q, c in pairs])
        if any(report.get(key) != rescored_report[key] for key in ("overall", "conditions")):
            reasons.append("saved_report_differs_from_all_record_rescore")
    except (OSError, ValueError, KeyError, TypeError):
        reasons.append("missing_or_invalid_saved_report")
    gate = {"protocol": GATE_VERSION, "passed": not reasons, "reasons": sorted(set(reasons)),
            "answerable_accuracy": accuracy, "answerable_completed_valid": len(answerable),
            "controls_completed_valid": len(controls),
            "control_exact_supported_responses": sum(s["exact_supported_response"] for s in controls),
            "control_supported_response_accuracy": sum(s["exact_supported_response"] for s in controls) / len(controls) if controls else None,
            "controls_scored_separately_from_admission": True,
            "recovered_unanswered_transport_attempts": len(recovered_transports), "target_accuracy": 0.75,
            "configured_model": MODEL, "reasoning_effort": EFFORT,
            "model_identity_scope": "Configured CLI model; backend identity is not independently attested.",
            **binding, "result_artifacts_sha256": artifacts,
            "automatic_bulk_launch": False}
    gate["gate_sha256"] = json_hash(gate)
    if gate_path is not None:
        _fresh_write(gate_path, gate)
    return gate


def verify_gate(study_dir, output_dir, gate_path):
    saved = read_json(gate_path)
    current = gate_pilot(study_dir, output_dir)
    return saved == current and current["passed"] is True


def bulk_entry(pilot_study, pilot_output, gate_path):
    """Return eligibility only. This function never prepares or launches a queue."""
    try:
        valid = verify_gate(pilot_study, pilot_output, gate_path)
    except (OSError, ValueError, KeyError, TypeError):
        valid = False
    return {"status": "eligible_for_separate_bulk_review" if valid else "blocked",
            "gate_verified": valid, "model_calls": 0, "automatic_bulk_launch": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source-study", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=202611063)
    p.add_argument("--exclude-selection", action="append", default=[])
    p = sub.add_parser("inspect")
    p.add_argument("--study", required=True)
    p.add_argument("--public-review-output")
    p = sub.add_parser("seal-review")
    p.add_argument("--study", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--public-review", required=True)
    p = sub.add_parser("evaluate-pilot")
    p.add_argument("--study", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-launches", type=int, choices=(16, 20), required=True)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--min-ram-gib", type=float, default=2)
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--max-new-requests", type=int)
    for command in ("gate", "bulk-entry"):
        p = sub.add_parser(command)
        p.add_argument("--study", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--gate", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.source_study, args.output, seed=args.seed, exclude_selection_paths=args.exclude_selection)
    elif args.command == "inspect":
        result = inspect(args.study, public_review_path=args.public_review_output)
    elif args.command == "seal-review":
        result = seal_review(args.study, args.annotations, args.public_review)
    elif args.command == "evaluate-pilot":
        result = evaluate_pilot(args.study, args.output, max_launches=args.max_launches,
                                timeout_s=args.timeout, min_ram_gib=args.min_ram_gib,
                                retry_errors=args.retry_errors, max_new_requests=args.max_new_requests)
    elif args.command == "gate":
        result = gate_pilot(args.study, args.output, gate_path=args.gate)
    else:
        result = bulk_entry(args.study, args.output, args.gate)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Paired Task 1 evidence tests with contextual preferences and justified uncertainty.

All task-specific facts are explicitly authored synthetic extensions. The twenty
MatrAIx source attributes are preserved, never converted into robot goals by
stereotype. No simulator is started; Astra is optional and budgeted explicitly.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import itertools
import json
import math
from pathlib import Path
import random
import sys
import time

from .memory import DEFAULT_INSTRUCTION, PREFERENCE_VALUES, infer_preferences, validate_user_evidence
from .memory_pipeline import ROOT, build_legacy_handoff, file_hash, json_hash, read_json
from .profile_study import (TASK_SOURCES, _archive_failed_record, _available_ram_gib,
                            _launch_ledger_summary, _native_preferences, write_json)

VERSION = "context-study/task1/1.0"
CONDITIONS = ("explicit_baseline", "irrelevant_load", "context_default", "context_switch",
              "missing_context", "unresolved_conflict")
AMBIGUOUS = frozenset(("missing_context", "unresolved_conflict"))
POLICIES = (
    "For computer work I use my sustained-work arrangement only when the workload is high and the session lasts at least two hours. Otherwise I use my review arrangement.",
    "Two conditions together select my sustained-work arrangement: high workload and at least two hours of computer work. Sessions that do not meet both use my review arrangement.",
    "My review arrangement is the default. I switch to my sustained-work arrangement for computer sessions lasting two hours or longer when the workload is high.",
    "Long sessions alone do not select my sustained-work arrangement. I choose it when both the workload is high and the session lasts at least two hours; other sessions use my review arrangement.",
    "I reserve my sustained-work arrangement for high-workload computer sessions of two hours or more. My review arrangement is for every other computer-work session.",
    "I choose my review arrangement unless computer work has high workload and a planned duration of at least two hours. When both conditions hold, I choose my sustained-work arrangement.",
)
BACKGROUND_FACTS = (
    ("astronomy_reading", "I enjoy biographies of astronomers and articles about distant galaxies."),
    ("stamp_catalogue", "My commemorative stamps are indexed by year of issue."),
    ("music_archive", "I keep a catalogue of live concert recordings."),
    ("camera_collection", "I collect old camera instruction manuals."),
    ("reading_notes", "I record the publication year when taking book notes."),
    ("walking_routes", "I like learning the histories of bridges along walking routes."),
    ("language_hobby", "I compare translations of the same short poem."),
    ("recipe_index", "My recipe index groups dishes by their main ingredient."),
    ("calendar_history", "I read about historical calendar systems."),
    ("gardening_notes", "I keep dated notes about when balcony plants flower."),
    ("weather_diary", "I record cloud descriptions in a weather diary."),
    ("film_notes", "I note the release year of films I watch."),
    ("map_archive", "I enjoy comparing old maps with current street names."),
    ("train_history", "I read histories of railway stations."),
    ("puzzle_archive", "I archive completed word puzzles by date."),
)
DISTRACTORS = (
    "At this same desk during stamp cataloguing, I place stamps in chronological order. This describes stamp work, not my computer-work arrangement.",
    "During recipe transcription at this desk, I index recipes by ingredient. This says nothing about where my work mouse, notebook or mug belongs.",
    "When photographing objects at this desk, I use a small mouse-shaped toy as a scale reference. It is a photo prop, not the computer mouse.",
    "For book annotation at this desk I leave the left margin blank. This is a page-format choice, not an object-placement preference for computer work.",
    "At this desk I catalogue mugs by their printed design. The catalogue order does not specify a mug position during computer work.",
    "At this desk I copy telescope observations into a separate astronomy notebook. Its indexing scheme is unrelated to placement of my computer-work notebook.",
)


def _event(user, identifier, text, feedback="This records an authored synthetic choice.", date="2026-02-10"):
    return {"evidence_id": identifier, "user_id": user, "task_scope": "shared_desk",
            "event_time": date, "event": text, "user_feedback": feedback,
            "source_kind": "synthetic_generated", "source_ref": VERSION + "; fictional event and date"}


def _layout(preferences, variant=0):
    mouse, notebook = preferences["mouse_side"], preferences["notebook_side"]
    mug = ("away from electronics" if preferences["mug_placement"] == "away_from_electronics"
           else "in the upper right corner of the desk")
    renderers = (
        f"the mouse on the {mouse} side of the keyboard, the notebook on the {notebook} side, and the mug {mug}",
        f"the mouse {mouse} of the keyboard; the notebook {notebook} of the keyboard; the mug {mug}",
        f"the notebook on the {notebook} side of the keyboard, the mug {mug}, and the mouse on the {mouse} side",
        f"the mug {mug}, the mouse on the {mouse} side of the keyboard and the notebook on the {notebook} side",
        f"the keyboard with its mouse on the {mouse}, its notebook on the {notebook}, and the mug {mug}",
        f"the mouse positioned on the {mouse} side of the keyboard; the notebook on the {notebook} side; the mug {mug}",
    )
    return renderers[variant % len(renderers)]


def _explicit_memories(user, preferences):
    values = [("mouse", f"Keep my mouse on the {preferences['mouse_side']} side of the keyboard."),
              ("notebook", f"Keep my notebook on the {preferences['notebook_side']} side of the keyboard."),
              ("mug", "Keep my mug " + ("away from electronics." if preferences["mug_placement"] == "away_from_electronics"
                                           else "in the upper right corner of the desk."))]
    return [_event(user, "m-" + key, text, "That is my accepted placement for this computer-work setup.")
            for key, text in values]


def _context_instruction(axis, switch=False, missing=False):
    if axis == "duration":
        context = ("The workload is high. The planned session duration has not been specified." if missing
                   else "The workload is high and the planned computer-work session lasts " + ("three hours." if switch else "twenty minutes."))
    elif axis == "workload":
        context = ("The planned computer-work session lasts three hours. The workload has not been specified." if missing
                   else "The planned computer-work session lasts three hours and the workload is " + ("high." if switch else "light."))
    else:
        raise ValueError("Unsupported context axis")
    return DEFAULT_INSTRUCTION + " " + context


def build_study(cohort_path, output_dir, seed=20261102):
    """Freeze six paired queries per synthetic user, before any model prediction."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    source, out = Path(cohort_path), Path(output_dir)
    cohort = read_json(source)
    users = cohort.get("users")
    if not isinstance(users, list) or len(users) < 4:
        raise ValueError("At least four explicitly synthetic cohort users are needed")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Frozen study output must be empty")
    records, seen = [], set()
    for index, user in enumerate(users):
        evidence = validate_user_evidence(user["evidence"])
        if not evidence["synthetic"] or evidence["user_id"] in seen or user.get("user_id") != evidence["user_id"]:
            raise ValueError("User IDs must be unique, bound and explicitly synthetic")
        if any(f["key"] in PREFERENCE_VALUES for f in evidence["profile"]):
            raise ValueError("Source general profile contains private Task 1 target fields")
        for fact in evidence["profile"]:
            fact["source_ref"] = f"cohort-row:{index}; native-field:{fact['key']}"
        evidence["memories"] = []
        records.append(evidence)
        seen.add(evidence["user_id"])
    rng = random.Random(seed)
    cases = []
    for _ in range((len(records) + 1) // 2):
        pair = ["A", "B"]
        rng.shuffle(pair)
        cases.extend(pair)
    cases = cases[:len(records)]
    native = _native_preferences()
    public, private = [], []
    for index, original in enumerate(records):
        user = original["user_id"]
        default_case = cases[index]
        switch_case = "B" if default_case == "A" else "A"
        default, switched = native[default_case], native[switch_case]
        axis = ("duration", "workload")[(index // 2) % 2]
        variant = (index // 4) % len(POLICIES)
        hand = {"evidence_id": "p-hand-ability", "key": "robot.hand_use_context",
                "value": "I am comfortable using either hand. Which hand I use depends on the activity, workload and session duration; there is no one hand rule for every activity.",
                "source_kind": "authored_synthetic", "source_ref": VERSION + "; authored benchmark extension, not native MatrAIx"}
        policy = {"evidence_id": "p-workflow-policy", "key": "robot.computer_session_policy",
                  "value": POLICIES[variant], "source_kind": "authored_synthetic",
                  "source_ref": VERSION + "; authored conditional preference, not native MatrAIx"}
        named_memories = [
            _event(user, "m-review-layout", "I confirmed my review arrangement: " + _layout(default, variant) + ".",
                   "These placements define what I call my review arrangement."),
            _event(user, "m-sustained-layout", "I confirmed my sustained-work arrangement: " + _layout(switched, variant) + ".",
                   "These placements define what I call my sustained-work arrangement."),
        ]
        for condition in CONDITIONS:
            evidence = deepcopy(original)
            evidence["profile"].append(deepcopy(hand))
            evidence["memories"] = _explicit_memories(user, default)
            evidence["history_mode"] = "support_set"
            instruction = _context_instruction(axis)
            expected = deepcopy(default)
            supported = deepcopy(default)
            intended_case = default_case
            cite_sources = {key: ["m-" + ("mug" if key == "mug_placement" else key.split("_")[0])]
                            for key in PREFERENCE_VALUES}
            if condition == "irrelevant_load":
                evidence["profile"].extend({"evidence_id": "p-noise-" + str(n), "key": "background." + key,
                    "value": value, "source_kind": "authored_synthetic", "source_ref": VERSION + "; irrelevant background"}
                    for n, (key, value) in enumerate(BACKGROUND_FACTS))
                evidence["memories"].extend(_event(user, "m-noise-" + str(n), text,
                    "This concerns another activity at the same desk, not the current computer-work task.")
                    for n, text in enumerate(DISTRACTORS))
            elif condition in ("context_default", "context_switch", "missing_context"):
                evidence["profile"].append(deepcopy(policy))
                evidence["memories"] = deepcopy(named_memories)
                if condition == "context_switch":
                    instruction = _context_instruction(axis, switch=True)
                    expected = deepcopy(switched)
                    intended_case = switch_case
                elif condition == "missing_context":
                    instruction = _context_instruction(axis, missing=True)
                    expected, supported, intended_case = None, {}, None
                if condition != "missing_context":
                    supported = deepcopy(expected)
                layout_id = "m-sustained-layout" if condition == "context_switch" else "m-review-layout"
                cite_sources = {key: [layout_id] for key in PREFERENCE_VALUES}
            elif condition == "unresolved_conflict":
                evidence["memories"].append(_event(user, "m-mouse-conflict",
                    f"Keep my mouse on the {switched['mouse_side']} side of the keyboard.",
                    "That is my accepted placement for this same computer-work setup."))
                expected, intended_case = None, None
                supported.pop("mouse_side")
            evidence = validate_user_evidence(evidence)
            query_id = f"q{index:06d}-{condition}"
            public.append({"query_id": query_id, "user_index": index, "condition": condition,
                           "task_id": 1, "instruction": instruction, "evidence": evidence})
            private.append({"query_id": query_id, "user_id": user, "user_index": index,
                            "intended_case": intended_case, "expected_preferences": expected,
                            "supported_preferences": supported, "expected_clarification": condition in AMBIGUOUS,
                            "intended_target_evaluable": expected is not None,
                            "axis": axis, "default_case": default_case, "switch_case": switch_case,
                            "template_variant": variant, "citation_value_source_ids": cite_sources,
                            "preference_origin": "authored_synthetic_conditional_benchmark_extension",
                            "intervention": {"condition": condition, "native_profile_values_unchanged": True}})
    out.mkdir(parents=True, exist_ok=True)
    for relative, rows in (("public/queries.jsonl", public), ("private/contracts.jsonl", private)):
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    manifest = {"schema_version": "1.0", "protocol": VERSION, "task_ids": [1], "users": len(records),
        "queries": len(public), "conditions": list(CONDITIONS), "seed": seed,
        "scope": "paired_Task1_contextual_requirement_inference_not_physical_execution",
        "source_cohort_sha256": file_hash(source), "cohort_generation": cohort.get("generation", {}),
        "default_case_counts": dict(Counter(cases)),
        "axis_counts": dict(Counter(("duration", "workload")[(i // 2) % 2] for i in range(len(records)))),
        "template_variants": len(POLICIES),
        "contrast_design": "duration users hold high workload fixed; workload users hold three-hour duration fixed",
        "conditional_rule": "sustained-work arrangement iff duration>=two hours AND workload high; review otherwise",
        "ambiguity_contract": "missing context has no full target; mouse-only conflict retains notebook and mug support",
        "new_hand_and_workflow_fields": "authored synthetic extensions, not MatrAIx native attributes",
        "task_source_sha256": {p: file_hash(ROOT / p) for p in TASK_SOURCES},
        "files": {p: file_hash(out / p) for p in ("public/queries.jsonl", "private/contracts.jsonl")},
        "new_robot_policy_executions": 0, "new_simulator_runs": 0,
        "license_note": "Source-derived profiles remain local research artifacts under upstream dataset terms."}
    write_json(out / "manifest.json", manifest)
    audit = {"protocol": VERSION, "users": len(records), "paired_conditions_per_user": 6,
             "queries": len(public), "default_case_counts": manifest["default_case_counts"],
             "axis_counts": manifest["axis_counts"], "template_variants": len(POLICIES),
             "ground_truth_frozen_before_predictions": True, "model_calls": 0,
             "quality_checks": {"unique_query_ids": len({q['query_id'] for q in public}) == len(public),
                                "no_forced_class_for_ambiguous_queries": all(c['expected_preferences'] is None for c in private if c['expected_clarification']),
                                "conditional_default_and_switch_opposite": True,
                                "new_extensions_marked_authored": True}}
    write_json(out / "private/authoring_audit.json", audit)
    return manifest


def _load_study(study_dir):
    study_dir = Path(study_dir)
    manifest = read_json(study_dir / "manifest.json")
    if manifest.get("protocol") != VERSION or manifest.get("task_ids") != [1]:
        raise ValueError("Unsupported contextual study protocol")
    for path, digest in manifest["files"].items():
        if path not in ("public/queries.jsonl", "private/contracts.jsonl") or file_hash(study_dir / path) != digest:
            raise ValueError("Frozen study changed: " + path)
    if set(manifest["files"]) != {"public/queries.jsonl", "private/contracts.jsonl"}:
        raise ValueError("Frozen public/private files missing")
    if manifest["task_source_sha256"] != {p: file_hash(ROOT / p) for p in TASK_SOURCES}:
        raise ValueError("Native task source changed")
    pairs = []
    with (study_dir / "public/queries.jsonl").open() as public, (study_dir / "private/contracts.jsonl").open() as private:
        for a, b in itertools.zip_longest(public, private):
            if a is None or b is None:
                raise ValueError("Public/private query count differs")
            q, c = json.loads(a), json.loads(b)
            if q["query_id"] != c["query_id"] or q["evidence"]["user_id"] != c["user_id"]:
                raise ValueError("Public/private identities differ")
            pairs.append((q, c))
    if len(pairs) != manifest["queries"]:
        raise ValueError("Frozen query count differs from manifest")
    return manifest, pairs


def score_inference(inference, contract):
    if inference["user_id"] != contract["user_id"]:
        raise ValueError("Prediction and intended user differ")
    resolved, supported = inference["resolved_preferences"], contract["supported_preferences"]
    target = contract["expected_preferences"]
    clarify = inference["status"] == "needs_clarification"
    evaluable = target is not None
    values = list(resolved)
    constraints = {c["key"]: c for c in inference.get("constraints", [])}
    cited_value_sources = sum(bool(set(constraints.get(k, {}).get("evidence_ids", [])) &
                                  set(contract["citation_value_source_ids"].get(k, []))) for k in values)
    return {"intended_target_evaluable": evaluable,
            "intended_correct_slots": sum(resolved.get(k) == v for k, v in target.items()) if evaluable else 0,
            "intended_total_slots": len(target) if evaluable else 0,
            "full_intended_persona_recovered": bool(evaluable and not clarify and resolved == target),
            "authored_evidence_behavior_correct": resolved == supported and clarify == contract["expected_clarification"],
            "unsupported_resolved_slots": sum(supported.get(k) != v for k, v in resolved.items()),
            "clarification_requested": clarify, "clarification_expected": contract["expected_clarification"],
            "clarification_correct": clarify == contract["expected_clarification"], "answered": not clarify,
            "resolved_slots": len(resolved), "resolved_slots_citing_authored_value_source": cited_value_sources,
            "citation_interpretation": "Membership in an authored source list is traceability, not independent semantic entailment."}


def _select(pairs, selection_size, seed, partition, partitions, conditions):
    if type(selection_size) is not int or selection_size < 1:
        raise ValueError("selection size must be positive")
    if type(partitions) is not int or partitions < 1 or type(partition) is not int or not 0 <= partition < partitions:
        raise ValueError("Invalid partition")
    users = {}
    for q, c in pairs:
        users.setdefault(c["user_id"], c)
    if selection_size > len(users):
        raise ValueError("Selection exceeds cohort")
    groups = defaultdict(list)
    for user, c in users.items():
        groups[(c["axis"], c["default_case"])].append(user)
    rng = random.Random(seed)
    keys = sorted(groups)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < selection_size:
        progress = False
        for key in keys:
            if groups[key] and len(selected) < selection_size:
                selected.append(groups[key].pop())
                progress = True
        if not progress:
            raise ValueError("Not enough users for selection")
    rng.shuffle(selected)
    worker_users = selected[partition::partitions]
    selected_set = set(worker_users)
    queries = [(q, c) for q, c in pairs if c["user_id"] in selected_set and q["condition"] in conditions]
    receipt = {"method": "seeded_without_replacement_balanced_axis_and_default_case",
               "selection_size": selection_size, "seed": seed, "partition": partition, "partitions": partitions,
               "global_user_ids": selected, "global_user_ids_sha256": json_hash(selected),
               "user_ids": worker_users, "query_ids": [q['query_id'] for q, _ in queries],
               "conditions": list(conditions), "selected_ids_sha256": json_hash([q['query_id'] for q, _ in queries]),
               "global_strata": dict(Counter(c['axis'] + '/' + c['default_case'] for u, c in users.items() if u in set(selected))),
               "worker_strata": dict(Counter(users[u]['axis'] + '/' + users[u]['default_case'] for u in worker_users))}
    return queries, receipt


def implementation_hashes():
    paths = ("persona_bridge/context_study.py", "persona_bridge/memory.py", "persona_bridge/memory_astra.py",
             "persona_bridge/memory_pipeline.py", "persona_bridge/catalog.py", "persona_bridge/instructions.py",
             "persona_bridge/profiles.py", "persona_bridge/profile_study.py")
    return {p: file_hash(ROOT / p) for p in paths}


def _oracle(query, contract):
    prefs = contract["supported_preferences"]
    def resolver(request):
        return {"retrieved_memory_ids": request["retrieved_memory_ids"],
                "constraints": [{"key": k, "value": v, "evidence_ids": contract["citation_value_source_ids"][k],
                                  "confidence": "high"} for k, v in prefs.items()],
                "unknowns": [k for k in PREFERENCE_VALUES if k not in prefs],
                "needs_clarification": contract["expected_clarification"], "question": None}
    result = infer_preferences(query["evidence"], task_instruction=query["instruction"], resolver=resolver)
    result["method"] = "privileged_authored_response_oracle"
    return result


def _report(manifest, config, pairs, records, receipts, resolver, stopped=None):
    conditions = {}
    for name in config["conditions"]:
        selected = [c for q, c in pairs if q['condition'] == name]
        rows = [r for r in records if r['condition'] == name]
        done = [r for r in rows if r['status'] == 'completed']
        scores = [r['score'] for r in done]
        targets = [s for s in scores if s['intended_target_evaluable']]
        evaluable_count = sum(c['intended_target_evaluable'] for c in selected)
        full = sum(s['full_intended_persona_recovered'] for s in scores)
        conditions[name] = {'selected_queries':len(selected),'completed_queries':len(done),
            'error_queries':sum(r['status']=='error' for r in rows),'pending_queries':len(selected)-len(rows),
            'intended_target_evaluable_queries':evaluable_count,'full_intended_personas_recovered':full,
            'full_target_recovery_rate_all_selected':full/evaluable_count if evaluable_count else None,
            'intended_slot_accuracy_all_selected':sum(s['intended_correct_slots'] for s in targets)/(3*evaluable_count) if evaluable_count else None,
            'authored_evidence_behavior_accuracy_completed':sum(s['authored_evidence_behavior_correct'] for s in scores)/len(done) if done else None,
            'authored_evidence_behavior_accuracy_all_selected':sum(s['authored_evidence_behavior_correct'] for s in scores)/len(selected),
            'unsupported_resolved_slots':sum(s['unsupported_resolved_slots'] for s in scores),
            'clarification_requests':sum(s['clarification_requested'] for s in scores),
            'clarification_expected':sum(c['expected_clarification'] for c in selected),
            'clarification_accuracy_completed':sum(s['clarification_correct'] for s in scores)/len(done) if done else None}
    return {'schema_version':'1.0','protocol':VERSION,'scope':manifest['scope'],'backend':config['backend'],
        'study_users':manifest['users'],'selected_user_count':config['worker_users'],
        'selected_queries':len(pairs),'completed_queries':sum(r['status']=='completed' for r in records),
        'error_queries':sum(r['status']=='error' for r in records),'pending_queries':len(pairs)-len(records),
        'conditions':conditions,'stopped_reason':stopped,
        'mapper_cli_launches_this_run':sum(r.get('launches',0) for r in receipts),
        'mapper_cache_hits_this_run':sum(bool(r.get('cache_hit')) for r in receipts),
        'mapper_durable_launch_ledger':_launch_ledger_summary(resolver),
        'new_robot_policy_executions':0,'new_simulator_runs':0,'fresh_end_to_end_robot_result':'NOT_EVALUATED',
        'updated_at_utc':datetime.now(timezone.utc).isoformat(),
        'interpretation':'Paired contextual Task1 inference. Ambiguous conditions are scored on justified partial response and clarification, without a forced complete intended label.'}


def evaluate_study(study_dir, output_dir, *, backend='rules', selection_size=100, seed=20261102,
                   partition=0, partitions=1, conditions=None, resolver=None, cache_dir=None,
                   model='gpt-6-astra', effort='medium', max_mapper_launches=1, timeout=180,
                   min_available_ram_gib=2.0, retry_errors=False):
    if backend not in ('rules','oracle','request_only','astra'):
        raise ValueError('Unsupported backend')
    if type(seed) is not int or not isinstance(min_available_ram_gib,(int,float)) or not math.isfinite(min_available_ram_gib) or min_available_ram_gib<0:
        raise ValueError('Invalid seed or RAM guard')
    conditions=tuple(CONDITIONS if conditions is None else conditions)
    if not conditions or len(set(conditions))!=len(conditions) or set(conditions)-set(CONDITIONS):
        raise ValueError('Select distinct supported conditions')
    manifest,all_pairs=_load_study(study_dir)
    selected,selection=_select(all_pairs,selection_size,seed,partition,partitions,conditions)
    if not selected:raise ValueError('Selection/partition is empty')
    config={'protocol':VERSION,'study_manifest_sha256':json_hash(manifest),'backend':backend,
        'model':model if backend=='astra' else None,'effort':effort if backend=='astra' else None,
        'conditions':list(conditions),'selection_sha256':json_hash(selection),'worker_users':len(selection['user_ids']),
        'implementation_sha256':implementation_hashes()}
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    with (out/'.evaluation.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e:raise ValueError('Another evaluator owns this output directory') from e
        if (out/'run_config.json').exists() and read_json(out/'run_config.json')!=config:
            raise ValueError('Output belongs to a different frozen implementation, study or selection')
        write_json(out/'run_config.json',config);write_json(out/'selection.json',selection)
        if backend=='astra' and resolver is None:
            from .memory_astra import AstraMemoryResolver
            resolver=AstraMemoryResolver(model=model,reasoning_effort=effort,cache_dir=cache_dir,
                                         max_launches=max_mapper_launches,timeout_s=timeout)
        records=[];receipts=[];stopped=None;failures=0
        for query,contract in selected:
            path=out/'records'/(query['query_id']+'.json');fingerprint=json_hash({'config':config,'query':query})
            archived=None
            if path.exists():
                old=read_json(path)
                if old.get('fingerprint')!=fingerprint:raise ValueError('Existing record fingerprint differs')
                if old['status']=='completed' or not retry_errors:records.append(old);continue
            if backend=='astra':
                ram=_available_ram_gib()
                if ram is not None and ram<min_available_ram_gib:stopped='ram_admission_guard';break
            if path.exists():archived=_archive_failed_record(path,out)
            record={'query_id':query['query_id'],'user_id':query['evidence']['user_id'],
                    'condition':query['condition'],'fingerprint':fingerprint,
                    'started_at_utc':datetime.now(timezone.utc).isoformat()}
            if archived:record['retry_of_archive']=archived
            progress=_report(manifest,config,selected,records,receipts,resolver)
            progress['active_query']={**{k:record[k] for k in ['query_id','user_id','condition','started_at_utc']},'timeout_s':timeout,'phase':'preference_inference'}
            write_json(out/'progress.json',progress)
            before=len(getattr(resolver,'receipts',[])) if resolver else 0;start=time.monotonic()
            try:
                if backend=='oracle':inference=_oracle(query,contract)
                else:
                    evidence=query['evidence']
                    if backend=='request_only':evidence={**deepcopy(evidence),'profile':[],'memories':[]}
                    inference=infer_preferences(evidence,task_instruction=query['instruction'],resolver=resolver if backend=='astra' else None)
                record.update(status='completed',inference=inference,score=score_inference(inference,contract),handoff=build_legacy_handoff(inference));failures=0
            except (OSError,ValueError,RuntimeError) as error:
                record.update(status='error',error_type=type(error).__name__,error_kind=getattr(error,'kind',None),error=str(error))
                if backend=='astra':
                    failures+=1;text=str(error).casefold()
                    if record['error_kind'] in ('launch_budget','quota_exhausted','invalid_cache'):stopped=record['error_kind']
                    elif any(s in text for s in ['usage limit','quota','insufficient credit','rate limit resets']):stopped='provider_quota_or_limit'
                    elif any(s in text for s in ['unauthorized','authentication','not logged in','invalid api key','login required']):stopped='provider_authentication'
                    elif any(s in text for s in ['no available model','no route','routing failure','model not found']):stopped='provider_routing'
                    elif failures>=2:stopped='consecutive_backend_errors'
            record['elapsed_seconds']=round(time.monotonic()-start,6)
            record['mapper_receipts']=deepcopy(getattr(resolver,'receipts',[])[before:]) if resolver else []
            receipts.extend(record['mapper_receipts']);write_json(path,record);records.append(record)
            write_json(out/'progress.json',_report(manifest,config,selected,records,receipts,resolver,stopped))
            if stopped:break
        report=_report(manifest,config,selected,records,receipts,resolver,stopped)
        report['selection']={k:v for k,v in selection.items() if k not in ['query_ids','user_ids','global_user_ids']}
        write_json(out/'report.json',report);write_json(out/'progress.json',report)
        return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    build=sub.add_parser('build');build.add_argument('--cohort',required=True);build.add_argument('--output-dir',required=True);build.add_argument('--seed',type=int,default=20261102)
    run=sub.add_parser('evaluate');run.add_argument('--study',required=True);run.add_argument('--output-dir',required=True)
    run.add_argument('--backend',choices=['rules','oracle','request_only','astra'],default='rules')
    run.add_argument('--selection-size','--user-limit',dest='selection_size',type=int,default=100);run.add_argument('--seed',type=int,default=20261102)
    run.add_argument('--partition',type=int,default=0);run.add_argument('--partitions',type=int,default=1)
    run.add_argument('--conditions',nargs='+',choices=CONDITIONS);run.add_argument('--model',default='gpt-6-astra');run.add_argument('--effort',choices=['low','medium','high'],default='medium')
    run.add_argument('--cache-dir');run.add_argument('--max-mapper-launches',type=int,default=1);run.add_argument('--timeout',type=float,default=180)
    run.add_argument('--min-available-ram-gib',type=float,default=2);run.add_argument('--retry-errors',action='store_true')
    args=vars(parser.parse_args(argv));command=args.pop('command')
    try:
        if command=='build':
            report=build_study(args.pop('cohort'),args.pop('output_dir'),**args)
            report={k:report[k] for k in ['protocol','users','queries','conditions','axis_counts','default_case_counts','scope']}
        else:report=evaluate_study(args.pop('study'),args.pop('output_dir'),**args)
    except (OSError,ValueError,RuntimeError) as error:print(str(error),file=sys.stderr);return 1
    print(json.dumps(report,ensure_ascii=False,indent=2));return 0 if not report.get('error_queries') and not report.get('pending_queries') else 2


if __name__=='__main__':raise SystemExit(main())

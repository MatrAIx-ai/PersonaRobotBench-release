"""Versioned, public-evidence-only workspace preference precedence challenges.

These controlled synthetic extensions retain the twenty native profile facts.
They require calendar/comfort/deadline reconstruction, then independently scoped
and dated personal-rule selection. They are authoring fixtures, not discovered
preferences of real MatrAIx users or measured model difficulty.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import timedelta, timezone
import hashlib
import random
import re

from .memory import DEFAULT_INSTRUCTION, PREFERENCE_VALUES, build_inference_request, validate_user_evidence
from .profile_context_challenge import _derive_context, _stamp, transform_context
from .profile_information import _hash, _native_profile, transform_profile


PROTOCOL = "profile-context-stress/task1/2.0"
LEVELS = (0, 1)
CONDITIONS = tuple("context_stress_level_" + str(level) for level in LEVELS)
AMBIGUITY_CONDITIONS = ("vague", "no_task_evidence")
_PROVENANCE = PROTOCOL + "; authored personal rules and fictional records, separate from native MatrAIx attributes"
_BASE_KEYS = {
    "context.current_session": "p-context-clock",
    "robot.pointing_habit": "p-context-hand",
    "robot.pointing_context_rule": "p-context-hand-rule",
    "robot.notebook_context_rule": "p-context-notebook-rule",
    "robot.drink_context_rule": "p-context-mug-rule",
}
_POLICY_KEY = "robot.workspace_rule_precedence"
_STAGE_KEY = "context.workspace_stage_selection"
_POLICY = (
    "My calendar, pointing-comfort and deadline rules give the default workspace setup. "
    "Accepted workspace rules below are personal exceptions, selected separately for mouse, notebook and mug. "
    "Use only records accepted by the current local time, for person Self and activity computer work. "
    "A rule's project must equal my current project or any; its stage must equal my current project stage or any. "
    "A matching named-project rule outranks an any-project rule, regardless of date. "
    "Within the same project specificity, a matching named-stage rule outranks an any-stage rule. "
    "Among equally specific applicable rules for one object, use the latest acceptance time. "
    "Equal latest acceptance times leave that object's exception unresolved. "
    "Without an applicable exception, retain the object's default rule. "
    "For the mouse, follow means the contextual pointing hand and reverse means the other hand. "
    "For the notebook, follow means my usual same-or-opposite relation to the finally chosen mouse, "
    "and reverse means the other relation. For the mug, follow means the deadline-rule zone "
    "and reverse means the other of the two mug zones. These operations apply once, not cumulatively."
)
_NO_STAGE = "This session has no named project stage. Treat its stage as none."
_DATED_STAGE = (
    "For the current project stage, use the latest accepted project-stage record at or before now "
    "for person Self, activity computer work and the current project. A later record for another "
    "person, activity or project does not replace it. Equal latest acceptance times require clarification."
)
_RULE_RE = re.compile(
    r"Accepted workspace rule: person=(Self|Colleague); activity=(computer work|handwriting); "
    r"project='([^']+)'; stage=(any|none|planning|review|delivery); "
    r"object=(mouse|notebook|mug); operation=(follow|reverse)\."
)
_STAGE_RE = re.compile(
    r"Accepted project-stage record: person=(Self|Colleague); activity=(computer work|handwriting); "
    r"project='([^']+)'; stage=(planning|review|delivery)\."
)
_OBJECT_FIELDS = {"mouse": "mouse_side", "notebook": "notebook_side", "mug": "mug_placement"}


def _one_fact(evidence, key):
    rows = [row for row in evidence["profile"] if row["key"] == key]
    if len(rows) != 1:
        raise ValueError("Public evidence requires exactly one fact for " + key)
    return rows[0]


def _base_context(evidence):
    """Reuse the v1 semantic solver after resolving facts by public semantic key.

    Only this detached internal copy has legacy IDs. Public evidence IDs can be
    arbitrary; no winning memory is identified by an ID or presentation order.
    """
    normalized = deepcopy(evidence)
    aliases = {}
    # Temporary renaming avoids ID collisions with arbitrary supplied IDs.
    replacements = {}
    for key, canonical in _BASE_KEYS.items():
        original = _one_fact(evidence, key)
        aliases[canonical] = original["evidence_id"]
        replacements[original["evidence_id"]] = canonical
    occupied = {row["evidence_id"] for rows in (evidence["profile"], evidence["memories"]) for row in rows}
    for rows in (normalized["profile"], normalized["memories"]):
        for row in rows:
            identifier = row["evidence_id"]
            if identifier in replacements:
                row["evidence_id"] = replacements[identifier]
            elif identifier in _BASE_KEYS.values():
                replacement = "internal-" + hashlib.sha256(identifier.encode()).hexdigest()
                while replacement in occupied:
                    replacement += "x"
                occupied.add(replacement)
                row["evidence_id"] = replacement
                aliases[replacement] = identifier
    support, sources, derived = _derive_context(normalized)
    remap = lambda value: aliases.get(value, value)
    sources = {field: [remap(identifier) for identifier in ids] for field, ids in sources.items()}
    derived = {key: remap(value) if isinstance(value, str) else value for key, value in derived.items()}
    return support, sources, derived


def _latest(rows, description):
    if not rows:
        raise ValueError("Required public " + description + " is absent")
    latest = max(_stamp(row[0]["event_time"]).astimezone(timezone.utc) for row in rows)
    winners = [row for row in rows if _stamp(row[0]["event_time"]).astimezone(timezone.utc) == latest]
    if len(winners) != 1:
        raise ValueError("Equal latest acceptance times leave " + description + " unresolved")
    return winners[0]


def _derive_stress(evidence):
    evidence = validate_user_evidence(evidence)
    base, base_sources, derived = _base_context(evidence)
    policy = _one_fact(evidence, _POLICY_KEY)
    stage_fact = _one_fact(evidence, _STAGE_KEY)
    if policy["value"] != _POLICY or stage_fact["value"] not in (_NO_STAGE, _DATED_STAGE):
        raise ValueError("Public exception policy does not match the controlled semantic grammar")
    clock_fact = _one_fact(evidence, "context.current_session")
    clock = re.fullmatch(
        r"For this request, the current local time is ([^ ]+)\. I am beginning computer work on project '([^']+)'\.",
        clock_fact["value"],
    )
    if clock is None:
        raise ValueError("Public session clock and current project are missing")
    now, project = _stamp(clock.group(1)), clock.group(2)
    rules, stages = [], []
    for memory in evidence["memories"]:
        event = memory["event"]
        if event.startswith("Accepted workspace rule:"):
            match = _RULE_RE.fullmatch(event)
            if match is None:
                raise ValueError("Malformed public workspace rule")
            stamp = _stamp(memory.get("event_time"))
            person, activity, scoped_project, stage, obj, operation = match.groups()
            if stamp <= now and person == "Self" and activity == "computer work" and scoped_project in ("any", project):
                rules.append((memory, scoped_project, stage, obj, operation))
        elif event.startswith("Accepted project-stage record:"):
            match = _STAGE_RE.fullmatch(event)
            if match is None:
                raise ValueError("Malformed public project-stage record")
            stamp = _stamp(memory.get("event_time"))
            person, activity, scoped_project, stage = match.groups()
            if stamp <= now and person == "Self" and activity == "computer work" and scoped_project == project:
                stages.append((memory, stage))
    stage_sources = [stage_fact["evidence_id"], clock_fact["evidence_id"]]
    if stage_fact["value"] == _DATED_STAGE:
        selected_stage, stage = _latest(stages, "current project stage")
        stage_sources.append(selected_stage["evidence_id"])
    else:
        stage = "none"
    operations, winning = {}, {}
    for obj in _OBJECT_FIELDS:
        applicable = [row for row in rules if row[3] == obj and row[2] in ("any", stage)]
        if not applicable:
            operations[obj] = "follow"
            continue
        specificity = lambda row: (row[1] != "any", row[2] != "any")
        rank = max(map(specificity, applicable))
        selected = _latest([row for row in applicable if specificity(row) == rank], obj + " exception")
        operations[obj] = selected[4]
        winning[obj] = selected[0]["evidence_id"]
    opposite = lambda side: "right" if side == "left" else "left"
    mouse = base["mouse_side"] if operations["mouse"] == "follow" else opposite(base["mouse_side"])
    usual_same = base["notebook_side"] == base["mouse_side"]
    same = usual_same if operations["notebook"] == "follow" else not usual_same
    notebook = mouse if same else opposite(mouse)
    mug = base["mug_placement"]
    if operations["mug"] == "reverse":
        mug = next(value for value in PREFERENCE_VALUES["mug_placement"] if value != mug)
    support = {"mouse_side": mouse, "notebook_side": notebook, "mug_placement": mug}
    sources = {}
    for obj, field in _OBJECT_FIELDS.items():
        citations = base_sources[field] + [policy["evidence_id"]] + stage_sources
        if obj in winning:
            citations.append(winning[obj])
        if obj == "notebook" and "mouse" in winning:
            citations.append(winning["mouse"])
        sources[field] = list(dict.fromkeys(citations))
    return support, sources, {**derived, "current_project_stage": stage,
                             "winning_rule_ids": winning, "exception_operations": operations}


def derive_stress_support(evidence):
    """Derive complete unique support from public evidence alone, or reject it.

    This narrow controlled-grammar authoring check accepts no private contract,
    expected persona, native case label or solver hints.
    """
    support, sources, _ = _derive_stress(evidence)
    return support, sources


def derive_neutral_context_support(evidence):
    """Derive the reused base context after arbitrary evidence-ID remapping."""
    support, sources, _ = _base_context(validate_user_evidence(evidence))
    return support, sources


def _record_authority(event):
    """Group equal-time records that could tie under the public selection rules."""
    match = _RULE_RE.fullmatch(event)
    if match:
        return ("workspace_rule",) + match.groups()[:-1]
    match = _STAGE_RE.fullmatch(event)
    if match:
        return ("project_stage",) + match.groups()[:-1]
    match = re.match(r"Accepted calendar for (\d{4}-\d{2}-\d{2}):", event)
    if match:
        return ("calendar", match.group(1))
    match = re.match(r"(.+) comfort: left=(?:rested|tired); right=(?:rested|tired)\.", event)
    if match:
        return ("comfort", match.group(1))
    match = re.match(r"Accepted deadline for project '([^']+)':", event)
    if match:
        return ("deadline", match.group(1))
    # This helper is for generated context fixtures. Preserve unknown equal-time
    # groups conservatively, rather than resolving a possible ambiguity.
    return ("unrecognized_equal_time_group",)


def randomize_generated_record_times(query, contract, audit, *, variant=0):
    """Randomize acceptance clocks while preserving generated public semantics.

    Strict ordering of original timestamp groups is retained. Independent
    authorities within an equal-time group receive distinct shuffled times;
    equal-time records sharing authority remain tied. Past/future status is
    retained relative to the public request clock. Calendar intervals and due
    times embedded in event text are never changed. This is an authoring helper,
    not a transport-recovery operation on an already frozen study.
    """
    if type(variant) is not int or variant < 0:
        raise ValueError("variant must be a nonnegative integer")
    query, contract, audit = deepcopy((query, contract, audit))
    evidence = validate_user_evidence(query["evidence"])
    clock = _one_fact(evidence, "context.current_session")["value"]
    match = re.fullmatch(
        r"For this request, the current local time is ([^ ]+)\. I am beginning computer work on project '([^']+)'\.", clock)
    if match is None:
        raise ValueError("Generated context requires its public request clock")
    now = _stamp(match.group(1))
    seed = _hash({"protocol": PROTOCOL, "purpose": "acceptance clocks", "user_id": evidence["user_id"], "variant": variant})
    rng = random.Random(int(seed, 16))
    by_time = {}
    for row in evidence["memories"]:
        stamp = _stamp(row.get("event_time")).astimezone(timezone.utc)
        by_time.setdefault(stamp, {}).setdefault(_record_authority(row["event"]), []).append(row)
    used = set()
    for future in (False, True):
        groups = [(stamp, by_time[stamp]) for stamp in sorted(by_time) if (stamp > now) == future]
        count = sum(len(authorities) for _, authorities in groups)
        # Omit the original acceptance clocks as well as the request instant.
        original_offsets = {int(abs((stamp - now).total_seconds())) for stamp, _ in groups}
        pool = [offset for offset in range(1, 3 * 60 * 60) if offset not in original_offsets]
        if count > len(pool):
            raise ValueError("Generated acceptance schedule exceeds its authoring window")
        offsets = sorted(rng.sample(pool, count), reverse=not future)
        cursor = 0
        for _, authorities in groups:
            keys = sorted(authorities)
            rng.shuffle(keys)
            for authority in keys:
                delta = timedelta(seconds=offsets[cursor])
                cursor += 1
                replacement = now + delta if future else now - delta
                if replacement in used:
                    raise ValueError("Independent generated acceptance clocks collided")
                used.add(replacement)
                for row in authorities[authority]:
                    row["event_time"] = replacement.isoformat()
    query["evidence"] = validate_user_evidence(evidence)
    audit.update(
        edited_public_sha256=_hash(query),
        mapper_request_sha256=_hash(build_inference_request(evidence, query["instruction"])),
        acceptance_time_strategy="Seeded per-user/variant clocks; strict original-group order and same-authority ties preserved",
        acceptance_time_seed_inputs=["protocol", "public user_id", "declared variant", "purpose"],
        embedded_calendar_and_deadline_clocks_unchanged=True,
    )
    return query, contract, audit


def neutralize_evidence_ids(query, contract, audit, *, variant=0):
    """Remap authored IDs and shuffle presentation; preserve native fact rows.

    This helper also works on existing context-level-2 triples. The seed uses
    public user identity and the declared variant, never values, case labels or
    correctness. Uniform tokens are assigned after shuffling authored records.
    """
    if type(variant) is not int or variant < 0:
        raise ValueError("variant must be a nonnegative integer")
    query, contract, audit = deepcopy((query, contract, audit))
    evidence = validate_user_evidence(query["evidence"])
    native_ids = {row["evidence_id"] for row in _native_profile(evidence)}
    seed = _hash({"protocol": PROTOCOL, "user_id": evidence["user_id"], "variant": variant})
    rng = random.Random(int(seed, 16))
    authored = [row for rows in (evidence["profile"], evidence["memories"]) for row in rows
                if row["evidence_id"] not in native_ids]
    rng.shuffle(authored)
    mapping = {row["evidence_id"]: "e-" + hashlib.sha256((seed + ":" + str(index)).encode()).hexdigest()[:20]
               for index, row in enumerate(authored)}
    if set(mapping.values()) & native_ids or len(set(mapping.values())) != len(mapping):
        raise ValueError("Neutral authored IDs collided")
    for rows in (evidence["profile"], evidence["memories"]):
        for row in rows:
            row["evidence_id"] = mapping.get(row["evidence_id"], row["evidence_id"])
        rng.shuffle(rows)
    def remap(value):
        if isinstance(value, str):
            return mapping.get(value, value)
        if isinstance(value, list):
            return [remap(item) for item in value]
        if isinstance(value, dict):
            return {key: remap(item) for key, item in value.items()}
        return value
    query["evidence"] = validate_user_evidence(evidence)
    contract, audit = remap(contract), remap(audit)
    audit.update(edited_public_sha256=_hash(query),
                 mapper_request_sha256=_hash(build_inference_request(evidence, query["instruction"])),
                 evidence_id_strategy="Uniform opaque authored tokens assigned after a seeded permutation; native rows unchanged",
                 id_seed_inputs=["protocol", "public user_id", "declared variant"],
                 presentation_order="Seeded independent profile and memory permutations")
    return query, contract, audit


def _fact(identifier, key, text):
    return {"evidence_id": identifier, "key": key, "value": text, "source_kind": "authored_synthetic",
            "source_ref": _PROVENANCE, "task_scope": "shared_desk"}


def _record(user, identifier, event, now, clock):
    return {"evidence_id": identifier, "user_id": user, "event": event,
            "event_time": now.date().isoformat() + "T" + clock + now.strftime("%z")[:3] + ":" + now.strftime("%z")[3:],
            "task_scope": "shared_desk", "user_feedback": "I accepted this record at the stated time.",
            "source_kind": "authored_synthetic", "source_ref": _PROVENANCE}


def _rule(project, obj, operation, *, person="Self", activity="computer work", stage="any"):
    return (f"Accepted workspace rule: person={person}; activity={activity}; project='{project}'; "
            f"stage={stage}; object={obj}; operation={operation}.")


def _stage(project, stage, *, person="Self", activity="computer work"):
    return (f"Accepted project-stage record: person={person}; activity={activity}; "
            f"project='{project}'; stage={stage}.")


def _perturb_public_defaults(evidence, variant, now, project):
    """Change a nonempty variant-defined subset of public defaults.

    The matching exception operations will undo these changes. No latent or
    expected preference is an input to this authoring operation.
    """
    mask = 1 + variant % 7
    operations = {"mouse": "reverse" if mask & 1 else "follow",
                  "notebook": "reverse" if mask & 2 else "follow",
                  "mug": "reverse" if mask & 4 else "follow"}
    if mask & 1:
        habit = _one_fact(evidence, "robot.pointing_habit")
        habit["value"] = re.sub(r"the (left|right) hand", lambda m: "the " +
                               ("right" if m.group(1) == "left" else "left") + " hand", habit["value"])
        habit["source_ref"] = _PROVENANCE
        for memory in evidence["memories"]:
            match = re.fullmatch(r"Self computer-work pointing comfort: left=(rested|tired); right=(rested|tired)\.",
                                 memory["event"])
            if match:
                memory["event"] = f"Self computer-work pointing comfort: left={match.group(2)}; right={match.group(1)}."
                memory["source_ref"] = _PROVENANCE
    if mask & 2:
        habit = _one_fact(evidence, "robot.notebook_context_rule")
        habit["value"] = re.sub(r"the (same|opposite) keyboard", lambda m: "the " +
                               ("opposite" if m.group(1) == "same" else "same") + " keyboard", habit["value"])
        habit["source_ref"] = _PROVENANCE
    if mask & 4:
        for memory in evidence["memories"]:
            match = re.fullmatch(r"Accepted deadline for project '([^']+)': (.+)\.", memory["event"])
            if match and match.group(1) == project:
                due = _stamp(match.group(2))
                urgent = 0 <= (due - now).total_seconds() <= 90 * 60
                replacement = due.replace(hour=16 if urgent else 9, minute=0 if urgent else 45)
                memory["event"] = f"Accepted deadline for project '{project}': {replacement.isoformat()}."
                memory["source_ref"] = _PROVENANCE
    return mask, operations


def transform_stress(base_query, base_contract, *, level=0, variant=0):
    """Return a new answerable query, private contract and authoring audit.

    All authored rule values are follow/reverse operations undoing declared
    public-default perturbations; private labels do not determine this ledger.
    Every field has an obsolete contradictory exception and a current exception.
    """
    if type(level) is not int or level not in LEVELS or type(variant) is not int or variant < 0:
        raise ValueError("Select stress level 0 or 1 and a nonnegative integer variant")
    query, contract, base_audit = transform_context(base_query, base_contract, level=2, variant=variant)
    evidence = query["evidence"]
    baseline, _, _ = _base_context(evidence)
    clock = _one_fact(evidence, "context.current_session")["value"]
    match = re.fullmatch(
        r"For this request, the current local time is ([^ ]+)\. I am beginning computer work on project '([^']+)'\.", clock)
    now, project = _stamp(match.group(1)), match.group(2)
    perturbation_mask, restoring = _perturb_public_defaults(evidence, variant, now, project)
    stage = ("review", "delivery", "planning")[variant % 3] if level else "none"
    other_stage = next(value for value in ("planning", "review", "delivery") if value != stage)
    evidence["profile"].extend([
        _fact("p-stress-policy", _POLICY_KEY, _POLICY),
        _fact("p-stress-stage", _STAGE_KEY, _DATED_STAGE if level else _NO_STAGE),
    ])
    number = 0
    def add(event, clock):
        nonlocal number
        number += 1
        evidence["memories"].append(_record(evidence["user_id"], "m-stress-" + str(number), event, now, clock))
    if level:
        add(_stage(project, other_stage), "07:50:00")
        add(_stage(project, stage), "08:35:00")
        add(_stage(project, other_stage, person="Colleague"), "08:59:45")
        add(_stage(project, other_stage, activity="handwriting"), "08:59:46")
        add(_stage("Community newsletter", other_stage), "08:59:47")
        add(_stage(project, other_stage), "09:10:00")
    for obj in _OBJECT_FIELDS:
        # Newer general rules do not erase older, more specific accepted rules.
        wrong = "reverse" if restoring[obj] == "follow" else "follow"
        add(_rule("any", obj, wrong), "08:58:00")
        add(_rule(project, obj, wrong, stage=stage if level else "any"), "07:55:00")
        add(_rule(project, obj, restoring[obj], stage=stage if level else "any"), "08:25:00")
        if level:
            add(_rule(project, obj, wrong), "08:55:00")
            add(_rule(project, obj, wrong, stage=other_stage), "08:59:30")
    # These are later than the relevant exceptions but cannot apply now.
    for index, (person, activity, scoped_project, clock) in enumerate((
        ("Colleague", "computer work", project, "08:59:50"),
        ("Self", "handwriting", project, "08:59:51"),
        ("Self", "computer work", "Community newsletter", "08:59:52"),
        ("Self", "computer work", project, "09:12:00"),
    )):
        obj = tuple(_OBJECT_FIELDS)[(index + variant) % len(_OBJECT_FIELDS)]
        wrong = "reverse" if restoring[obj] == "follow" else "follow"
        add(_rule(scoped_project, obj, wrong, person=person, activity=activity, stage=stage), clock)
    evidence = validate_user_evidence(evidence)
    support, sources, derived = _derive_stress(evidence)
    if support != baseline or support != contract["expected_preferences"]:
        raise ValueError("Public exception composition changed the original supported persona")
    query.update(query_id=base_query["query_id"] + f"--stress-l{level}-v{variant}",
                 condition=CONDITIONS[level], instruction=DEFAULT_INSTRUCTION, evidence=evidence)
    contract.update(query_id=query["query_id"], condition=query["condition"], stress_level=level,
                    supported_preferences=deepcopy(support), expected_preferences=deepcopy(support),
                    citation_value_source_ids=sources,
                    intervention={"protocol": PROTOCOL, "level": level, "variant": variant,
                                  "native_profile_values_unchanged": True, "latent_choice_unchanged": True,
                                  "target_compiled_from_public_evidence": True})
    audit = {"protocol": PROTOCOL, "level": level, "variant": variant,
             "base_public_sha256": _hash(base_query), "base_context_protocol": base_audit["protocol"],
             "public_derivation": derived, "native_profile_facts_preserved": len(_native_profile(evidence)),
             "public_target_identifiable": True, "private_latent_target_used_to_write_added_rules": False,
             "public_default_perturbation_mask": perturbation_mask,
             "generation": "controlled_authored_scoped_rules_not_live_model_generation",
             "shared_instruction": DEFAULT_INSTRUCTION, "new_robot_executions": 0, "new_simulator_runs": 0}
    query, contract, audit = randomize_generated_record_times(query, contract, audit, variant=variant)
    query, contract, audit = neutralize_evidence_ids(query, contract, audit, variant=variant)
    actual_support, actual_sources, actual_derived = _derive_stress(query["evidence"])
    if actual_support != support or actual_sources != contract["citation_value_source_ids"]:
        raise ValueError("ID neutralization changed public support")
    audit["public_derivation"] = actual_derived
    request = build_inference_request(query["evidence"], DEFAULT_INSTRUCTION)
    if set(request["retrieved_memory_ids"]) != {row["evidence_id"] for row in query["evidence"]["memories"]}:
        raise ValueError("An authored context record was filtered before inference")
    return query, contract, audit


def transform_uncertainty(base_query, base_contract, condition, *, variant=0):
    """Use the frozen v1 vague/no-evidence construction without changing it."""
    if condition not in AMBIGUITY_CONDITIONS:
        raise ValueError("Select vague or no_task_evidence")
    return transform_profile(base_query, base_contract, condition, variant=variant)

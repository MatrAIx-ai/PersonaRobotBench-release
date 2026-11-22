"""Controlled Task 1 evidence levels with separate latent and public targets.

The twenty source attributes are immutable. Robot-specific memories and context
are authored evidence, and can be weakened or withheld without changing a user's
private latent preference. A hidden preference does not become public support.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import itertools
import json
import random
import re

from .general_profiles import load_feature_subset
from .memory import DEFAULT_INSTRUCTION, PREFERENCE_VALUES, _extract, build_inference_request, validate_user_evidence
from .profile_editor import _public_context


PROTOCOL = "profile-information/task1/1.0"
PRIMARY_CONDITIONS = ("explicit", "indirect", "vague", "no_task_evidence")
CONDITIONS = ("explicit", "indirect", "weak_sufficient", "compositional_history", "vague", "no_task_evidence")
AMBIGUOUS = ("vague", "no_task_evidence")
_PROVENANCE = PROTOCOL + "; controlled authored task evidence, separate from native profile attributes"
_VOCABULARY = (
    "In these work-session records, the pointing device means my mouse, the paper journal means my notebook, "
    "and the vessel means my mug. Keyboard flanks are described from my seated position facing the desk. "
    "The dry zone is away from electronics. The corner zone is the upper-right corner of the desk."
)
_VAGUE = {
    "mouse_side": "At a computer I sometimes use my left hand and sometimes my right hand. I have not settled on a current mouse side.",
    "notebook_side": "I keep notes within comfortable reach. The notebook may go on the left or on the right; my current position is undecided.",
    "mug_placement": "My mug may go in a separate dry area or near a desk corner. Which position feels suitable changes between sessions.",
}


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _native_profile(evidence):
    keys = {row["id"] for row in load_feature_subset()["dimensions"]}
    selected = [deepcopy(row) for row in evidence["profile"] if row["key"] in keys]
    if len(selected) != len(keys) or {row["key"] for row in selected} != keys:
        raise ValueError("The information study requires each of the twenty native profile keys exactly once")
    return selected


def _fact(identifier, key, text):
    return {"evidence_id": identifier, "key": key, "value": text,
            "source_kind": "authored_synthetic", "source_ref": _PROVENANCE,
            "task_scope": "shared_desk"}


def _event(user, identifier, text, *, date="2026-02-10", feedback="I accepted this setup for that work session."):
    return {"evidence_id": identifier, "user_id": user, "task_scope": "shared_desk",
            "event_time": date, "event": text, "user_feedback": feedback,
            "source_kind": "authored_synthetic", "source_ref": _PROVENANCE}


def _literal(field, value):
    if field == "mouse_side":
        return f"For this computer-work session, keep my mouse on the {value} side of the keyboard."
    if field == "notebook_side":
        return f"For this computer-work session, keep my notebook on the {value} side of the keyboard."
    if field == "mug_placement":
        return ("For this computer-work session, keep my mug away from electronics." if value == "away_from_electronics"
                else "For this computer-work session, keep my mug at the upper-right corner of the desk.")
    raise ValueError("Unknown Task 1 preference field")


def _indirect_layout(preferences):
    relation = "same" if preferences["mouse_side"] == preferences["notebook_side"] else "opposite"
    zone = "dry" if preferences["mug_placement"] == "away_from_electronics" else "corner"
    return (f"I operated the pointing device with my {preferences['mouse_side']} hand. "
        "Its keyboard flank matched that operating hand. "
        f"The paper journal occupied the {relation} keyboard flank relative to the pointing device. "
        f"The vessel occupied the {zone} zone.")


def _decode_indirect_layout(text):
    """Decode the controlled public relation grammar without a private target."""
    hand = re.findall(r"I operated the pointing device with my (left|right) hand\.", text)
    relation = re.findall(r"The paper journal occupied the (same|opposite) keyboard flank relative to the pointing device\.", text)
    zone = re.findall(r"The vessel occupied the (dry|corner) zone\.", text)
    if len(hand) != 1 or len(relation) != 1 or len(zone) != 1 or "Its keyboard flank matched that operating hand." not in text:
        raise ValueError("Invalid indirect public preference grammar")
    mouse = hand[0]
    notebook = mouse if relation[0] == "same" else ("right" if mouse == "left" else "left")
    return {"mouse_side": mouse, "notebook_side": notebook,
            "mug_placement": "away_from_electronics" if zone[0] == "dry" else "upper_right_corner"}


def _context_label(instruction):
    # Input grammar has already been checked by _public_context.
    workload = "light" if "workload is light" in instruction else "high"
    duration = "twenty minutes" if "twenty minutes" in instruction else "three hours"
    return f"workload={workload}; duration={duration}"


def _date_key(memory):
    value = memory.get("event_time")
    if not isinstance(value, str):
        raise ValueError("Dated evidence requires an event_time")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)


def _unique_latest(rows):
    latest = max(_date_key(row[0]) for row in rows)
    winners = [row for row in rows if _date_key(row[0]) == latest]
    if len(winners) != 1:
        raise ValueError("Equal-authority latest records need clarification")
    return winners[0]


def _guide_text(long_name, other_name):
    return (f"Computer-work guide: select arrangement {long_name} when workload is high and duration is at least two hours; "
            f"otherwise select arrangement {other_name}.")


def _revision_text(name, field, value, activity="Computer-work"):
    placement = _literal(field, value).removeprefix("For this computer-work session, ")
    return f"{activity} revision for arrangement {name}: " + placement


def derive_compositional_support(evidence):
    """Solve the authored public memory ledger without a latent preference.

    Layout aliases, contextual guide selection, temporal revisions and activity
    scope are parsed from supplied evidence. This solver is an authoring check;
    it does not run the learned mapper or certify arbitrary natural prose.
    """
    evidence = validate_user_evidence(evidence)
    contexts = [p for p in evidence["profile"] if p["evidence_id"] == "p-information-session"]
    vocabularies = [p for p in evidence["profile"] if p["evidence_id"] == "p-information-vocabulary"]
    if len(contexts) != 1 or len(vocabularies) != 1 or vocabularies[0]["value"] != _VOCABULARY:
        raise ValueError("Compositional evidence needs its public context and relation vocabulary")
    text = contexts[0]["value"]
    workload = re.findall(r"workload is (high|light)", text)
    duration = re.findall(r"lasts (twenty minutes|three hours)", text)
    if len(workload) != 1 or len(duration) != 1:
        raise ValueError("Compositional context requires one workload and duration")
    long_session = workload[0] == "high" and duration[0] == "three hours"
    layouts, guides, revisions = {}, [], []
    for memory in evidence["memories"]:
        event = memory["event"]
        layout = re.match(r"^Arrangement ([a-z]+): ", event)
        if layout:
            name = layout.group(1)
            if name in layouts:
                raise ValueError("Duplicate public arrangement alias")
            layouts[name] = (_decode_indirect_layout(event), memory["evidence_id"])
        guide = re.fullmatch(r"Computer-work guide: select arrangement ([a-z]+) when workload is high and duration is at least two hours; otherwise select arrangement ([a-z]+)\.", event)
        if guide:
            guides.append((memory, guide.group(1), guide.group(2)))
        revision = re.match(r"^Computer-work revision for arrangement ([a-z]+): ", event)
        if revision:
            values, blocked = _extract(event[revision.end():])
            fields = [key for key, found in values.items() if found]
            if blocked or len(fields) != 1 or len(values[fields[0]]) != 1:
                raise ValueError("A public computer-work revision must change one unambiguous field")
            revisions.append((memory, revision.group(1), fields[0], next(iter(values[fields[0]]))))
    if len(layouts) != 8 or len({_hash(values[0]) for values in layouts.values()}) != 8 or not guides:
        raise ValueError("Compositional evidence requires eight layouts and dated selection guides")
    guide, long_name, other_name = _unique_latest(guides)
    name = long_name if long_session else other_name
    if name not in layouts:
        raise ValueError("Guide refers to an unknown arrangement")
    supported, layout_id = layouts[name]
    supported = deepcopy(supported)
    sources = {key: [layout_id, guide["evidence_id"], "p-information-session", "p-information-vocabulary"]
               for key in PREFERENCE_VALUES}
    for key in PREFERENCE_VALUES:
        applicable = [r for r in revisions if r[1] == name and r[2] == key]
        if applicable:
            memory, _, _, value = _unique_latest(applicable)
            supported[key] = value
            sources[key].append(memory["evidence_id"])
    return supported, sources


def _compositional_evidence(base_query, context, native, variant):
    rng = random.Random(int(_hash({"source": base_query, "variant": variant})[:16], 16))
    labels = ["birch", "cedar", "copper", "dune", "elm", "fern", "grove", "harbor"]
    rng.shuffle(labels)
    keys = tuple(PREFERENCE_VALUES)
    configurations = [dict(zip(keys, values)) for values in itertools.product(*(PREFERENCE_VALUES[k] for k in keys))]
    target = context["expected"]
    field = keys[variant % len(keys)]
    previous = deepcopy(target)
    previous[field] = next(value for value in PREFERENCE_VALUES[field] if value != target[field])
    chosen = next(index for index, values in enumerate(configurations) if values == previous)
    selected = labels[chosen]
    alternatives = [name for name, values in zip(labels, configurations) if name != selected and values != target]
    alternate = rng.choice(alternatives)
    is_long = context["selected"] == "sustained"
    long_name, other_name = (selected, alternate) if is_long else (alternate, selected)
    evidence = {**deepcopy(context["evidence"]), "profile": deepcopy(native),
                "memories": [], "history_mode": "ordered"}
    evidence["profile"].extend([
        _fact("p-information-session", "context.computer_work_session", base_query["instruction"][len(DEFAULT_INSTRUCTION):].strip()),
        _fact("p-information-vocabulary", "context.workspace_vocabulary", _VOCABULARY),
        _fact("p-information-mode", "context.current_activity", "The current activity is computer work. My named arrangements have dated guides and accepted revisions for different activities."),
    ])
    user = evidence["user_id"]
    for number, (name, values) in enumerate(zip(labels, configurations)):
        evidence["memories"].append(_event(user, f"m-information-{number:02d}",
            f"Arrangement {name}: " + _indirect_layout(values), date="2026-01-01"))
    evidence["memories"].extend([
        _event(user, "m-information-08", _guide_text(other_name, long_name), date="2026-02-01"),
        _event(user, "m-information-09", _guide_text(long_name, other_name), date="2026-03-01",
               feedback="I accepted this as the replacement for my earlier computer-work guide."),
        _event(user, "m-information-10", _revision_text(selected, field, previous[field]), date="2026-02-10"),
        _event(user, "m-information-11", _revision_text(selected, field, target[field]), date="2026-03-10"),
        _event(user, "m-information-12", _revision_text(selected, field, previous[field], "Family-video-call"), date="2026-04-01",
               feedback="I accepted this choice for family video calls."),
    ])
    rng.shuffle(evidence["memories"])
    return evidence


def transform_profile(base_query, base_contract, condition, *, variant=0):
    """Return ``(query, private_contract, audit)`` at one evidence level.

    ``latent_preferences`` preserves the baseline user's authored private choice.
    ``supported_preferences`` records only what the supplied public evidence can
    establish; vague and absent evidence never receive a forced complete target.
    """
    if condition not in CONDITIONS:
        raise ValueError("Unsupported information condition")
    if type(variant) is not int or variant < 0:
        raise ValueError("variant must be a nonnegative integer")
    context = _public_context(base_query)
    target = context["expected"]
    if not isinstance(base_contract, dict) or (
        base_contract.get("query_id") != base_query["query_id"]
        or base_contract.get("user_id") != context["evidence"]["user_id"]
        or base_contract.get("expected_preferences") != target
        or base_contract.get("supported_preferences") != target
        or base_contract.get("expected_clarification") is not False):
        raise ValueError("Baseline private contract disagrees with independently parsed public evidence")
    original = context["evidence"]
    native = _native_profile(original)
    evidence = {**deepcopy(original), "profile": deepcopy(native), "memories": [], "history_mode": "support_set"}
    user = evidence["user_id"]
    supported, sources = {}, {key: [] for key in PREFERENCE_VALUES}
    context_fact = _fact("p-information-session", "context.computer_work_session",
                         base_query["instruction"][len(DEFAULT_INSTRUCTION):].strip())
    if condition == "explicit":
        evidence = deepcopy(original)
        if any(p["evidence_id"] == context_fact["evidence_id"] for p in evidence["profile"]):
            raise ValueError("Baseline contains reserved information evidence identifiers")
        evidence["profile"].append(context_fact)
        supported = deepcopy(target)
        sources = {key: [context["source_id"]] for key in PREFERENCE_VALUES}
    elif condition == "indirect":
        policy = next(p for p in original["profile"] if p["evidence_id"] == "p-workflow-policy")
        evidence["profile"].extend([deepcopy(policy), context_fact,
            _fact("p-information-vocabulary", "context.workspace_vocabulary", _VOCABULARY)])
        for label, identifier in (("review", "m-information-01"), ("sustained", "m-information-02")):
            title = "review" if label == "review" else "sustained-work"
            text = f"I accepted my {title} arrangement: " + _indirect_layout(context["layouts"][label])
            evidence["memories"].append(_event(user, identifier, text))
        chosen = evidence["memories"][0 if context["selected"] == "review" else 1]
        supported = _decode_indirect_layout(chosen["event"])
        sources = {key: [chosen["evidence_id"], "p-information-vocabulary", "p-workflow-policy", context_fact["evidence_id"]]
                   for key in PREFERENCE_VALUES}
        if variant % 2:
            evidence["memories"].reverse()
    elif condition == "weak_sufficient":
        # A qualified surface habit is resolved by an explicit, task-specific
        # selection rule and dated accepted examples matching the public context.
        evidence["profile"].extend([context_fact,
            _fact("p-information-vocabulary", "context.workspace_vocabulary", _VOCABULARY),
            _fact("p-information-selection", "robot.workspace_choice_rule",
                "I often hesitate over desk details and do not describe one arrangement as always best. "
                "For a planned computer-work session, use the most recent setup I accepted for a session "
                "matching both its workload and its duration.")])
        other = "sustained" if context["selected"] == "review" else "review"
        label = _context_label(base_query["instruction"])
        for identifier, date, preferences in (
            ("m-information-01", "2026-01-20", context["layouts"][other]),
            ("m-information-02", "2026-02-10", target),
        ):
            event = f"Computer-work session record ({label}). " + _indirect_layout(preferences)
            evidence["memories"].append(_event(user, identifier, event, date=date,
                feedback="I was initially undecided, but this setup felt comfortable and I accepted it for that session."))
        evidence["history_mode"] = "ordered"
        matching = [m for m in evidence["memories"] if f"({label})" in m["event"]]
        latest = max(matching, key=lambda m: datetime.fromisoformat(m["event_time"]).replace(tzinfo=timezone.utc))
        supported = _decode_indirect_layout(latest["event"])
        sources = {key: [latest["evidence_id"], "p-information-vocabulary", "p-information-selection", context_fact["evidence_id"]]
                   for key in PREFERENCE_VALUES}
        if variant % 2:
            evidence["memories"].reverse()
    elif condition == "compositional_history":
        evidence = _compositional_evidence(base_query, context, native, variant)
        supported, sources = derive_compositional_support(evidence)
    elif condition == "vague":
        field = tuple(PREFERENCE_VALUES)[variant % len(PREFERENCE_VALUES)]
        evidence["profile"].append(context_fact)
        evidence["memories"].append(_event(user, "m-information-01", _literal(field, target[field]),
            feedback="This is my confirmed choice for this computer-work session."))
        evidence["memories"].append(_event(user, "m-information-02",
            " ".join(_VAGUE[key] for key in PREFERENCE_VALUES if key != field),
            feedback="My setup habits vary between sessions."))
        extracted, blocked = _extract(evidence["memories"][0]["event"])
        if blocked or any(len(values) != (1 if key == field else 0) for key, values in extracted.items()):
            raise ValueError("Controlled single-field evidence failed public validation")
        supported = {field: next(iter(extracted[field]))}
        sources[field] = ["m-information-01"]
    # no_task_evidence deliberately leaves native attributes and an empty history.
    evidence = validate_user_evidence(evidence)
    if condition not in AMBIGUOUS and supported != target:
        raise ValueError("Compiled public target changed the baseline preference")
    if any(target.get(key) != value for key, value in supported.items()):
        raise ValueError("Public partial support conflicts with the latent preference")
    preserved = {p["evidence_id"]: p for p in evidence["profile"]}
    if any(preserved.get(p["evidence_id"]) != p for p in native):
        raise ValueError("A native profile fact changed")
    identifiable = len(supported) == len(PREFERENCE_VALUES)
    query = {**deepcopy(base_query), "condition": condition, "instruction": DEFAULT_INSTRUCTION, "evidence": evidence}
    query["query_id"] = base_query["query_id"] + "--information-" + condition + "-" + str(variant)
    contract = deepcopy(base_contract)
    contract.update(query_id=query["query_id"], condition=condition,
        latent_preferences=deepcopy(target), latent_case=base_contract.get("intended_case"),
        supported_preferences=deepcopy(supported), expected_preferences=deepcopy(target) if identifiable else None,
        expected_clarification=not identifiable, public_target_identifiable=identifiable,
        intended_target_evaluable=identifiable, intended_case=base_contract.get("intended_case") if identifiable else None,
        citation_value_source_ids=sources,
        intervention={"protocol": PROTOCOL, "condition": condition, "variant": variant,
                      "native_profile_values_unchanged": True,
                      "latent_choice_unchanged": True,
                      "target_compiled_from_public_evidence": True})
    request = build_inference_request(evidence, DEFAULT_INSTRUCTION)
    expected_memory_ids = {m["evidence_id"] for m in evidence["memories"]}
    if set(request["retrieved_memory_ids"]) != expected_memory_ids:
        raise ValueError("A constructed memory was filtered before the mapper")
    audit = {"protocol": PROTOCOL, "condition": condition, "variant": variant,
        "base_public_sha256": _hash(base_query), "edited_public_sha256": _hash(query),
        "mapper_request_sha256": _hash(request), "native_profile_facts_preserved": len(native),
        "removed_profile_ids": [p["evidence_id"] for p in original["profile"] if p["evidence_id"] not in preserved],
        "original_memory_ids": [m["evidence_id"] for m in original["memories"]],
        "public_target_identifiable": identifiable, "supported_fields": sorted(supported),
        "shared_instruction_unchanged_across_conditions": True,
        "latent_target_used_to_write_evidence": False,
        "generation": "controlled_authored_transform_not_live_model_generation",
        "new_robot_executions": 0}
    return query, contract, audit


# Descriptive alias for callers using the shorter transform terminology.
transform = transform_profile

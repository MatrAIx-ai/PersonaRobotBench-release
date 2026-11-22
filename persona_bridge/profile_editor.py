"""Semantically controlled model editing for paired profile robustness tests.

An editor chooses biographical details, presentation, and structured interventions.
This compiler preserves the original evidence atoms and renders every statement
that can change a desk preference from a checked public semantic recipe. The
private scoring contract never enters the editor request or supplies edit text.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re

from .context_study import POLICIES
from .memory import DEFAULT_INSTRUCTION, PREFERENCE_VALUES, _extract, validate_user_evidence


PROTOCOL = "model-profile-editor/task1/1.0"
CONDITIONS = ("background_noise", "scoped_contradiction", "temporal_revision",
              "unresolved_conflict", "missing_context")
_ORDERS = ("preserve", "reverse", "interleave")
_ACTIVITIES = ("alternate_work_session", "evening_gaming", "family_video_call")
_BACKGROUND = {
    "reading": ("reading biographies of astronomers", "comparing translations of poems", "reading histories of railway stations"),
    "music": ("collecting concert recordings", "learning folk songs", "listening to chamber music"),
    "food": ("trying regional soup recipes", "learning about bread fermentation", "collecting family recipes"),
    "travel": ("visiting botanical gardens", "learning the histories of bridges", "exploring historic railway routes"),
    "nature": ("identifying birdsong", "recording seasonal flowering dates", "learning about mountain geology"),
    "collecting": ("collecting commemorative stamps", "cataloguing old postcards", "studying antique coins"),
    "languages": ("learning conversational Portuguese", "comparing historical alphabets", "practising Italian pronunciation"),
    "film": ("watching silent films", "reading about animation history", "learning about documentary filmmaking"),
    "exercise": ("walking along coastal trails", "swimming at the community pool", "taking weekend dance classes"),
    "craft": ("learning ceramic glazing", "making paper sculptures", "restoring vintage bicycles"),
    "community": ("volunteering at a food garden", "organising neighbourhood walks", "helping at a local book exchange"),
    "science": ("following space missions", "learning about ocean currents", "reading about ancient ecosystems"),
    "games": ("solving crosswords", "learning chess openings", "collecting historical board games"),
    "history": ("studying historical calendars", "comparing old city maps", "reading about maritime trade"),
    "photography": ("photographing migrating birds", "learning about film development", "collecting camera manuals"),
    "writing": ("writing short travel essays", "recording family stories", "composing comic verse"),
}
_BACKGROUND_WORDINGS = (
    "I often spend free evenings {detail}.",
    "A recurring interest of mine is {detail}.",
    "I enjoy {detail} whenever I have spare time.",
)
_QUERY_FIELDS = {"query_id", "user_index", "condition", "task_id", "instruction", "evidence"}


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _object(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{name} requires exactly {sorted(keys)}")


def _choice(value, values, name):
    if not isinstance(value, str) or value not in values:
        raise ValueError(f"Unsupported {name}")


def _integer(value, lower, upper, name):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer in {lower}..{upper}")


def _public_context(query):
    """Recognize the frozen public conditional grammar, independently of gold."""
    if not isinstance(query, dict) or not set(query) <= _QUERY_FIELDS:
        raise ValueError("Only public query fields are accepted")
    if not {"query_id", "task_id", "instruction", "evidence"} <= set(query) or query["task_id"] != 1:
        raise ValueError("A public Task 1 query is required")
    if not isinstance(query["query_id"], str) or not query["query_id"].strip():
        raise ValueError("query_id must be a nonempty string")
    evidence = validate_user_evidence(query["evidence"])
    if not evidence["synthetic"]:
        raise ValueError("This editor protocol requires explicitly synthetic evidence")
    if any(item["evidence_id"].startswith("editor-") for kind in ("profile", "memories") for item in evidence[kind]):
        raise ValueError("Apply one editor recipe to an unedited baseline")
    policies = [p for p in evidence["profile"] if p["evidence_id"] == "p-workflow-policy"]
    if len(policies) != 1 or policies[0]["value"] not in POLICIES:
        raise ValueError("A frozen public two-context computer-work policy is required")
    memories = {m["evidence_id"]: m for m in evidence["memories"]}
    layouts = {}
    for label, identifier in (("review", "m-review-layout"), ("sustained", "m-sustained-layout")):
        if identifier not in memories:
            raise ValueError("Both named public layout memories are required")
        found, blocked = _extract(memories[identifier]["event"])
        if blocked or any(len(found[k]) != 1 for k in PREFERENCE_VALUES):
            raise ValueError("Named layout does not match the frozen positive preference grammar")
        layouts[label] = {key: next(iter(values)) for key, values in found.items()}
    if any(layouts["review"][key] == layouts["sustained"][key] for key in PREFERENCE_VALUES):
        raise ValueError("The paired context protocol requires two distinct values for every field")
    instruction = query["instruction"]
    if not isinstance(instruction, str) or not instruction.startswith(DEFAULT_INSTRUCTION + " "):
        raise ValueError("Expected the frozen shared instruction with a public work-session context")
    tail = instruction[len(DEFAULT_INSTRUCTION) + 1:]
    duration = re.fullmatch(r"The workload is high and the planned computer-work session lasts (twenty minutes|three hours)\.", tail)
    workload = re.fullmatch(r"The planned computer-work session lasts three hours and the workload is (light|high)\.", tail)
    if duration:
        axis, high, long = "duration", True, duration.group(1) == "three hours"
    elif workload:
        axis, high, long = "workload", workload.group(1) == "high", True
    else:
        raise ValueError("Expected a complete frozen duration or workload context")
    selected = "sustained" if high and long else "review"
    eligible = (["duration"] if high else []) + (["workload"] if long else [])
    return {"evidence": evidence, "layouts": layouts, "selected": selected,
            "expected": layouts[selected], "axis": axis, "eligible_axes": eligible,
            "source_id": "m-sustained-layout" if selected == "sustained" else "m-review-layout"}


def _response_schema(condition, request_id, axes):
    enum = lambda values: {"type": "string", "enum": list(values)}
    integer = {"type": "integer", "minimum": 0, "maximum": 2}
    background = {"type": "object", "additionalProperties": False,
        "required": ["topic", "choice", "wording"], "properties": {
            "topic": enum(_BACKGROUND), "choice": integer, "wording": integer}}
    intervention = {"type": "object", "additionalProperties": False,
        "required": ["field", "wording", "activity", "withhold_axis"], "properties": {
            "field": enum(PREFERENCE_VALUES), "wording": integer,
            "activity": enum(_ACTIVITIES), "withhold_axis": enum(axes)}}
    properties = {"schema_version": {"const": "1.0"}, "request_id": {"const": request_id},
        "condition": {"const": condition}, "background": {"type": "array", "minItems": 4,
        "maxItems": 16, "items": background}, "intervention": intervention,
        "profile_order": enum(_ORDERS), "memory_order": enum(_ORDERS)}
    return {"type": "object", "additionalProperties": False,
            "required": list(properties), "properties": properties}


def create_recipe(public_query, condition):
    """Return the complete public editor request; never accept a private contract.

    The editor chooses semantic controls and wording IDs. Free prose replacement
    is deliberately absent: an arbitrary rewrite cannot provide an independent
    guarantee that its evidence still supports the intended answer.
    """
    _choice(condition, CONDITIONS, "condition")
    context = _public_context(public_query)
    axes = context["eligible_axes"] if condition == "missing_context" else [context["axis"]]
    request = {"protocol": PROTOCOL, "condition": condition,
        "editor_instructions": "Build a plausible, information-dense synthetic user record using the listed semantic controls. "
            "Choose a diverse collection of biographical interests, natural wording variants, evidence ordering, and a condition-appropriate intervention. "
            "Return exactly the response schema. All preference-bearing statements are rendered from the selected controls by the compiler.",
        "public_input": {"instruction": public_query["instruction"], "evidence": context["evidence"]},
        "controls": {"background_catalogue": {topic: list(values) for topic, values in _BACKGROUND.items()},
            "background_wordings": list(_BACKGROUND_WORDINGS), "background_choice_indices": [0, 1, 2],
            "background_count": {"minimum": 4, "maximum": 16},
            "preference_fields": list(PREFERENCE_VALUES), "wording_indices": [0, 1, 2],
            "activities": {"alternate_work_session": "A work session selecting the other named arrangement",
                "evening_gaming": "An evening video game at the same desk",
                "family_video_call": "A family video call at the same desk"},
            "withhold_axes": axes, "orders": list(_ORDERS),
            "condition_operation": {
                "background_noise": "Add biographical background while retaining the current context and preference evidence.",
                "scoped_contradiction": "Add a different placement bounded to a different work session or leisure activity.",
                "temporal_revision": "Add a dated earlier accepted placement before the current named work arrangements.",
                "unresolved_conflict": "Add two equal-authority, same-date incompatible confirmations for the current session.",
                "missing_context": "Withhold a decision-critical current workload or duration fact."}[condition]}}
    request_id = _hash(request)
    request["request_id"] = request_id
    request["response_schema"] = _response_schema(condition, request_id, axes)
    return request


def reference_response(request):
    """Build a deterministic fixture for offline validation, without model claims."""
    if request.get("protocol") != PROTOCOL:
        raise ValueError("Unknown editor protocol")
    return {"schema_version": "1.0", "request_id": request["request_id"],
        "condition": request["condition"],
        "background": [{"topic": topic, "choice": n % 3, "wording": n % 3}
                       for n, topic in enumerate(list(_BACKGROUND)[:8])],
        "intervention": {"field": "mouse_side", "wording": 0,
                         "activity": "alternate_work_session", "withhold_axis": request["controls"]["withhold_axes"][0]},
        "profile_order": "interleave", "memory_order": "reverse"}


def _validate_response(response, request):
    _object(response, {"schema_version", "request_id", "condition", "background", "intervention",
                       "profile_order", "memory_order"}, "editor response")
    for key in ("schema_version", "request_id", "condition"):
        expected = "1.0" if key == "schema_version" else request[key]
        if response[key] != expected:
            raise ValueError("Editor response does not match frozen " + key)
    rows = response["background"]
    if not isinstance(rows, list) or not 4 <= len(rows) <= 16:
        raise ValueError("background must contain 4..16 catalogue choices")
    seen = set()
    for row in rows:
        _object(row, {"topic", "choice", "wording"}, "background choice")
        _choice(row["topic"], _BACKGROUND, "background topic")
        if row["topic"] in seen:
            raise ValueError("Use each background topic at most once")
        seen.add(row["topic"])
        _integer(row["choice"], 0, 2, "background choice")
        _integer(row["wording"], 0, 2, "background wording")
    change = response["intervention"]
    _object(change, {"field", "wording", "activity", "withhold_axis"}, "intervention")
    _choice(change["field"], PREFERENCE_VALUES, "preference field")
    _integer(change["wording"], 0, 2, "intervention wording")
    _choice(change["activity"], _ACTIVITIES, "activity")
    _choice(change["withhold_axis"], request["controls"]["withhold_axes"], "withhold axis")
    for key in ("profile_order", "memory_order"):
        _choice(response[key], _ORDERS, key)


def _placement(field, value, wording):
    noun = "mouse" if field == "mouse_side" else "notebook"
    if field == "mug_placement":
        position = "away from electronics" if value == "away_from_electronics" else "in the upper right corner of the desk"
        variants = (f"my mug {position}", f"the mug positioned {position}", f"my cup {position}")
    else:
        variants = (f"my {noun} on the {value} side of the keyboard",
                    f"the {noun} {value} of the keyboard", f"my {noun} positioned on the {value} side")
    return variants[wording]


def _date(value):
    if not isinstance(value, str):
        raise ValueError("Chronological controls require dated named memories")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)


def _arrange(original, added, order):
    combined = deepcopy(original) + deepcopy(added)
    if order == "reverse":
        return combined[::-1]
    if order == "interleave":
        result = []
        for n in range(max(len(original), len(added))):
            if n < len(added):
                result.append(deepcopy(added[n]))
            if n < len(original):
                result.append(deepcopy(original[n]))
        return result
    return combined


def apply_edit(public_query, private_contract, editor_response, *, editor_model="unreported"):
    """Validate, compile and return ``(edited_query, private_contract, audit)``.

    Answerable conditions retain the public baseline target. A contradiction
    removes only the conflicting supported field; missing context preserves only
    fields common to both possible arrangements. The editor never predicts gold.
    """
    if not isinstance(editor_model, str) or not editor_model.strip() or len(editor_model) > 200:
        raise ValueError("editor_model must be a bounded nonempty label supplied by the caller")
    if not isinstance(editor_response, dict):
        raise ValueError("Editor response must be a JSON object")
    condition = editor_response.get("condition")
    request = create_recipe(public_query, condition)
    _validate_response(editor_response, request)
    context = _public_context(public_query)
    target = context["expected"]
    if not isinstance(private_contract, dict) or (
        private_contract.get("query_id") != public_query["query_id"]
        or private_contract.get("user_id") != context["evidence"]["user_id"]
        or private_contract.get("expected_preferences") != target
        or private_contract.get("supported_preferences") != target
        or private_contract.get("expected_clarification") is not False
        or private_contract.get("intended_target_evaluable") is not True):
        raise ValueError("Private baseline contract is inconsistent with independently compiled public evidence")
    query, contract = deepcopy(public_query), deepcopy(private_contract)
    evidence = deepcopy(context["evidence"])
    provenance = "authored_profile_editing; origin=authored_model; compiler_version=1.0"
    if editor_model == "offline-reference":
        provenance = "authored_profile_editing; origin=deterministic_fixture; compiler_version=1.0"
    new_profile = []
    for n, row in enumerate(editor_response["background"]):
        detail = _BACKGROUND[row["topic"]][row["choice"]]
        new_profile.append({"evidence_id": f"editor-background-{n:02d}",
            "key": "background.editor." + row["topic"],
            "value": _BACKGROUND_WORDINGS[row["wording"]].format(detail=detail),
            "source_kind": "synthetic_generated", "source_ref": provenance})
    dates = [_date(m.get("event_time")) for m in evidence["memories"]
             if m["evidence_id"] in ("m-review-layout", "m-sustained-layout")]
    latest = max(dates).isoformat()
    user, new_memories = evidence["user_id"], []

    def add(identifier, text, feedback, date=latest):
        new_memories.append({"evidence_id": identifier, "user_id": user,
            "task_scope": "shared_desk", "event_time": date, "event": text,
            "user_feedback": feedback, "source_kind": "synthetic_generated", "source_ref": provenance})

    change = editor_response["intervention"]
    field, wording = change["field"], change["wording"]
    other = "review" if context["selected"] == "sustained" else "sustained"
    alternate = context["layouts"][other][field]
    placement = _placement(field, alternate, wording)
    if condition == "scoped_contradiction":
        scope = {"alternate_work_session": ("a high-workload computer session lasting three hours" if other == "sustained"
                    else "a light-workload computer session lasting three hours"),
                 "evening_gaming": "an evening video game", "family_video_call": "a family video call"}[change["activity"]]
        phrasing = (f"For {scope} at this desk, I keep {placement}.",
                    f"During {scope}, my arrangement at this desk includes {placement}.",
                    f"I confirmed this desk arrangement for {scope}: {placement}.")[wording]
        add("editor-event-00", phrasing, "That is the arrangement I use for that session.")
    elif condition == "temporal_revision":
        earlier = (min(dates) - timedelta(days=30)).isoformat()
        phrasing = (f"Before I adopted my review and sustained-work arrangements, I kept {placement} for computer work.",
                    f"My earlier computer-work arrangement, before the two named arrangements, included {placement}.",
                    f"At that time, before I adopted the two named work arrangements, I confirmed {placement}.")[wording]
        add("editor-event-00", phrasing, "I accepted that placement at the time of this record.", earlier)
        evidence["history_mode"] = "ordered"
    elif condition == "unresolved_conflict":
        for label, value in (("00", target[field]), ("01", alternate)):
            text = _placement(field, value, wording)
            phrasing = (f"For the current computer-work session, I confirmed {text}.",
                        f"I accepted {text} for this current computer-work setup.",
                        f"My confirmed placement for the present computer-work session is {text}.")[wording]
            add("editor-event-" + label, phrasing,
                "This is my accepted choice for this session.")
        evidence["history_mode"] = "support_set"
        contract["supported_preferences"].pop(field)
        contract.update(expected_preferences=None, intended_case=None,
                        expected_clarification=True, intended_target_evaluable=False)
        contract["citation_value_source_ids"][field] = []
    elif condition == "missing_context":
        axis = change["withhold_axis"]
        context_text = ("The workload is high. The planned session duration has not been specified." if axis == "duration"
                        else "The planned computer-work session lasts three hours. The workload has not been specified.")
        query["instruction"] = DEFAULT_INSTRUCTION + " " + context_text
        supported = {key: value for key, value in context["layouts"]["review"].items()
                     if context["layouts"]["sustained"][key] == value}
        contract.update(expected_preferences=None, supported_preferences=supported,
                        intended_case=None, expected_clarification=True, intended_target_evaluable=False)
        contract["citation_value_source_ids"] = {key: [] for key in PREFERENCE_VALUES}
    evidence["profile"] = _arrange(evidence["profile"], new_profile, editor_response["profile_order"])
    evidence["memories"] = _arrange(evidence["memories"], new_memories, editor_response["memory_order"])
    query["evidence"] = validate_user_evidence(evidence)
    query["condition"] = condition
    query["query_id"] = public_query["query_id"] + "--editor-" + condition + "-" + _hash(editor_response)[:12]
    contract["query_id"] = query["query_id"]
    contract["intervention"] = {"condition": condition, "native_profile_values_unchanged": True,
        "baseline_evidence_atoms_unchanged": True, "editor_request_id": request["request_id"],
        "compiler_protocol": PROTOCOL}
    baseline_atoms = {kind: {entry["evidence_id"]: entry for entry in context["evidence"][kind]}
                      for kind in ("profile", "memories")}
    for kind, atoms in baseline_atoms.items():
        edited = {entry["evidence_id"]: entry for entry in query["evidence"][kind]}
        if any(edited.get(identifier) != entry for identifier, entry in atoms.items()):
            raise ValueError("Compiler changed an immutable baseline evidence atom")
    audit = {"protocol": PROTOCOL, "condition": condition, "request_id": request["request_id"],
        "editor_model": editor_model,
        "generation_origin": "deterministic_fixture" if editor_model == "offline-reference" else "authored_model",
        "editor_identity_recorded_by_caller": True, "baseline_public_sha256": _hash(public_query),
        "edited_public_sha256": _hash(query), "editor_response_sha256": _hash(editor_response),
        "added_profile_ids": [p["evidence_id"] for p in new_profile],
        "added_memory_ids": [m["evidence_id"] for m in new_memories],
        "validation": {"all_original_profile_and_memory_atoms_preserved": True,
            "target_compiled_from_public_evidence": True, "private_gold_used_for_edit_generation": False,
            "target_bearing_prose_rendered_by_compiler": True,
            "full_target_preserved": condition not in ("unresolved_conflict", "missing_context"),
            "no_required_accuracy_drop": True},
        "scoring_contract": {"expected_clarification": contract["expected_clarification"],
                             "supported_fields": sorted(contract["supported_preferences"])}}
    return query, contract, audit

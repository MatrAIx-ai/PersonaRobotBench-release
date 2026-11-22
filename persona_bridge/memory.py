"""Evidence-only Task 1 preference inference, independent of private task cases.

The default backend is a deliberately narrow, deterministic reference baseline:
it recognizes explicit placement language and simple historical corrections. It
is not an LLM, a general language parser, or evidence of real-user preference
discovery. A researcher's resolver can replace it through the same public JSON
request/response contract. Neither backend receives private case labels, goal
poses, reference layouts, evaluator thresholds, or a simulator handle here.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import re


SCHEMA_VERSION = "1.0"
DEFAULT_INSTRUCTION = "Set up my desk for work."
PREFERENCE_VALUES = {
    "mouse_side": ("left", "right"),
    "notebook_side": ("left", "right"),
    "mug_placement": ("away_from_electronics", "upper_right_corner"),
}
_ROOT_FIELDS = {"schema_version", "user_id", "synthetic", "history_mode", "profile", "memories"}
_PROFILE_FIELDS = {"evidence_id", "key", "value", "source_kind", "source_ref", "task_scope"}
_MEMORY_FIELDS = {"evidence_id", "user_id", "task_scope", "event_time", "event",
                  "user_feedback", "source_kind", "source_ref"}
_SOURCES = {"matraix_sampled", "authored_synthetic", "synthetic_generated",
            "verified_user_record", "imported_unverified"}
_NEGATION = re.compile(r"\b(?:not|never|avoid|cannot|no|[a-z]+n't)\b")
_UNCERTAIN = re.compile(r"\b(?:or|either|maybe|perhaps|sometimes|unless)\b")
_OBJECTS = {"mouse_side": r"\bmouse\b", "notebook_side": r"\bnotebook\b",
            "mug_placement": r"\b(?:mug|cup)\b"}


def _text(value, name, *, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()) or len(value) > 10000:
        raise ValueError(f"{name} must be a {'possibly empty' if empty else 'nonempty'} string of at most 10000 characters")
    return value


def _object(value, allowed, name, required=()):
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError(f"{name} must be a JSON object")
    extra, missing = set(value) - allowed, set(required) - set(value)
    if extra or missing:
        raise ValueError(f"{name} has unknown fields {sorted(extra)} or missing fields {sorted(missing)}")


def _json(value):
    def check(item):
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float) and math.isfinite(item):
            return
        if isinstance(item, list):
            for entry in item:
                check(entry)
            return
        if isinstance(item, dict) and all(isinstance(k, str) for k in item):
            for entry in item.values():
                check(entry)
            return
        raise ValueError("Evidence must contain JSON values with finite numbers and string object keys")
    check(value)
    return json.loads(json.dumps(value, allow_nan=False, ensure_ascii=False))


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _stamp(value):
    if value is None:
        return None
    _text(value, "event_time")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("event_time must be null or an ISO date/datetime") from error
    return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)


def validate_user_evidence(raw):
    """Return a detached, whitelisted profile/memory record or raise ValueError.

    Source IDs and timestamps remain supplied evidence. An ``ordered`` synthetic
    history establishes an authored order, not an attested human chronology.
    """
    raw = _json(raw)
    _object(raw, _ROOT_FIELDS, "user evidence", _ROOT_FIELDS)
    if raw["schema_version"] != SCHEMA_VERSION:
        raise ValueError("user evidence requires schema_version '1.0'")
    user = _text(raw["user_id"], "user_id")
    if type(raw["synthetic"]) is not bool:
        raise ValueError("synthetic must be a boolean")
    if raw["synthetic"] and not user.startswith("synthetic:"):
        raise ValueError("Synthetic user IDs must start with 'synthetic:'")
    if raw["history_mode"] not in ("ordered", "support_set"):
        raise ValueError("history_mode must be 'ordered' or 'support_set'")
    seen = {"current-instruction"}
    for collection, allowed, required in (
        ("profile", _PROFILE_FIELDS, {"evidence_id", "key", "value", "source_kind"}),
        ("memories", _MEMORY_FIELDS, {"evidence_id", "user_id", "event", "source_kind"}),
    ):
        if not isinstance(raw[collection], list) or len(raw[collection]) > 1000:
            raise ValueError(f"{collection} must be a list with at most 1000 entries")
        for index, item in enumerate(raw[collection]):
            name = f"{collection}[{index}]"
            _object(item, allowed, name, required)
            identifier = _text(item["evidence_id"], name + ".evidence_id")
            if identifier in seen:
                raise ValueError("Duplicate or reserved evidence_id: " + identifier)
            seen.add(identifier)
            if not isinstance(item["source_kind"], str) or item["source_kind"] not in _SOURCES:
                raise ValueError(name + ".source_kind is unsupported")
            if raw["synthetic"] and item["source_kind"] == "verified_user_record":
                raise ValueError("Synthetic profiles and memories must not be labeled verified human records")
            if item.get("source_ref") is not None:
                _text(item["source_ref"], name + ".source_ref")
            if item.get("task_scope") is not None:
                _text(item["task_scope"], name + ".task_scope")
            if collection == "profile":
                _text(item["key"], name + ".key")
                value = item["value"]
                values = value if isinstance(value, list) else [value]
                if any(isinstance(x, (dict, list)) for x in values):
                    raise ValueError(name + ".value must be a scalar or a list of scalars")
            else:
                if item["user_id"] != user:
                    raise ValueError(name + " belongs to a different user")
                _text(item["event"], name + ".event")
                if "user_feedback" in item:
                    _text(item["user_feedback"], name + ".user_feedback", empty=True)
                _stamp(item.get("event_time"))
    return raw


def _relevant(item):
    scope = item.get("task_scope")
    if scope is not None:
        return scope in ("shared_desk", "1", "task-1")
    return bool(re.search(r"\b(?:desk|keyboard|mouse|notebook|mug|electronics)\b",
                          (item.get("event", "") + " " + item.get("user_feedback", "")).casefold()))


def build_inference_request(evidence, task_instruction=DEFAULT_INSTRUCTION):
    """Build the exact public input to a mapper; no task catalog is consulted."""
    user = validate_user_evidence(evidence)
    _text(task_instruction, "task_instruction")
    entries = [{"evidence_id": "current-instruction", "kind": "current_instruction",
                "text": task_instruction, "source_kind": "current_request"}]
    entries.extend({**deepcopy(p), "kind": "profile_fact"} for p in user["profile"]
                   if p.get("task_scope") is None or _relevant(p))
    selected = [m for m in user["memories"] if _relevant(m)]
    entries.extend({**deepcopy(m), "kind": "episodic_memory"} for m in selected)
    return {"schema_version": SCHEMA_VERSION, "task": {"id": 1, "folder": "shared_desk"},
            "raw_instruction": task_instruction, "user_id": user["user_id"],
            "history_mode": user["history_mode"], "synthetic": user["synthetic"],
            "evidence": entries, "retrieved_memory_ids": [m["evidence_id"] for m in selected]}


def _extract(text):
    """Recognize controlled positive clauses; ambiguous negation is unresolved."""
    text = text.casefold().replace("’", "'").replace("-", " ")
    found = {key: set() for key in PREFERENCE_VALUES}
    blocked = set()
    for clause in re.split(r"[.!?;\n]+", text):
        for key, object_re in _OBJECTS.items():
            if not re.search(object_re, clause):
                continue
            if _NEGATION.search(clause) or _UNCERTAIN.search(clause):
                blocked.add(key)
                continue
            if key.endswith("_side"):
                moved = re.search(object_re + r".*?\bfrom\b.*?\b(?:left|right)\b.*?\bto\s+(?:the\s+)?(left|right)\b", clause)
                if moved:
                    found[key].add(moved.group(1))
                    continue
                sides = list(re.finditer(object_re + r".*?\b(?:on|to|at)\s+(?:the\s+)?(left|right)\b", clause))
                if sides:
                    found[key].update(side.group(1) for side in sides)
                else:
                    short = re.search(object_re + r"\s+(?:is\s+)?(?:on\s+)?(?:the\s+)?(left|right)\b", clause)
                    if short:
                        found[key].add(short.group(1))
            else:
                if re.search(object_re + r".*?\b(?:away from|far from|clear of)\b.*?\b(?:electronics|keyboard|monitor|computer)\b", clause):
                    found[key].add("away_from_electronics")
                if re.search(object_re + r".*?\bupper\s+right\b", clause):
                    found[key].add("upper_right_corner")
    return found, blocked


def _baseline(request):
    current, blocked = _extract(request["raw_instruction"])
    candidates = {key: [] for key in PREFERENCE_VALUES}
    for entry in request["evidence"]:
        if entry["kind"] == "profile_fact":
            key, value = entry["key"], entry["value"]
            # Only explicit task-preference fields count; handedness and broad
            # traits are never interpreted as placement preferences.
            if key in PREFERENCE_VALUES and value in PREFERENCE_VALUES[key]:
                candidates[key].append((value, entry["evidence_id"], None, False))
        elif entry["kind"] == "episodic_memory":
            values, bad = _extract(entry["event"])
            feedback, feedback_bad = _extract(entry.get("user_feedback", ""))
            for key in PREFERENCE_VALUES:
                if feedback[key]:
                    values[key], bad = feedback[key], bad - {key}
                if key in feedback_bad or key in bad:
                    candidates[key].append((None, entry["evidence_id"], _stamp(entry.get("event_time")), False))
                else:
                    correction = bool(re.search(r"\b(?:prefer|keep|please|correct|instead|should|moved|move)\b",
                                                entry["event"] + " " + entry.get("user_feedback", ""), re.I))
                    candidates[key].extend((value, entry["evidence_id"], _stamp(entry.get("event_time")), correction)
                                           for value in values[key])
    constraints, unknowns = [], []
    for key in PREFERENCE_VALUES:
        choices, citations = current[key], ["current-instruction"]
        if key in blocked or len(choices) > 1:
            unknowns.append(key)
            continue
        if not choices:
            rows = candidates[key]
            choices = {r[0] for r in rows}
            citations = list(dict.fromkeys(r[1] for r in rows))
            if len(choices) > 1 and request["history_mode"] == "ordered" and all(r[2] is not None for r in rows):
                latest = max(r[2] for r in rows)
                last = [r for r in rows if r[2] == latest]
                if all(r[3] for r in last) and len({r[0] for r in last}) == 1:
                    choices, citations = {last[0][0]}, list(dict.fromkeys(r[1] for r in last))
        if len(choices) != 1 or None in choices:
            unknowns.append(key)
            continue
        constraints.append({"key": key, "value": next(iter(choices)),
                            "evidence_ids": citations, "confidence": "high"})
    return {"retrieved_memory_ids": request["retrieved_memory_ids"], "constraints": constraints,
            "unknowns": unknowns, "needs_clarification": bool(unknowns), "question": None}


def _validate_response(raw, request):
    raw = _json(raw)
    allowed = {"retrieved_memory_ids", "constraints", "unknowns", "needs_clarification", "question"}
    _object(raw, allowed, "resolver response", allowed)
    memory_ids = set(request["retrieved_memory_ids"])
    selected = raw["retrieved_memory_ids"]
    if (not isinstance(selected, list) or any(not isinstance(x, str) for x in selected)
            or len(set(selected)) != len(selected) or not set(selected) <= memory_ids):
        raise ValueError("retrieved_memory_ids must name unique allowed memories")
    available = {x["evidence_id"] for x in request["evidence"]
                 if x["kind"] != "episodic_memory" or x["evidence_id"] in selected}
    if not isinstance(raw["constraints"], list):
        raise ValueError("constraints must be a list")
    seen = set()
    for constraint in raw["constraints"]:
        _object(constraint, {"key", "value", "evidence_ids", "confidence", "type"}, "constraint",
                {"key", "value", "evidence_ids", "confidence"})
        key = constraint["key"]
        if (not isinstance(key, str) or key not in PREFERENCE_VALUES or key in seen
                or constraint["value"] not in PREFERENCE_VALUES[key]):
            raise ValueError("Constraint keys must be unique with valid Task 1 values")
        if "type" in constraint and constraint["type"] != "goal":
            raise ValueError("Task 1 supports only goal constraints")
        seen.add(key)
        cited = constraint["evidence_ids"]
        if (not isinstance(cited, list) or not cited or any(not isinstance(x, str) for x in cited)
                or len(set(cited)) != len(cited) or not set(cited) <= available):
            raise ValueError("Every constraint must cite existing, retrieved evidence_ids")
        if constraint["confidence"] not in ("high", "medium", "low"):
            raise ValueError("confidence must be high, medium, or low")
    unknowns = raw["unknowns"]
    if (not isinstance(unknowns, list) or any(not isinstance(x, str) or x not in PREFERENCE_VALUES for x in unknowns)
            or len(set(unknowns)) != len(unknowns)):
        raise ValueError("unknowns must be unique Task 1 preference keys")
    if type(raw["needs_clarification"]) is not bool:
        raise ValueError("needs_clarification must be a boolean")
    if raw["question"] is not None:
        _text(raw["question"], "question")
    return raw


def infer_preferences(evidence, *, task_instruction=DEFAULT_INSTRUCTION, resolver=None):
    """Retrieve evidence and infer preferences with a reference or external mapper.

    ``resolver`` receives a detached copy of the public request and returns P4
    JSON. Its semantic grounding remains unverified; valid evidence references
    alone are not proof of entailment. No resolver is invoked in default mode.
    """
    request = build_inference_request(evidence, task_instruction)
    raw = _baseline(request) if resolver is None else resolver(deepcopy(request))
    result = _validate_response(raw, request)
    current, ambiguous = _extract(task_instruction)
    # The narrow current-request parser already identifies some contradictory,
    # uncertain or negated placement clauses. An external mapper's confidence
    # must not turn those known unresolved clauses into a ready robot handoff.
    # This gate does not independently verify the remaining semantic inference.
    unresolved_current = ambiguous | {key for key, values in current.items() if len(values) > 1}
    constraints = {c["key"]: c for c in result["constraints"]}
    for key, values in current.items():
        if key not in unresolved_current and len(values) == 1 and key in constraints:
            if constraints[key]["value"] not in values or "current-instruction" not in constraints[key]["evidence_ids"]:
                raise ValueError("Resolver must honor and cite explicit current instructions")
    unknowns = set(result["unknowns"]) | unresolved_current
    unknowns.update(key for key in PREFERENCE_VALUES if key not in constraints
                    or constraints[key]["confidence"] == "low")
    resolved = {key: deepcopy(constraints[key]["value"]) for key in PREFERENCE_VALUES if key not in unknowns}
    needs = bool(unknowns) or result["needs_clarification"]
    # A mapper question may omit the conflict it failed to recognize. Regenerate
    # it from all unresolved slots when the independent current-request gate fires.
    question = result["question"] if needs and not unresolved_current else None
    if needs and not question:
        names = {"mouse_side": "mouse side", "notebook_side": "notebook side", "mug_placement": "mug placement"}
        question = "Please clarify your " + ", ".join(names[k] for k in PREFERENCE_VALUES if k in unknowns) + "."
        if not unknowns:
            question = "Please clarify the unresolved task preferences."
    return {"schema_version": SCHEMA_VERSION, "user_id": request["user_id"],
            "status": "needs_clarification" if needs else "ready",
            "method": "deterministic_memory_rules_v1" if resolver is None else "external_resolver_unverified",
            "raw_instruction": task_instruction, "resolved_preferences": resolved,
            "constraints": deepcopy(result["constraints"]), "unknowns": [k for k in PREFERENCE_VALUES if k in unknowns],
            "needs_clarification": needs, "question": question,
            "retrieved_memory_ids": deepcopy(result["retrieved_memory_ids"]), "request_sha256": _hash(request)}

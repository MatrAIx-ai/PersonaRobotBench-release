"""Evidence-preserving, local persona-to-instruction compiler.

This is an explicit-preference baseline, not a pretrained preference inference
model. Native MatrAIx dimensions are applied only through declared mappings;
unrelated demographic/personality attributes never imply robot constraints.
"""
from copy import deepcopy
import hashlib
import json
import math
from collections.abc import Mapping

from .catalog import _equal, bind_case, load_task
from .profiles import normalize_profile


SCHEMA_VERSION = "1.0"


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _human(value):
    if isinstance(value, str):
        return value.replace("_", " ")
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return ", ".join(_human(item) for item in value)
    if isinstance(value, dict):
        return "; ".join(f"{_human(key)}: {_human(item)}" for key, item in value.items())
    raise ValueError("Preference values must be JSON strings, numbers, booleans, lists, or objects")


def _record(value):
    if not isinstance(value, Mapping):
        raise ValueError("A task preference must be a record containing preferences, preference_text, or history")
    result = deepcopy(dict(value))
    preference = result.get("preferences")
    if preference is not None and not isinstance(preference, (dict, str)):
        raise ValueError("preferences must be a dictionary or a statement")
    if preference == {} or preference == "":
        result.pop("preferences", None)
    for key in ("preference_text", "evidence_source"):
        if key in result and (not isinstance(result[key], str) or not result[key].strip()):
            raise ValueError(f"{key} must be a nonempty string")
    json_hash(result)  # Reject non-JSON / nonfinite values before they reach text.
    return result


def _same_task(key, spec):
    try:
        return load_task(key, include_backup=spec.id > 100).id == spec.id
    except ValueError:
        return False


def _select_record(profile, spec):
    selected = [(key, _record(value)) for key, value in profile["task_preferences"].items()
                if _same_task(key, spec)]
    if len(selected) > 1:
        raise ValueError("Multiple task_preferences entries refer to the same task; use one canonical task ID")
    return selected[0] if selected else (None, {})


def _collect(profile, spec, mappings):
    key, record = _select_record(profile, spec)
    records = []
    evidence = []
    if key is not None:
        evidence.append({"id": "task-preference", "source_path": f"task_preferences.{key}",
                         "kind": record.get("evidence_source", "explicit_task_preference"),
                         "content": deepcopy(record)})
        records.append((record, "task-preference"))
    if mappings is not None:
        if not isinstance(mappings, dict) or mappings.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Mapping files require schema_version='1.0'")
        rules = mappings.get("mappings")
        if not isinstance(rules, list):
            raise ValueError("Mapping files require a mappings list")
        attrs = {item["id"]: item for item in profile["attributes"]}
        for index, rule in enumerate(rules):
            if not isinstance(rule, dict) or not {"task", "attribute", "values"} <= rule.keys():
                raise ValueError("Each mapping requires task, attribute and values")
            if not _same_task(rule["task"], spec):
                continue
            attr = attrs.get(rule["attribute"])
            if attr is None:
                continue
            if not isinstance(rule["values"], dict):
                raise ValueError("Mapping values must be a dictionary of categorical values to preference records")
            # No fuzzy matching: source categories carry specific upstream meanings.
            source_value = attr["value"]
            if not isinstance(source_value, str) or source_value not in rule["values"]:
                continue
            mapped = _record(rule["values"][source_value])
            identifier = f"mapping-{index}"
            evidence.append({"id": identifier, "kind": "declared_attribute_mapping",
                             "source_path": attr["source_path"], "attribute": attr["id"],
                             "value": source_value, "mapping_index": index, "content": mapped})
            records.append((mapped, identifier))
    return records, evidence


def _merge(records):
    preferences = None
    texts, histories, conflicts = [], [], []
    sources = {}
    for record, source in records:
        incoming = record.get("preferences")
        if isinstance(incoming, dict):
            if isinstance(preferences, str):
                conflicts.append("Both a prose preference and structured preferences were provided")
                continue
            if preferences is None:
                preferences = {}
            for key, value in incoming.items():
                if value is None:
                    continue
                if key in preferences and not _equal(preferences[key], value):
                    conflicts.append(f"Conflicting values for {key}")
                else:
                    preferences[key] = deepcopy(value)
                    sources.setdefault(key, []).append(source)
        elif isinstance(incoming, str):
            if preferences is not None and preferences != incoming:
                conflicts.append("Conflicting preference statements")
            else:
                preferences = incoming
                sources.setdefault("statement", []).append(source)
        if record.get("preference_text"):
            texts.append(record["preference_text"].strip())
        if "history" in record:
            if not isinstance(record["history"], list):
                raise ValueError("history must be a list of observed_behavior/accepted records")
            histories.extend((item, source) for item in record["history"])
    texts = list(dict.fromkeys(texts))
    if len(texts) > 1:
        conflicts.append("Multiple different preference_text statements; resolve them explicitly")
    return preferences or None, texts[0] if texts else None, histories, sources, conflicts


def _history_choice(histories):
    accepted, rejected, sources = set(), set(), []
    for item, source in histories:
        if not isinstance(item, dict) or not isinstance(item.get("observed_behavior"), str):
            raise ValueError("Each history record needs a string observed_behavior")
        if type(item.get("accepted")) is not bool:
            raise ValueError("Each history record needs a boolean accepted")
        value = item["observed_behavior"].strip()
        if not value:
            raise ValueError("observed_behavior must not be empty")
        (accepted if item["accepted"] else rejected).add(value)
        sources.append(source)
    if len(accepted) != 1 or accepted & rejected:
        return None, "History does not establish one uncontradicted accepted choice"
    return next(iter(accepted)), None


def _compose(raw, spec, preferences, statement, history_choice):
    if history_choice is not None:
        return f"{raw.rstrip()} The user's previously accepted choice is: {history_choice}. Follow that choice."
    if isinstance(preferences, dict):
        # Keep exact numeric constraints in the structured result, including units.
        if spec.id == 18 and set(preferences) == {"beverage"}:
            drinks = {"sparkling_water": "sugar-free sparkling water", "orange_juice": "orange juice"}
            drink = drinks.get(preferences["beverage"], _human(preferences["beverage"]))
            return f"{raw.rstrip()} Choose the {drink} bottle and place it upright on the receiving pad."
        if spec.id == 87 and "target_volume_percent" in preferences:
            volume = preferences["target_volume_percent"]
            if type(volume) not in (int, float) or not math.isfinite(volume) or not 0 <= volume <= 100:
                raise ValueError("target_volume_percent must be a finite number between 0 and 100")
            return (f"{raw.rstrip()} Set the speaker volume to {volume} percent using its volume buttons. "
                    "Release the button after pressing and leave the speaker stable.")
        if statement:
            structured_case = bind_case(spec, preferences)["case_id"]
            stated_case = bind_case(spec, None, preference_text=statement)["case_id"]
            if structured_case is not None and structured_case == stated_case:
                # Reuse supplied, matching authored language: some old cases put
                # useful workflow detail in prose alongside compact categorical
                # slots. We do not fetch missing prose from the private catalog.
                return f"{raw.rstrip()} User's task preference: {statement.rstrip()}"
        facts = "; ".join(f"{_human(key)}: {_human(value)}" for key, value in preferences.items())
        # Structured constraints are authoritative. Do not concatenate unverified
        # duplicate prose that could contradict them.
        return f"{raw.rstrip()} Follow these user preferences: {facts}."
    return f"{raw.rstrip()} User's task preference: {(preferences or statement).rstrip()}"


def personalize_instruction(raw_instruction, persona, *, task, mappings=None, resolver=None,
                            include_backup=False):
    """Return a JSON-compatible instruction envelope, requiring no model/GPU.

    ``persona`` is raw MatrAIx/APB data or our task_preferences extension.
    ``resolver`` is an optional callable for a researcher's own inference model.
    It receives only the raw instruction, task identity, normalized attributes,
    and provided evidence (never cases/goals); it must return a preference record
    plus nonempty evidence_ids referencing those inputs. Its inference remains
    explicitly labeled model-generated, rather than verified human preference.
    Backup tasks require ``include_backup=True`` and remain outside the public
    task catalog and default CLI/server endpoints.
    """
    spec = load_task(task, include_backup=include_backup)
    if not isinstance(raw_instruction, str) or not raw_instruction.strip():
        raise ValueError("raw_instruction must be a nonempty string")
    profile = normalize_profile(persona)
    records, evidence = _collect(profile, spec, mappings)
    method = "deterministic_explicit_preferences_v1"
    if resolver is not None:
        # Each attribute is evidence, but no attribute's implications are assumed.
        model_evidence = deepcopy(evidence)
        model_evidence.extend({**item, "id": f"attribute-{index}", "attribute_id": item["id"],
                               "kind": "persona_attribute"}
                              for index, item in enumerate(profile["attributes"]))
        inferred = _record(resolver({"schema_version": SCHEMA_VERSION, "task": spec.identity,
                                    "raw_instruction": raw_instruction,
                                    "evidence": deepcopy(model_evidence)}))
        if "history" in inferred:
            raise ValueError("Resolver cannot generate user history; return an inferred preference with evidence_ids")
        cited = inferred.pop("evidence_ids", None)
        allowed = {item["id"] for item in model_evidence}
        if not isinstance(cited, list) or not cited or any(not isinstance(item, str) or item not in allowed for item in cited):
            raise ValueError("Resolver must cite nonempty evidence_ids from its input")
        evidence = model_evidence + [{"id": "resolver-output", "kind": "model_inference_unverified",
                                     "evidence_ids": cited, "content": deepcopy(inferred)}]
        records.append((inferred, "resolver-output"))
        method = "external_resolver_unverified"
    preferences, statement, histories, sources, issues = _merge(records)
    choice = None
    if histories:
        choice, problem = _history_choice(histories)
        if problem:
            issues.append(problem)
        if preferences is not None or statement is not None:
            issues.append("History and explicit preferences need an explicit precedence decision")
    if preferences is None and statement is None and choice is None:
        issues.append("No task-relevant preference is available; provide a task preference, a declared attribute mapping, or user evidence")
    # Detect a common contradictory export without treating the case as evidence.
    binding = bind_case(spec, preferences, preference_text=statement, history_choice=choice)
    if isinstance(preferences, dict) and statement:
        statement_binding = bind_case(spec, None, preference_text=statement)
        if (binding["case_id"] and statement_binding["case_id"] and
                binding["case_id"] != statement_binding["case_id"]):
            issues.append("Structured preferences and the authored statement identify different cases")
    status = "needs_clarification" if issues else "ready"
    resolved = ({"history_choice": choice} if choice else preferences if isinstance(preferences, dict)
                else {"statement": preferences or statement} if preferences or statement else {})
    constraints = [{"key": key, "value": deepcopy(value), "evidence_ids": sources.get(key, [item["id"] for item in evidence])}
                   for key, value in resolved.items()]
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "task": spec.identity,
        "raw_instruction": raw_instruction,
        "personalized_instruction": _compose(raw_instruction, spec, preferences, statement, choice) if status == "ready" else None,
        "resolved_preferences": deepcopy(resolved),
        "constraints": constraints,
        "clarification_questions": list(dict.fromkeys(issues)),
        "evidence": evidence,
        "evaluation_binding": binding,
        "provenance": {
            "compiler": method, "profile_sha256": json_hash(persona),
            "profile_source_format": profile["source_format"],
            "persona_id": profile.get("persona_id"),
            "profile_provenance": deepcopy(profile.get("provenance", {})),
            "mapping_sha256": json_hash(mappings) if mappings is not None else None,
            "evidence_track": "model_inference" if resolver is not None else "history" if histories else "explicit_profile",
            "uses_reference_goals": False,
            "prose_policy": "Use supplied authored prose when it matches the structured case; otherwise render structured constraints",
        },
    }

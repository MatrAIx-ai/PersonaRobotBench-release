"""Answerable profile challenges grounded in ordinary work-session context.

Calendar revisions, current pointing comfort and project deadlines determine
which explicitly authored personal workspace rules apply. No private preference
or native demographic attribute is converted into an unsupported placement.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import re

from .memory import DEFAULT_INSTRUCTION, PREFERENCE_VALUES, build_inference_request, validate_user_evidence
from .profile_editor import _public_context
from .profile_information import _hash, _native_profile


PROTOCOL = "profile-context-challenge/task1/1.0"
LEVELS = (0, 1, 2)
CONDITIONS = tuple("context_level_" + str(level) for level in LEVELS)
_PROVENANCE = PROTOCOL + "; authored personal rules and fictional session records, separate from native MatrAIx attributes"
_DAY = "2026-02-20"
_CURRENT_PROJECTS = ("Cedar report", "Orion analysis", "River proposal", "Garden review")
_OTHER_PROJECT = "Community newsletter"


def _opposite(hand):
    return "right" if hand == "left" else "left"


def _fact(identifier, key, value):
    return {"evidence_id": identifier, "key": key, "value": value,
            "source_kind": "authored_synthetic", "source_ref": _PROVENANCE,
            "task_scope": "shared_desk"}


def _event(user, identifier, text, clock):
    return {"evidence_id": identifier, "user_id": user, "event": text,
            "event_time": _DAY + "T" + clock + ":00-08:00", "task_scope": "shared_desk",
            "user_feedback": "I recorded and accepted this information at that time.",
            "source_kind": "authored_synthetic", "source_ref": _PROVENANCE}


def _hand_rule(limit):
    return ("For choosing a mouse hand in computer work, I use my most recent self report of pointing comfort for computer work. "
        "If exactly one hand is tired, I choose the rested hand. "
        f"When both hands are rested, I use my usual pointing hand for an uninterrupted planned computer-work block of {limit} minutes or less; "
        "for a longer block I use the other hand. A walking break ends a block, even if later computer work continues the same project. "
        "I place the mouse on the keyboard side of the hand I choose for pointing.")


def _notebook_rule(relation):
    return f"For my computer-work setup, my notebook belongs on the {relation} keyboard side relative to my mouse."


_MUG_RULE = (
    "For my computer-work setup, use the most recently accepted due time for my current project. "
    "If it is due within the next 90 minutes, including now, I keep my mug away from electronics. "
    "Otherwise I keep my mug at the upper-right corner of the desk."
)


def _clock_text(project):
    return (f"For this request, the current local time is {_DAY}T09:00:00-08:00. "
            f"I am beginning computer work on project '{project}'.")


def _clock_minutes(text):
    match = re.fullmatch(r"(\d{2}):(\d{2})", text)
    if not match or not 0 <= int(match.group(1)) < 24 or not 0 <= int(match.group(2)) < 60:
        raise ValueError("Calendar clock must be HH:MM within one day")
    return int(match.group(1)) * 60 + int(match.group(2))


def _format_clock(minutes):
    if not 0 <= minutes < 24 * 60:
        raise ValueError("Authored calendar extends beyond its fictional day")
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _calendar_text(slots, day=_DAY):
    return "Accepted calendar for " + day + ": " + "; ".join(
        f"{_format_clock(start)}-{_format_clock(end)} {activity}" for start, end, activity in slots) + "."


def _plan(duration, *, split=False, later_work=30):
    start = 9 * 60
    end = start + duration
    if split:
        split_at = start + max(10, (duration // 2 // 5) * 5)
        slots = [(start, split_at, "computer work"), (split_at, end, "computer work")]
    else:
        slots = [(start, end, "computer work")]
    slots.extend([(end, end + 15, "walking break"),
                  (end + 15, end + 15 + later_work, "computer work")])
    return slots


def _comfort_text(left, right, *, actor="Self", activity="computer-work pointing"):
    return f"{actor} {activity} comfort: left={left}; right={right}."


def _deadline_text(project, due):
    return f"Accepted deadline for project '{project}': {due}."


def _stamp(text):
    if not isinstance(text, str):
        raise ValueError("A dated public record requires a timestamp")
    try:
        result = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Invalid dated public record") from error
    if result.tzinfo is None:
        raise ValueError("Context records require an explicit time zone")
    return result


def _latest(rows):
    if not rows:
        raise ValueError("Required public context record is absent")
    latest = max(_stamp(row[0]["event_time"]).astimezone(timezone.utc) for row in rows)
    winners = [row for row in rows if _stamp(row[0]["event_time"]).astimezone(timezone.utc) == latest]
    if len(winners) != 1:
        raise ValueError("Equal-authority latest records do not give a unique context")
    return winners[0]


def _parse_calendar(text):
    match = re.fullmatch(r"Accepted calendar for (\d{4}-\d{2}-\d{2}): (.+)\.", text)
    if not match:
        raise ValueError("Invalid authored calendar grammar")
    slots = []
    for item in match.group(2).split("; "):
        part = re.fullmatch(r"(\d{2}:\d{2})-(\d{2}:\d{2}) (computer work|walking break)", item)
        if not part:
            raise ValueError("Invalid authored calendar interval")
        start, end = _clock_minutes(part.group(1)), _clock_minutes(part.group(2))
        if end <= start:
            raise ValueError("Calendar interval must have positive duration")
        slots.append((start, end, part.group(3)))
    slots.sort()
    if any(a[1] > b[0] for a, b in zip(slots, slots[1:])):
        raise ValueError("The accepted calendar has overlapping intervals")
    return match.group(1), slots


def _continuous_work(slots, now):
    merged = []
    for start, end, activity in slots:
        if activity != "computer work":
            continue
        if merged and merged[-1][1] == start:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    active = [(start, end) for start, end in merged if start <= now < end]
    if len(active) != 1:
        raise ValueError("The current calendar must identify one active computer-work block")
    return active[0][1] - active[0][0]


def _derive_context(evidence):
    """Parse rendered public records and derive all preference fields."""
    evidence = validate_user_evidence(evidence)
    facts = {p["evidence_id"]: p for p in evidence["profile"]}
    required = {"p-context-clock", "p-context-hand", "p-context-hand-rule", "p-context-notebook-rule", "p-context-mug-rule"}
    if not required <= set(facts):
        raise ValueError("Public context is missing an explicit personal rule or session fact")
    clock = re.fullmatch(r"For this request, the current local time is ([^ ]+)\. I am beginning computer work on project '([^']+)'\.",
                         facts["p-context-clock"]["value"])
    hand = re.fullmatch(r"My usual pointing hand is the (left|right) hand, although I am comfortable operating the mouse with either hand\.",
                        facts["p-context-hand"]["value"])
    limit = re.search(r"block of (\d+) minutes or less", facts["p-context-hand-rule"]["value"])
    relation = re.fullmatch(r"For my computer-work setup, my notebook belongs on the (same|opposite) keyboard side relative to my mouse\.",
                            facts["p-context-notebook-rule"]["value"])
    if (not clock or not hand or not limit or not relation or
            facts["p-context-hand-rule"]["value"] != _hand_rule(int(limit.group(1))) or
            facts["p-context-mug-rule"]["value"] != _MUG_RULE):
        raise ValueError("Public personal rules do not match the controlled semantic grammar")
    now, project = _stamp(clock.group(1)), clock.group(2)
    usual, threshold = hand.group(1), int(limit.group(1))
    calendars, snapshots, deadlines = [], [], []
    for memory in evidence["memories"]:
        if _stamp(memory.get("event_time")) > now:
            continue
        event = memory["event"]
        if event.startswith("Accepted calendar for "):
            day, slots = _parse_calendar(event)
            if day == now.date().isoformat():
                calendars.append((memory, slots))
        if event.startswith("Self computer-work pointing comfort:"):
            match = re.fullmatch(r"Self computer-work pointing comfort: left=(rested|tired); right=(rested|tired)\.", event)
            if not match:
                raise ValueError("Current self pointing-comfort record is incomplete")
            snapshots.append((memory, {"left": match.group(1), "right": match.group(2)}))
        if event.startswith("Accepted deadline for project "):
            match = re.fullmatch(r"Accepted deadline for project '([^']+)': (.+)\.", event)
            if not match:
                raise ValueError("Invalid project deadline grammar")
            if match.group(1) == project:
                deadlines.append((memory, _stamp(match.group(2))))
    calendar, slots = _latest(calendars)
    snapshot, comfort = _latest(snapshots)
    deadline, due = _latest(deadlines)
    duration = _continuous_work(slots, now.hour * 60 + now.minute)
    rested = [side for side, value in comfort.items() if value == "rested"]
    if not rested:
        raise ValueError("Both hands tired leaves no supported operating-hand choice")
    if len(rested) == 1:
        mouse = rested[0]
        hand_choice_branch = "fatigue_override"
    else:
        mouse = usual if duration <= threshold else _opposite(usual)
        hand_choice_branch = "usual_for_short" if duration <= threshold else "alternate_for_long"
    notebook = mouse if relation.group(1) == "same" else _opposite(mouse)
    minutes_to_deadline = (due - now).total_seconds() / 60
    mug = "away_from_electronics" if 0 <= minutes_to_deadline <= 90 else "upper_right_corner"
    support = {"mouse_side": mouse, "notebook_side": notebook, "mug_placement": mug}
    hand_sources = ["p-context-clock", "p-context-hand", "p-context-hand-rule", calendar["evidence_id"], snapshot["evidence_id"]]
    sources = {"mouse_side": hand_sources,
               "notebook_side": hand_sources + ["p-context-notebook-rule"],
               "mug_placement": ["p-context-clock", "p-context-mug-rule", deadline["evidence_id"]]}
    derived = {"continuous_computer_work_minutes": duration, "personal_duration_limit_minutes": threshold,
               "minutes_until_current_project_deadline": minutes_to_deadline,
               "selected_calendar_id": calendar["evidence_id"], "selected_comfort_id": snapshot["evidence_id"],
               "selected_deadline_id": deadline["evidence_id"], "pointing_comfort": comfort,
               "hand_choice_branch": hand_choice_branch}
    return support, sources, derived


def derive_context_support(evidence):
    """Return supported preferences and source IDs using only public evidence."""
    support, sources, _ = _derive_context(evidence)
    return support, sources


def transform_context(base_query, base_contract, *, level=0, variant=0):
    """Construct one preregistered, fully answerable context-reconstruction case."""
    if type(level) is not int or level not in LEVELS or type(variant) is not int or variant < 0:
        raise ValueError("Select level 0, 1 or 2 and a nonnegative integer variant")
    baseline = _public_context(base_query)
    target = baseline["expected"]
    if not isinstance(base_contract, dict) or (
        base_contract.get("query_id") != base_query["query_id"] or
        base_contract.get("user_id") != baseline["evidence"]["user_id"] or
        base_contract.get("expected_preferences") != target or
        base_contract.get("supported_preferences") != target or
        base_contract.get("expected_clarification") is not False):
        raise ValueError("Private baseline contract disagrees with independently parsed public preferences")
    native = _native_profile(baseline["evidence"])
    evidence = {**deepcopy(baseline["evidence"]), "profile": deepcopy(native), "memories": [], "history_mode": "ordered"}
    user = evidence["user_id"]
    long_block = bool(variant % 2)
    limit = (60, 90, 120)[(variant // 2) % 3] if level == 2 else 90
    duration = limit + 30 if long_block else limit - (10 if level == 2 else 45)
    usual = _opposite(target["mouse_side"]) if long_block else target["mouse_side"]
    fatigue_override = level > 0 and variant % 3 == 2
    if fatigue_override:
        # The latest comfort snapshot must matter: the no-fatigue duration rule
        # would select the other hand for these preregistered variants.
        usual = _opposite(usual)
    relation = "same" if target["notebook_side"] == target["mouse_side"] else "opposite"
    project = _CURRENT_PROJECTS[variant % len(_CURRENT_PROJECTS)]
    evidence["profile"].extend([
        _fact("p-context-clock", "context.current_session", _clock_text(project)),
        _fact("p-context-hand", "robot.pointing_habit",
              f"My usual pointing hand is the {usual} hand, although I am comfortable operating the mouse with either hand."),
        _fact("p-context-writing", "background.writing_habit", f"I write longhand with my {_opposite(usual)} hand."),
        _fact("p-context-hand-rule", "robot.pointing_context_rule", _hand_rule(limit)),
        _fact("p-context-notebook-rule", "robot.notebook_context_rule", _notebook_rule(relation)),
        _fact("p-context-mug-rule", "robot.drink_context_rule", _MUG_RULE),
    ])
    current_slots = _plan(duration, split=level == 2, later_work=80 if level == 2 and not long_block else 30)
    current_due = _DAY + ("T09:45:00-08:00" if target["mug_placement"] == "away_from_electronics" else "T16:00:00-08:00")
    other_due = _DAY + ("T16:00:00-08:00" if target["mug_placement"] == "away_from_electronics" else "T09:45:00-08:00")
    if level:
        wrong_duration = limit - 20 if long_block else limit + 45
        evidence["memories"].append(_event(user, "m-context-01", _calendar_text(_plan(wrong_duration)), "07:00"))
    evidence["memories"].append(_event(user, "m-context-02", _calendar_text(current_slots), "08:10"))
    old_comfort = {side: "tired" if side == target["mouse_side"] else "rested" for side in ("left", "right")}
    if level:
        evidence["memories"].append(_event(user, "m-context-03", _comfort_text(**old_comfort), "07:30"))
    current_comfort = {side: "rested" if not fatigue_override or side == target["mouse_side"] else "tired"
                       for side in ("left", "right")}
    evidence["memories"].append(_event(user, "m-context-04", _comfort_text(**current_comfort), "08:40"))
    if level:
        evidence["memories"].append(_event(user, "m-context-05", _comfort_text(**old_comfort, activity="handwriting"), "08:50"))
        evidence["memories"].append(_event(user, "m-context-06", _deadline_text(project, other_due), "07:20"))
    evidence["memories"].append(_event(user, "m-context-07", _deadline_text(project, current_due), "08:30"))
    if level:
        evidence["memories"].append(_event(user, "m-context-08", _deadline_text(_OTHER_PROJECT, other_due), "08:59"))
    if level == 2:
        evidence["memories"].append(_event(user, "m-context-09", _comfort_text(**old_comfort, actor="Colleague"), "08:57"))
        tomorrow = "2026-02-21"
        evidence["memories"].append(_event(user, "m-context-10", _calendar_text(_plan(wrong_duration), day=tomorrow), "08:55"))
    # Deliberately avoid a presentation order that implements date precedence.
    if variant % 2:
        evidence["memories"].reverse()
    else:
        evidence["memories"] = evidence["memories"][::2] + evidence["memories"][1::2]
    evidence = validate_user_evidence(evidence)
    supported, sources, derived = _derive_context(evidence)
    if supported != target:
        raise ValueError("Public calendar, comfort and deadline do not preserve the original public target")
    condition = CONDITIONS[level]
    query = {**deepcopy(base_query), "query_id": base_query["query_id"] + "--context-l" + str(level) + "-v" + str(variant),
             "condition": condition, "instruction": DEFAULT_INSTRUCTION, "evidence": evidence}
    contract = deepcopy(base_contract)
    contract.update(query_id=query["query_id"], condition=condition, context_level=level,
        latent_preferences=deepcopy(target), latent_case=base_contract.get("intended_case"),
        supported_preferences=deepcopy(supported), expected_preferences=deepcopy(supported),
        expected_clarification=False, public_target_identifiable=True, intended_target_evaluable=True,
        citation_value_source_ids=sources,
        intervention={"protocol": PROTOCOL, "level": level, "variant": variant,
                      "native_profile_values_unchanged": True, "latent_choice_unchanged": True,
                      "target_compiled_from_public_evidence": True})
    request = build_inference_request(evidence, DEFAULT_INSTRUCTION)
    if set(request["retrieved_memory_ids"]) != {m["evidence_id"] for m in evidence["memories"]}:
        raise ValueError("A required constructed record was filtered before inference")
    originals = {p["evidence_id"]:p for p in native}
    rendered = {p["evidence_id"]:p for p in evidence["profile"]}
    if any(rendered.get(identifier) != fact for identifier, fact in originals.items()):
        raise ValueError("A native source profile fact changed")
    audit = {"protocol": PROTOCOL, "level": level, "variant": variant,
        "base_public_sha256": _hash(base_query), "edited_public_sha256": _hash(query),
        "mapper_request_sha256": _hash(request), "public_derivation": derived,
        "native_profile_facts_preserved": len(native), "public_target_identifiable": True,
        "private_latent_target_used_to_write_evidence": False,
        "generation": "controlled_authored_context_not_live_model_generation",
        "shared_instruction": DEFAULT_INSTRUCTION, "new_robot_executions": 0}
    return query, contract, audit

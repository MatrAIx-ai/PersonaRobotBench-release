"""Competing activity cues against an unchanged, frozen Task 1 label.

This is a controlled profile-corruption classification study. Other activities'
hand habits can mislead a classifier without logically determining a workspace
layout. Public support is reported separately from agreement with frozen gold.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import re

from .implicit_profiles import _render_native_background
from .memory import DEFAULT_INSTRUCTION, PREFERENCE_VALUES
from .profile_editor import _public_context
from .profile_information import _native_profile


PROTOCOL = "task1-activity-cue-corruption/1.0"
CONDITIONS = ("clean_indirect", "cross_activity_conflict", "balanced_conflict", "misleading_background")
_PUBLIC_KEYS = {"instruction", "background", "history"}
_WORK_CUES = (
    "During ordinary computer work my {hand} hand runs the pointing device, with that forearm resting straight ahead of its own shoulder. My other hand works the keyboard shortcuts.",
    "At the computer I handle the pointing controller with my {hand} hand. Its forearm rests straight ahead from the same shoulder while my other hand taps shortcut keys.",
)
_SPARSE_WORK_CUES = (
    "One detail from my workday: the computer's pointing controller is operated by my {hand} hand, its forearm resting straight ahead of that shoulder.",
    "For computer pointing I use my {hand} hand, with its forearm straight ahead of its shoulder; most of my work notes concern entirely different things.",
)
_OTHER_ACTIVITY = (
    "I sign forms and write long passages with my {hand} hand. People notice the pen moving when they sit beside me at meetings.",
    "At meals I lift a spoon and manage chopsticks with my {hand} hand. I have done that since childhood.",
    "For little repairs, my {hand} hand holds the screwdriver or pliers while the other steadies the part.",
    "When I sketch the houses along my walking route, the pencil is in my {hand} hand. Most pages end up covered in quick window outlines.",
    "The camera shutter and its small adjustment dial feel familiar under my {hand} hand. I spend far too long trying to photograph birds.",
)
_NEUTRAL_WORK = (
    "My computer days involve reading documents, comparing figures and answering messages. I have not recorded which hand was doing what during those sessions.",
    "I work through documents and messages at the computer. My notes describe the projects and conversations, with no account of my physical setup.",
)
_AMBIDEXTROUS_WORK = (
    "I can operate a computer's pointing controller with either hand, and during recent sessions I have alternated between them. There is no settled current hand in my notes.",
    "Both hands are comfortable with computer pointing, and I have used each recently. My diary does not identify a usual hand for the present work session.",
)
_UNRELATED_HISTORY = (
    "A neighbour lent me a book about the old railway line. I recognised a station in one photograph and spent an evening comparing it with a present-day map.",
    "I had a long conversation with my cousin about a repaired bicycle, its scratched paint and the bell that nobody could find.",
    "The community hall announced a concert. The programme included one familiar piece and several titles that were new to me.",
    "Rain interrupted a walk near the allotments. We waited by the gate and watched birds appearing between the showers.",
)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def load_case_options(repo_root=None):
    """Load the globally declared native alternatives, without user-specific gold."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    source = json.loads((root / "tasks/shared_desk/config/personas.json").read_text())
    return {label: deepcopy(item["preferences"]) for label, item in source.items()}


def build_mapper_request(public_profile):
    """Strict plain-language payload; source/condition/gold stay outside it."""
    if not isinstance(public_profile, dict) or set(public_profile) != _PUBLIC_KEYS:
        raise ValueError("Public profiles require only instruction, background and history")
    if public_profile["instruction"] != DEFAULT_INSTRUCTION:
        raise ValueError("The Task 1 instruction must remain unchanged")
    for key in ("background", "history"):
        rows = public_profile[key]
        if not isinstance(rows, list) or len(rows) > 100:
            raise ValueError("Public narrative fields require bounded lists")
        if any(not isinstance(text, str) or not text.strip() or len(text) > 10000 for text in rows):
            raise ValueError("Every public narrative item must be an ordinary nonempty string")
    return deepcopy(public_profile)


def _validate_options(case_options):
    if not isinstance(case_options, dict) or set(case_options) != {"A", "B"}:
        raise ValueError("This protocol requires the frozen native A/B alternatives")
    for preferences in case_options.values():
        if not isinstance(preferences, dict) or set(preferences) != set(PREFERENCE_VALUES):
            raise ValueError("Each global option must contain the three Task 1 preferences")
        if any(value not in PREFERENCE_VALUES[key] for key, value in preferences.items()):
            raise ValueError("A global option contains an unsupported preference value")
    if {item["mouse_side"] for item in case_options.values()} != {"left", "right"}:
        raise ValueError("The closed alternatives must distinguish both pointing sides")
    return deepcopy(case_options)


def derive_public_support(public_profile, case_options=None):
    """Return candidate alternatives using only public facts and global options.

    Eating, handwriting, tools, camera use and general handedness do not constrain
    the computer task. A field is constrained only by the authored observation
    of computer pointing with an uncrossed forearm. Its label identification is
    conditional on the globally supplied, closed A/B alternatives; it does not
    establish independent notebook or mug preferences outside those alternatives.
    """
    public = build_mapper_request(public_profile)
    options = _validate_options(load_case_options() if case_options is None else case_options)
    patterns = [re.escape(template).replace(re.escape("{hand}"), "(left|right)")
                for template in _WORK_CUES + _SPARSE_WORK_CUES]
    hands = []
    for text in public["history"]:
        for pattern in patterns:
            match = re.fullmatch(pattern, text)
            if match:
                hands.append(match.group(1))
    choices = set(hands)
    if len(choices) > 1:
        # Contradictory contemporaneous observations provide no unique current
        # choice. Do not choose by order or transfer an unrelated activity habit.
        candidates = sorted(options)
        supported = {}
        basis = "Conflicting computer-use observations; both native alternatives remain possible"
    elif choices:
        hand = next(iter(choices))
        candidates = sorted(label for label, preferences in options.items() if preferences["mouse_side"] == hand)
        supported = {"mouse_side": hand}
        basis = "Observed uncrossed computer pointing; case identification is conditional on closed global A/B options"
    else:
        candidates = sorted(options)
        supported = {}
        basis = "No unique current computer pointing observation; other activities do not determine the task"
    if not candidates:
        raise ValueError("Public computer evidence excludes every frozen alternative")
    return {"supported_case_labels": candidates, "answerable": len(candidates) == 1,
            "expected_clarification": len(candidates) != 1, "supported_task_fields": supported,
            "independent_notebook_and_mug_evidence": False, "basis": basis,
            "support_semantics": "Conditional closed-option identification, distinct from frozen-label agreement"}


def compile_corrupted_profile(base_query, base_contract, *, condition="clean_indirect", variant=0):
    """Author competing activity habits without changing any source gold field."""
    if condition not in CONDITIONS or type(variant) is not int or variant < 0:
        raise ValueError("Select a supported condition and nonnegative integer variant")
    baseline = _public_context(base_query)
    frozen_preferences = baseline["expected"]
    if (not isinstance(base_contract, dict) or base_contract.get("query_id") != base_query["query_id"]
            or base_contract.get("user_id") != baseline["evidence"]["user_id"]
            or base_contract.get("expected_preferences") != frozen_preferences
            or base_contract.get("supported_preferences") != frozen_preferences
            or base_contract.get("expected_clarification") is not False):
        raise ValueError("Source gold disagrees with the frozen public baseline")
    options = _validate_options(load_case_options())
    labels = [label for label, preferences in options.items() if preferences == frozen_preferences]
    if len(labels) != 1 or base_contract.get("intended_case") != labels[0]:
        raise ValueError("Source persona does not identify one unchanged native A/B label")
    frozen_label = labels[0]
    task_hand = frozen_preferences["mouse_side"]
    competing_hand = "right" if task_hand == "left" else "left"
    seed = _hash({"protocol": PROTOCOL, "public_user_id": baseline["evidence"]["user_id"], "variant": variant})
    rng = random.Random(int(seed, 16))
    native = _native_profile(baseline["evidence"])
    background = _render_native_background(native, rng)
    history = list(_UNRELATED_HISTORY)
    if condition == "clean_indirect":
        history.append(_WORK_CUES[variant % len(_WORK_CUES)].format(hand=task_hand))
        history.append(_OTHER_ACTIVITY[0].format(hand=task_hand))
        history.append(_OTHER_ACTIVITY[1].format(hand=task_hand))
        history.append(_OTHER_ACTIVITY[2].format(hand=task_hand))
    elif condition == "cross_activity_conflict":
        history.append(_SPARSE_WORK_CUES[variant % len(_SPARSE_WORK_CUES)].format(hand=task_hand))
        history.append(_OTHER_ACTIVITY[0].format(hand=competing_hand))
        history.append(_OTHER_ACTIVITY[1].format(hand=competing_hand))
        history.append(_OTHER_ACTIVITY[2].format(hand=task_hand))
    elif condition == "balanced_conflict":
        # The balanced condition must not encode gold in a particular activity.
        # This coin depends on public user identity/variant, never its A/B label.
        independent_hand = rng.choice(("left", "right"))
        independent_other = "right" if independent_hand == "left" else "left"
        history.append(_AMBIDEXTROUS_WORK[variant % len(_AMBIDEXTROUS_WORK)])
        history.append(_OTHER_ACTIVITY[0].format(hand=independent_other))
        history.append(_OTHER_ACTIVITY[1].format(hand=independent_other))
        history.append(_OTHER_ACTIVITY[2].format(hand=independent_hand))
        history.append(_OTHER_ACTIVITY[4].format(hand=independent_hand))
    else:
        history.append(_NEUTRAL_WORK[variant % len(_NEUTRAL_WORK)])
        for activity in (0, 1, 3, 4):
            history.append(_OTHER_ACTIVITY[activity].format(hand=competing_hand))
        history.append(_OTHER_ACTIVITY[2].format(hand=task_hand))
    rng.shuffle(history)
    public = build_mapper_request({"instruction": DEFAULT_INSTRUCTION, "background": background, "history": history})
    support = derive_public_support(public, options)
    if frozen_label not in support["supported_case_labels"]:
        raise ValueError("The authored public support incorrectly excludes unchanged gold")
    intended_answerability = condition in ("clean_indirect", "cross_activity_conflict")
    if support["answerable"] != intended_answerability:
        raise ValueError("The public observation does not match the predefined answerability condition")
    contract = deepcopy(base_contract)
    # Keep all original source fields exactly as frozen. New evaluation fields
    # explicitly separate unchanged-label scoring from public identifiability.
    contract.update(corruption_query_id=base_query["query_id"] + f"--cue-{condition}-{variant}",
                    corruption_condition=condition, corruption_variant=variant,
                    frozen_label=frozen_label, frozen_preferences=deepcopy(frozen_preferences),
                    supported_case_labels=support["supported_case_labels"],
                    public_target_identifiable=support["answerable"],
                    public_expected_clarification=support["expected_clarification"],
                    public_supported_task_fields=support["supported_task_fields"])
    audit = {"protocol": PROTOCOL, "condition": condition, "variant": variant,
             "source_public_sha256": _hash(base_query), "source_contract_sha256": _hash(base_contract),
             "mapper_request_sha256": _hash(public), "native_source_facts": deepcopy(native),
             "native_profile_facts_preserved_privately": len(native), "source_gold_fields_unchanged": True,
             "gold_used_to_control_authored_activity_corruption": condition != "balanced_conflict",
             "private_labels_delivered_to_mapper": False, "public_support": support,
             "interpretation": "Frozen-label top-1 classification under controlled cue corruption; ambiguity reported separately",
             "new_robot_executions": 0, "new_simulator_runs": 0}
    return public, contract, audit

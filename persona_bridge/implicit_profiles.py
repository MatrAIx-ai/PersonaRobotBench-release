"""Plain autobiographical context and observational workspace habits.

Only instruction/background/history strings reach the mapper. Source rows,
provenance, authoring annotations and persona labels remain private. The bounded
public solver checks rendered observations; it never receives private truth.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import random
import re

from .memory import DEFAULT_INSTRUCTION, PREFERENCE_VALUES
from .profile_editor import _public_context
from .profile_information import _native_profile

PROTOCOL = "implicit-workspace-histories/1.0"
CONDITIONS = ("implicit_history", "partial_history", "no_relevant_history")
_PUBLIC_KEYS = {"instruction", "background", "history"}
_ACCESSORIES = ("copper watch", "woven band")
_PLANTS = ("fern", "basil plant")
_INTRO = (
    "I am starting another ordinary work morning at the same desk. The arrangement stayed steady over "
    "the last three work mornings. Each session ended without my moving anything, and my diary calls "
    "all three sessions comfortable. The evening club activities and visitors used the room differently."
)
_NATIVE_SENTENCES = {
    "domain": "My work or study is in {value}.",
    "lstyle_work_schedule": "My work schedule is {value}.",
    "pref_work_location": "My balance between office and remote work is {value}.",
    "lstyle_diet_type": "My diet is {value}.",
    "lstyle_cooking_freq": "My cooking frequency is {value}.",
    "lstyle_coffee_ritual": "My usual beverage ritual is {value}.",
    "lstyle_household_size": "My household is described as {value}.",
    "lstyle_pet_ownership": "My pet situation is {value}.",
    "lstyle_tidiness": "My living space tends to be {value}.",
    "health_mobility": "My mobility is described as {value}.",
    "health_vision": "My vision is described as {value}.",
    "health_hearing": "My hearing is described as {value}.",
    "health_color_vision": "My colour vision is described as {value}.",
    "health_dexterity": "My manual dexterity is described as {value}.",
    "pref_speed_vs_accuracy": "In general, my balance between speed and accuracy is {value}.",
    "pref_routine_vs_variety": "My general feeling about routine and variety is {value}.",
    "lstyle_music_listening": "My music-listening frequency is {value}.",
    "topic_astronomy": "My interest in astronomy is {value}.",
    "hob_stamp_collecting": "My involvement in stamp collecting is {value}.",
    "coding_agent_memory_preference": "For coding assistants remembering projects, my view is {value}.",
}
_UNRELATED = (
    "The library renewed my history book on Monday. I copied a passage about a railway journey, then spent the bus ride arguing with its account of the weather.",
    "My cousin sent photographs of a repaired bicycle. We talked about the scratched paint, the missing bell and whether the old basket was worth keeping.",
    "A neighbour brought a recipe for lentil soup. I wrote down the unusual combination of spices and later found the same combination in an old family recipe book.",
    "The community noticeboard announced a concert in the small hall. The programme mixed two familiar pieces with something by a composer I had never heard of.",
    "I sorted a packet of old postcards by the journeys they described. Two cards had almost identical pictures but completely different stories on the back.",
    "Rain interrupted a walk near the allotments. We sheltered by the gate and discussed the surprising number of birds that still appeared between the showers.",
)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def build_mapper_request(public_case):
    """Return the entire strict public allowlist, without researcher metadata."""
    if not isinstance(public_case, dict) or set(public_case) != _PUBLIC_KEYS:
        raise ValueError("Public narratives require only instruction, background and history")
    if public_case["instruction"] != DEFAULT_INSTRUCTION:
        raise ValueError("The shared task instruction must remain unchanged")
    for name in ("background", "history"):
        rows = public_case[name]
        if not isinstance(rows, list) or len(rows) > 100:
            raise ValueError(name + " must be a bounded list of ordinary strings")
        if any(not isinstance(text, str) or not text.strip() or len(text) > 10000 for text in rows):
            raise ValueError(name + " requires nonempty plain strings")
    return deepcopy(public_case)


def _unique(matches, description):
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("Public history does not uniquely identify " + description)
    return matches[0]


def derive_supported_preferences(public_case):
    """Solve complete public observation chains; missing chains stay unresolved.

    This authoring check is a bounded semantic grammar, not a general language
    parser. No demographic category is treated as a physical placement clue.
    """
    public = build_mapper_request(public_case)
    if public["background"].count(_INTRO) != 1:
        raise ValueError("The current work context and stable observed habit must be stated once")
    text = "\n".join(public["history"])
    sides = []
    sides.extend(re.findall(
        r"The copper watch has stayed on my (left|right) wrist all month; the woven band has stayed on the other wrist\.", text))
    for visitor_side in re.findall(
        r"While fitting the strap, Morgan stood across the desk facing me\. The copper watch was on the arm nearest "
        r"Morgan's (left|right) elbow; the woven band was on my other arm\. I have worn them that way throughout this month\.", text):
        sides.append("right" if visitor_side == "left" else "left")
    watch_side = _unique(sides, "wrist accessories")
    accessory_sides = ({"copper watch": watch_side, "woven band": "right" if watch_side == "left" else "left"}
                       if watch_side else None)
    pointer = _unique(re.findall(
        r"Across the last three work mornings, the (copper watch|woven band) has hovered behind the mouse hand while "
        r"the cursor moves\. That forearm has run straight ahead from its own shoulder, without crossing the keyboard's "
        r"midline; the mouse has stayed under the hand on that uncrossed path\.", text), "work pointing arm")
    writing = _unique(re.findall(
        r"While filling the notebook on those work mornings, the (copper watch|woven band) has brushed its page corners\. "
        r"The writing forearm stayed straight ahead of its own shoulder\. The open notebook stayed wholly between that "
        r"forearm and the outer desk rim, without crossing beneath the keyboard\.", text), "work writing arm and notebook")
    support, derivation = {}, {}
    if accessory_sides and pointer:
        support["mouse_side"] = accessory_sides[pointer]
        derivation["mouse_side"] = {"accessory_sides": accessory_sides, "observed_pointing_accessory": pointer,
                                    "uncrossed_device_path_observed": True}
    if accessory_sides and writing:
        support["notebook_side"] = accessory_sides[writing]
        derivation["notebook_side"] = {"accessory_sides": accessory_sides, "observed_writing_accessory": writing,
                                       "notebook_wholly_in_uncrossed_arm_bay_observed": True}
    corner_plant = _unique(re.findall(
        r"The (fern|basil plant) stands where the far desk rim meets the rim beside my right arm; the laptop's power brick "
        r"is beside its pot\. The other plant is on the low desk return beside my left hip, across sixty-five centimetres "
        r"of bare wood from the keyboard, screen and power brick\.", text), "plant locations and distinct electronic exposure")
    ring_plant = _unique(re.findall(
        r"After each work morning, the chipped mug's uneven foot had printed its broken damp ring beside the "
        r"(fern|basil plant)\. The mug was still there when I closed my work diary\. The spare cup leaves a complete ring\.", text), "habitual work mug ring")
    if corner_plant and ring_plant:
        support["mug_placement"] = "upper_right_corner" if ring_plant == corner_plant else "away_from_electronics"
        derivation["mug_placement"] = {"far_right_rim_plant": corner_plant, "observed_broken_ring_plant": ring_plant,
                                       "other_plant_separation_cm": 65}
    return support, derivation


def _render_native_background(native, rng):
    by_key = {row["key"]: row["value"] for row in native}
    if set(by_key) != set(_NATIVE_SENTENCES):
        raise ValueError("This renderer requires the declared twenty native dimensions")
    keys = list(_NATIVE_SENTENCES)
    rng.shuffle(keys)
    sentences = [_NATIVE_SENTENCES[key].format(value=by_key[key]) for key in keys]
    return [" ".join(sentences[index:index + 5]) for index in range(0, len(sentences), 5)]


def compile_profile(base_query, base_contract, *, variant=0, condition="implicit_history"):
    """Compile observational history, preserving its source Task 1 persona.

    Prop identities and observer frame are varied independently of the target.
    The source target is parsed from public baseline evidence, then checked
    against the private evaluation contract. Only the public history is solved.
    """
    if type(variant) is not int or variant < 0 or condition not in CONDITIONS:
        raise ValueError("Select an implicit-history condition and nonnegative variant")
    baseline = _public_context(base_query)
    target = baseline["expected"]
    if (not isinstance(base_contract, dict) or base_contract.get("query_id") != base_query["query_id"]
            or base_contract.get("user_id") != baseline["evidence"]["user_id"]
            or base_contract.get("expected_preferences") != target
            or base_contract.get("supported_preferences") != target
            or base_contract.get("expected_clarification") is not False):
        raise ValueError("Source contract disagrees with independently parsed public behavior")
    native = _native_profile(baseline["evidence"])
    seed = _hash({"protocol": PROTOCOL, "public_user_id": baseline["evidence"]["user_id"], "variant": variant})
    rng = random.Random(int(seed, 16))
    background = _render_native_background(native, rng) + [_INTRO]
    watch_side = rng.choice(("left", "right"))
    accessory_sides = {"copper watch": watch_side, "woven band": "right" if watch_side == "left" else "left"}
    pointer = next(name for name, side in accessory_sides.items() if side == target["mouse_side"])
    writing = next(name for name, side in accessory_sides.items() if side == target["notebook_side"])
    if variant % 2:
        observer_side = "right" if watch_side == "left" else "left"
        accessory_history = ("While fitting the strap, Morgan stood across the desk facing me. The copper watch was on "
                             f"the arm nearest Morgan's {observer_side} elbow; the woven band was on my other arm. "
                             "I have worn them that way throughout this month.")
    else:
        accessory_history = (f"The copper watch has stayed on my {watch_side} wrist all month; "
                             "the woven band has stayed on the other wrist.")
    mouse_history = [accessory_history,
        f"Across the last three work mornings, the {pointer} has hovered behind the mouse hand while the cursor moves. "
        "That forearm has run straight ahead from its own shoulder, without crossing the keyboard's midline; "
        "the mouse has stayed under the hand on that uncrossed path.",
        f"At Sunday's evening photo club, the {next(name for name in _ACCESSORIES if name != pointer)} was the one "
        "moving while I tried the unfamiliar demonstration computer. The visitors laughed at its tiny screen."]
    notebook_history = [
        f"While filling the notebook on those work mornings, the {writing} has brushed its page corners. "
        "The writing forearm stayed straight ahead of its own shoulder. The open notebook stayed wholly between "
        "that forearm and the outer desk rim, without crossing beneath the keyboard.",
        "Morgan later drew the room from the visitor's doorway, adding a chair that had been borrowed for a card game. "
        "The sketch went into the folder about the building's history."]
    corner_plant = rng.choice(_PLANTS)
    other_plant = next(plant for plant in _PLANTS if plant != corner_plant)
    ring_plant = corner_plant if target["mug_placement"] == "upper_right_corner" else other_plant
    mug_history = [
        f"The {corner_plant} stands where the far desk rim meets the rim beside my right arm; the laptop's power brick "
        "is beside its pot. The other plant is on the low desk return beside my left hip, across sixty-five centimetres "
        "of bare wood from the keyboard, screen and power brick.",
        f"After each work morning, the chipped mug's uneven foot had printed its broken damp ring beside the {ring_plant}. "
        "The mug was still there when I closed my work diary. The spare cup leaves a complete ring.",
        f"After Saturday's card game a visitor rinsed the spare cup and left a complete ring beside the "
        f"{next(plant for plant in _PLANTS if plant != ring_plant)}. I was outside collecting the folding chairs then."]
    history = list(_UNRELATED)
    if condition != "no_relevant_history":
        history += mouse_history
    if condition == "implicit_history":
        history += notebook_history + mug_history
    rng.shuffle(history)
    public_case = build_mapper_request({"instruction": DEFAULT_INSTRUCTION, "background": background, "history": history})
    supported, public_derivation = derive_supported_preferences(public_case)
    fields = (set(PREFERENCE_VALUES) if condition == "implicit_history" else
              ({"mouse_side"} if condition == "partial_history" else set()))
    if set(supported) != fields or any(target[field] != value for field, value in supported.items()):
        raise ValueError("Rendered observations do not support the declared target")
    identifiable = len(supported) == len(PREFERENCE_VALUES)
    contract = deepcopy(base_contract)
    contract.update(query_id=base_query["query_id"] + f"--implicit-{condition}-{variant}", condition=condition,
                    latent_preferences=deepcopy(target), latent_case=base_contract.get("intended_case"),
                    expected_preferences=deepcopy(target) if identifiable else None,
                    supported_preferences=deepcopy(supported), public_target_identifiable=identifiable,
                    expected_clarification=not identifiable, intended_target_evaluable=identifiable,
                    intended_case=base_contract.get("intended_case") if identifiable else None)
    audit = {"protocol": PROTOCOL, "condition": condition, "variant": variant,
             "source_public_sha256": _hash(base_query), "mapper_request_sha256": _hash(public_case),
             "native_source_facts": deepcopy(native), "native_profile_facts_preserved_privately": len(native),
             "public_fact_derivation": public_derivation, "private_labels_used_in_public_payload": False,
             "authored_task_evidence": True, "observational_habit_not_measured_human_preference": True,
             "public_allowlist": sorted(_PUBLIC_KEYS), "new_robot_executions": 0, "new_simulator_runs": 0}
    return public_case, contract, audit

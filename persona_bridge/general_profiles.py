"""Reproducible synthetic general profiles using a declared MatrAIx subset.

This module samples category labels from a pinned schema. It does not run the
MatrAIx sampler or simulator, infer undisclosed preferences, or start a policy.
Only Mira and Noah carry the separately authored Example A desk memories.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import re
import sys

from .memory import validate_user_evidence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUBSET = ROOT / "examples/persona_bridge/general_profiles/feature_subset.json"
DESK_FIXTURES = ROOT / "examples/persona_bridge/shared_desk_memory/public"
SCHEMA_VERSION = "1.0"
_NAMES = ("Mira", "Noah", "Aria", "Leo", "Sofia", "Eli", "Amara", "Kai",
          "Lina", "Owen", "Nadia", "Theo")
_ID = re.compile(r"[a-z][a-z0-9_]*\Z")
_SLUG = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_SOURCE_KEYS = ("repository", "commit", "schema_url", "schema_sha256")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def _read_json(path):
    def invalid(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=_unique, parse_constant=invalid)


def _copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + " must be a nonempty string")
    return value


def _validate_subset(raw):
    subset = _copy(raw)
    if not isinstance(subset, dict) or subset.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Feature subset requires schema_version '1.0'")
    source = subset.get("source")
    if not isinstance(source, dict) or source.get("dimension_count") != 1290:
        raise ValueError("Feature subset must identify the 1290-dimension source")
    for key in _SOURCE_KEYS:
        _text(source.get(key), "source." + key)
    if not re.fullmatch(r"[0-9a-f]{40}", source["commit"]):
        raise ValueError("source.commit must be a pinned 40-character Git SHA")
    if not re.fullmatch(r"[0-9a-f]{64}", source["schema_sha256"]):
        raise ValueError("source.schema_sha256 must be a SHA-256 digest")
    dimensions = subset.get("dimensions")
    if not isinstance(dimensions, list) or len(dimensions) != 20:
        raise ValueError("This profile format requires exactly 20 native dimensions")
    seen, indices = set(), set()
    for dim in dimensions:
        if not isinstance(dim, dict):
            raise ValueError("Every dimension must be an object")
        identifier = _text(dim.get("id"), "dimension.id")
        if not _ID.fullmatch(identifier) or identifier in seen:
            raise ValueError("Native dimension IDs must be unique schema identifiers")
        seen.add(identifier)
        for key in ("label", "category", "description"):
            _text(dim.get(key), identifier + "." + key)
        index = dim.get("index")
        if type(index) is not int or not 1 <= index <= 1290 or index in indices:
            raise ValueError("Native dimension indices must be unique integers in 1..1290")
        indices.add(index)
        values = dim.get("values")
        if (not isinstance(values, list) or not values
                or any(not isinstance(v, str) or not v.strip() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(identifier + " requires unique nonempty string categories")
        default = dim.get("defaultValue")
        # Upstream occasionally lists several defaults. Preserve that metadata;
        # generation samples values directly and projection never fills gaps.
        defaults = default if isinstance(default, list) else [default]
        if any(v is not None and v not in values for v in defaults):
            raise ValueError(identifier + " has an invalid defaultValue")
    extensions = subset.get("extensions")
    if (not isinstance(extensions, list) or len(extensions) != 1
            or not isinstance(extensions[0], dict)
            or extensions[0].get("id") != "robot.dominant_hand"
            or extensions[0].get("values") != ["Left", "Right", "Ambidextrous"]
            or extensions[0].get("source_kind") != "authored_synthetic"):
        raise ValueError("Declare robot.dominant_hand separately as an authored extension")
    for key in ("label", "description"):
        _text(extensions[0].get(key), "extension." + key)
    return subset


def load_feature_subset(path=None):
    """Read and validate the versioned, 20-dimension public feature selection.

    The file records upstream provenance; validation checks its structure and
    categorical domains. Upstream authenticity is established by the pinned
    source and source audit, not by making a network request on every load.
    """
    return _validate_subset(_read_json(DEFAULT_SUBSET if path is None else path))


def _summary(name, dims, hand):
    # Explicit phrase tables render exactly the supplied facts. They add no
    # biography, clinical interpretation, object placement, or task binding.
    phrases = {
        "lstyle_work_schedule": {
            "9-to-5": "They work a nine-to-five schedule.",
            "Flexible hours": "They work flexible hours.",
            "Shift work": "They work shifts.", "On-call": "They work on call.",
            "Freelance": "They work freelance.", "Unemployed": "They are not currently employed."},
        "pref_work_location": {
            "Strongly office": "They strongly prefer working in an office.",
            "Office-leaning": "They lean toward office work.",
            "Hybrid": "They prefer a hybrid work arrangement.",
            "Remote-leaning": "They lean toward remote work.",
            "Strongly remote": "They strongly prefer remote work."},
        "lstyle_household_size": {
            "Lives alone": "They live alone.", "2 people": "They live in a two-person household.",
            "3-4 people": "They live with a total household size of three to four people.",
            "5+ people": "They live in a household of five or more people.",
            "Communal": "They live in a communal household."},
        "lstyle_pet_ownership": {
            "Dog": "They have a dog.", "Cat": "They have a cat.",
            "Multiple pets": "They have multiple pets.",
            "Other": "They have another kind of pet.", "None": "They have no pets."},
        "lstyle_diet_type": {
            "Omnivore": "They follow an omnivorous diet.",
            "Flexitarian": "They follow a flexitarian diet.",
            "Vegetarian": "They follow a vegetarian diet.", "Vegan": "They follow a vegan diet.",
            "Pescatarian": "They follow a pescatarian diet.",
            "Keto/low-carb": "They follow a keto or low-carbohydrate diet."},
        "lstyle_cooking_freq": {
            "Daily": "They cook daily.", "Weekly": "They cook weekly.",
            "Monthly": "They cook monthly.", "Rarely": "They rarely cook.",
            "Never": f"{name} never cooks."},
        "lstyle_coffee_ritual": {
            "Home brew": "They brew coffee at home.",
            "Café regular": "They regularly visit cafés for coffee.",
            "Office coffee": "They drink coffee at the office.",
            "Tea instead": "They prefer tea to coffee.", "None": "They have no coffee ritual."},
        "lstyle_tidiness": {
            "Spotless": "They describe their usual surroundings as spotless.",
            "Tidy": "They describe their usual surroundings as tidy.",
            "Lived-in": "Their usual surroundings have a lived-in feel.",
            "Cluttered": "They describe their usual surroundings as cluttered.",
            "Chaotic": "They describe their usual surroundings as chaotic."},
        "pref_speed_vs_accuracy": {
            "Speed first": "In general, they prioritize speed over accuracy.",
            "Speed-leaning": "In general, they lean toward speed over accuracy.",
            "Balanced": "In general, they balance speed and accuracy.",
            "Accuracy-leaning": "In general, they lean toward accuracy over speed.",
            "Accuracy first": "In general, they prioritize accuracy over speed."},
        "pref_routine_vs_variety": {
            "Craves routine": "They strongly favor routine.",
            "Routine-leaning": "They lean toward routine.",
            "Balanced": "They balance routine and variety.",
            "Variety-leaning": "They lean toward variety.",
            "Craves variety": "They strongly favor variety."},
        "lstyle_music_listening": {
            "All day": "They listen to music throughout the day.",
            "Daily": "They listen to music daily.",
            "Sometimes": "They sometimes listen to music.", "Rarely": "They rarely listen to music."},
        "topic_astronomy": {
            "Passionate": "They are passionate about astronomy.",
            "Interested": "They are interested in astronomy.",
            "Neutral": "They feel neutral about astronomy.",
            "Indifferent": "They are indifferent to astronomy.",
            "Averse": "They have an aversion to astronomy."},
        "hob_stamp_collecting": {
            "Avid": "They are an avid stamp collector.",
            "Active": "They actively collect stamps.",
            "Occasional": "They occasionally collect stamps.",
            "Curious": "They are curious about stamp collecting.",
            "Never": "They do not collect stamps."},
        "coding_agent_memory_preference": {
            "Wants persistent project memory": "They want coding assistants to retain persistent project memory.",
            "Wants task-scoped memory": "They want coding-assistant memory to stay within a task.",
            "Wants explicit opt-in memory": "They want coding-assistant memory to require explicit opt-in.",
            "Prefers stateless interactions": "They prefer stateless interactions with coding assistants.",
            "Unsure": "They are unsure how coding assistants should handle memory."},
    }
    health = {
        "health_mobility": {"Full": "full mobility", "Mild limitation": "mild mobility limitations",
                            "Moderate limitation": "moderate mobility limitations",
                            "Uses mobility aid": "use of a mobility aid"},
        "health_vision": {"Normal": "normal vision", "Corrected": "corrected vision",
                          "Low vision": "low vision", "Blind": "blindness"},
        "health_hearing": {"Normal": "normal hearing", "Mild loss": "mild hearing loss",
                           "Moderate loss": "moderate hearing loss",
                           "Deaf / hard of hearing": "being deaf or hard of hearing"},
        "health_color_vision": {"Typical": "typical color vision", "Color-blind": "color blindness"},
        "health_dexterity": {"Full": "full manual dexterity", "Reduced": "reduced manual dexterity",
                             "Limited": "limited manual dexterity",
                             "Assistive needed": "a need for assistance with manual dexterity"},
    }
    def render(key):
        value = dims.get(key)
        if value is None:
            return ""
        return phrases[key].get(value, f"Their {key.replace('_', ' ')} is '{value}'.")
    first = ([f"{name}'s work or study is in {dims['domain']}."] if "domain" in dims else [])
    first.extend(render(key) for key in ("lstyle_work_schedule", "pref_work_location",
                 "lstyle_household_size", "lstyle_pet_ownership"))
    first.append(f"{name} is " + {"Left": "left-handed.", "Right": "right-handed.",
                                  "Ambidextrous": "ambidextrous."}[hand])
    second = [render(key) for key in ("lstyle_diet_type", "lstyle_cooking_freq", "lstyle_coffee_ritual",
              "lstyle_tidiness", "pref_speed_vs_accuracy", "pref_routine_vs_variety", "lstyle_music_listening")]
    health_facts = [mapping.get(dims[key], str(dims[key])) for key, mapping in health.items() if key in dims]
    third = []
    if health_facts:
        joined = ", ".join(health_facts[:-1]) + ", and " + health_facts[-1] if len(health_facts) > 1 else health_facts[0]
        third.append("They report " + joined + ".")
    third.extend(render(key) for key in ("topic_astronomy", "hob_stamp_collecting", "coding_agent_memory_preference"))
    known = {"domain", *phrases, *health}
    third.extend(f"Their {key.replace('_', ' ')} is '{value}'." for key, value in dims.items() if key not in known)
    return "\n\n".join(" ".join(sentence for sentence in paragraph if sentence)
                        for paragraph in (first, second, third) if any(paragraph))


def generate_cohort(count=12, seed=42, subset=None):
    """Create synthetic user records with all 20 declared categorical values.

    Sampling is independent and intended for interface demonstrations. It is
    not a model of population frequencies or a claim of naturally correlated
    attributes. Mira/Noah retain authored desk memories; other users have none.
    """
    if type(count) is not int or not 1 <= count <= 1000:
        raise ValueError("count must be an integer from 1 to 1000")
    if type(seed) is not int:
        raise ValueError("seed must be an integer, not a boolean")
    subset = load_feature_subset() if subset is None else _validate_subset(subset)
    rng = random.Random(seed)
    users = []
    defs = {dim["id"]: dim for dim in subset["dimensions"]}
    source = deepcopy(subset["source"])
    source_ref = source["schema_url"]
    for number in range(count):
        name = _NAMES[number] if number < len(_NAMES) else f"User {number + 1:04d}"
        slug = name.lower().replace(" ", "-")
        user_id = "synthetic:" + slug
        dims = {identifier: rng.choice(dim["values"]) for identifier, dim in defs.items()}
        hand = rng.choice(subset["extensions"][0]["values"])
        if number < 2:
            # These are explicit author choices, not implications between
            # professional context, diet, dominant hand, and physical goals.
            for key, value in {"domain": ("Education", "Engineering")[number],
                               "lstyle_diet_type": ("Vegetarian", "Omnivore")[number]}.items():
                if key in dims and value in defs[key]["values"]:
                    dims[key] = value
            hand = ("Left", "Right")[number]
            memories = deepcopy(_read_json(DESK_FIXTURES / (slug + ".json"))["memories"])
        else:
            memories = []
        facts = [{"evidence_id": "p-" + key, "key": key, "value": value,
                  "source_kind": "authored_synthetic",
                  "source_ref": source_ref + "#" + key + "; synthetic category choice"}
                 for key, value in dims.items()]
        facts.append({"evidence_id": "p-robot-dominant-hand", "key": "robot.dominant_hand",
                      "value": hand, "source_kind": "authored_synthetic",
                      "source_ref": "PersonaRobotBench authored extension; not a native MatrAIx dimension"})
        evidence = validate_user_evidence({"schema_version": SCHEMA_VERSION,
                    "user_id": user_id, "synthetic": True,
                    "history_mode": "ordered" if memories else "support_set",
                    "profile": facts, "memories": memories})
        users.append({"user_id": user_id, "display_name": name,
                      "dimensions": dims, "extensions": {"robot.dominant_hand": hand},
                      "summary": _summary(name, dims, hand), "evidence": evidence})
    return {"schema_version": SCHEMA_VERSION, "synthetic": True,
            "generation": {"method": "seeded_schema_category_sampling", "seed": seed,
                           "count": count, "distribution": "authored_demo_not_population_representative",
                           "source": source,
                           "feature_subset_sha256": hashlib.sha256(
                               json.dumps(subset, sort_keys=True, separators=(",", ":"),
                                          ensure_ascii=False).encode()).hexdigest(),
                           "curated_users": [u["user_id"] for u in users[:2]],
                           "curated_fields": ["domain", "lstyle_diet_type", "robot.dominant_hand"],
                           "memory_source": "Mira/Noah authored Example A fixtures; remaining users have no memories"},
            "users": users}


def project_profile(raw, subset=None, *, synthetic=None):
    """Select the declared native dimensions without filling unknown values.

    Accept a native ``dimensions`` object or a decoded sampler row. Importing
    is not evidence that MatrAIx sampled the record or that a human verified it.
    The caller or source record must explicitly declare synthetic status.
    """
    raw = _copy(raw)
    if not isinstance(raw, dict):
        raise ValueError("Imported profile must be a JSON object")
    subset = load_feature_subset() if subset is None else _validate_subset(subset)
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Imported metadata must be an object")
    declarations = [x for x in (synthetic, raw.get("synthetic"), metadata.get("synthetic")) if x is not None]
    if not declarations:
        raise ValueError("Declare synthetic status in the record or pass synthetic=True/False")
    if any(type(value) is not bool for value in declarations):
        raise ValueError("synthetic status must be a boolean")
    if len(set(declarations)) != 1:
        raise ValueError("Conflicting synthetic status declarations")
    synthetic = declarations[0]
    values = raw.get("dimensions", raw)
    if not isinstance(values, dict):
        raise ValueError("Imported dimensions must be an object")
    dims = {}
    for definition in subset["dimensions"]:
        key = definition["id"]
        value = values.get(key)
        if value is not None and (not isinstance(value, str) or value not in definition["values"]):
            raise ValueError("Invalid category for " + key)
        dims[key] = value
    extensions = raw.get("extensions", metadata.get("extensions", {}))
    if not isinstance(extensions, dict):
        raise ValueError("Imported extensions must be an object")
    if "extensions" in metadata and not isinstance(metadata["extensions"], dict):
        raise ValueError("Imported metadata.extensions must be an object")
    hand = extensions.get("robot.dominant_hand")
    if hand is not None and hand not in subset["extensions"][0]["values"]:
        raise ValueError("Invalid category for robot.dominant_hand")
    if ("extensions" in raw and "extensions" in metadata
            and raw["extensions"].get("robot.dominant_hand") != metadata["extensions"].get("robot.dominant_hand")):
        raise ValueError("Conflicting dominant-hand declarations")
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False).encode()).hexdigest()
    original_id = raw.get("persona_id", raw.get("user_id"))
    if original_id is not None and (isinstance(original_id, bool) or not isinstance(original_id, (str, int))):
        raise ValueError("Imported persona identifier must be a string or integer")
    slug = re.sub(r"[^a-z0-9]+", "-", str(original_id or "projected-" + digest[:12]).lower()).strip("-")
    slug = slug[:80] or "projected-" + digest[:12]
    prefix = "synthetic:" if synthetic else "imported:"
    if original_id is not None and str(original_id).startswith(prefix):
        slug = re.sub(r"[^a-z0-9]+", "-", str(original_id)[len(prefix):].lower()).strip("-")[:80]
        slug = slug or "projected-" + digest[:12]
    user_id = prefix + slug
    facts = [{"evidence_id": "p-" + key, "key": key, "value": value,
              "source_kind": "imported_unverified",
              "source_ref": "import SHA256 " + digest + "; " + subset["source"]["schema_url"] + "#" + key}
             for key, value in dims.items() if value is not None]
    if hand is not None:
        facts.append({"evidence_id": "p-robot-dominant-hand", "key": "robot.dominant_hand",
                      "value": hand, "source_kind": "imported_unverified",
                      "source_ref": "import SHA256 " + digest + "; explicitly supplied benchmark extension"})
    evidence = validate_user_evidence({"schema_version": SCHEMA_VERSION, "user_id": user_id,
                                      "synthetic": synthetic, "history_mode": "support_set",
                                      "profile": facts, "memories": []})
    unknowns = [key for key, value in dims.items() if value is None]
    known = len(dims) - len(unknowns)
    summary = (f"This unverified imported record supplies {known} of the 20 selected native categories. "
               "Missing categories remain unknown. No interaction history or task preferences were imported.")
    return {"schema_version": SCHEMA_VERSION, "synthetic": synthetic,
            "record_origin": "unverified_import", "user_id": user_id,
            "dimensions": dims, "extensions": {"robot.dominant_hand": hand},
            "unknown_dimensions": unknowns,
            "unknown_extensions": ["robot.dominant_hand"] if hand is None else [],
            "summary": summary, "evidence": evidence,
            "metadata": {"synthetic": synthetic, "record_origin": "unverified_import",
                         "input_sha256": digest, "input_persona_id": original_id,
                         "source_metadata": metadata, "source_provenance": raw.get("provenance"),
                         "feature_source": deepcopy(subset["source"]),
                         "method": "declared_feature_subset_projection_no_imputation"}}


def write_projection(projected, outdir):
    """Export one projected record with a native profile and mapper evidence."""
    projected = _copy(projected)
    if projected.get("record_origin") != "unverified_import":
        raise ValueError("Expected an unverified imported projection")
    evidence = validate_user_evidence(projected["evidence"])
    native = {"persona_id": projected["user_id"], "dimensions": projected["dimensions"],
              "metadata": {**projected["metadata"], "summary": projected["summary"],
                           "extensions": projected["extensions"],
                           "unknown_dimensions": projected["unknown_dimensions"],
                           "unknown_extensions": projected["unknown_extensions"]}}
    files = {"projection.json": _json_text(projected),
             "native/projected_user.json": _json_text(native),
             "evidence/projected_user.json": _json_text(evidence)}
    _write_files(files, outdir)
    return {"output_dir": str(outdir), "user_id": projected["user_id"],
            "known_native_dimensions": 20 - len(projected["unknown_dimensions"]),
            "unknown_native_dimensions": len(projected["unknown_dimensions"]), "files": sorted(files)}


def _json_text(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _cohort_files(cohort):
    if (not isinstance(cohort, dict) or cohort.get("schema_version") != SCHEMA_VERSION
            or cohort.get("synthetic") is not True or not isinstance(cohort.get("generation"), dict)
            or not isinstance(cohort.get("users"), list) or not cohort["users"]):
        raise ValueError("Expected a generated synthetic cohort")
    generation = cohort["generation"]
    if generation.get("count") != len(cohort["users"]):
        raise ValueError("Cohort count differs from the number of users")
    files = {"cohort.json": _json_text(cohort)}
    cards = ["# Synthetic general user profiles", "",
             "Authored demonstration data using 20 categorical MatrAIx schema dimensions "
             "and one separately authored dominant-hand extension. These are fictional "
             "users, not observed participants or population-representative samples.", "",
             f"Seed: {generation.get('seed')}. Users: {generation['count']}.", "",
             "Only Mira and Noah include prior authored desk memories; other users have "
             "no task ground truth or interaction history in this release.", ""]
    seen = set()
    for user in cohort["users"]:
        user_id = _text(user.get("user_id"), "user_id")
        if not user_id.startswith("synthetic:"):
            raise ValueError("Only synthetic user IDs are supported")
        slug = user_id.removeprefix("synthetic:")
        if not _SLUG.fullmatch(slug) or slug in seen:
            raise ValueError("User IDs must have unique filesystem-safe slugs")
        seen.add(slug)
        evidence = validate_user_evidence(user["evidence"])
        if evidence["user_id"] != user_id or evidence["synthetic"] is not True:
            raise ValueError("Evidence must belong to the synthetic user")
        native = {"persona_id": user_id, "dimensions": deepcopy(user["dimensions"]),
                  "metadata": {"synthetic": True, "summary": user["summary"],
                               "extensions": deepcopy(user["extensions"]),
                               "generation": deepcopy(generation)}}
        files["native/" + slug + ".json"] = _json_text(native)
        files["evidence/" + slug + ".json"] = _json_text(evidence)
        cards.extend(["## " + _text(user.get("display_name"), "display_name"), "",
                      user["summary"], "",
                      f"[Native profile](native/{slug}.json) · [Inference evidence](evidence/{slug}.json)", ""])
    files["PROFILE_CARDS.md"] = "\n".join(cards)
    return files


def write_cohort(cohort, outdir):
    """Write a cohort without overwriting different files or deleting history.

    Identical reruns are allowed. All managed paths are checked before writing;
    a different existing cohort requires a fresh output directory. Symlinks in
    managed paths are rejected to avoid writing outside the requested directory.
    """
    cohort = _copy(cohort)
    files = _cohort_files(cohort)
    _write_files(files, outdir)
    return {"output_dir": str(outdir), "users": len(cohort["users"]),
            "native_dimensions": 20, "authored_extensions": 1, "files": sorted(files)}


def _write_files(files, outdir):
    outdir = Path(outdir)
    for marker in ("cohort.json", "projection.json"):
        if marker not in files and (outdir / marker).exists():
            raise ValueError("Output already contains another data format; use a fresh output directory")
    for name, text in files.items():
        path = outdir / name
        for parent in (outdir, *path.relative_to(outdir).parents):
            candidate = parent if parent == outdir else outdir / parent
            if candidate.is_symlink():
                raise ValueError("Symlink output paths are not supported: " + str(candidate))
            if candidate.exists() and not candidate.is_dir():
                raise ValueError("Output parent is not a directory: " + str(candidate))
        if path.is_symlink():
            raise ValueError("Symlink output paths are not supported: " + str(path))
        if path.exists() and (not path.is_file() or path.read_text(encoding="utf-8") != text):
            raise ValueError("Output differs from existing data; use a fresh output directory: " + str(path))
    for name, text in files.items():
        path = outdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Create a reproducible synthetic cohort")
    generate.add_argument("--count", type=int, default=12)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--output-dir", required=True)
    generate.add_argument("--subset")
    project = commands.add_parser("project", help="Subset an imported profile while preserving unknowns")
    project.add_argument("--input", required=True)
    project.add_argument("--output-dir", required=True)
    project.add_argument("--subset")
    status = project.add_mutually_exclusive_group()
    status.add_argument("--synthetic", action="store_const", const=True, default=None, dest="synthetic")
    status.add_argument("--non-synthetic", action="store_const", const=False, dest="synthetic")
    args = parser.parse_args(argv)
    try:
        subset = load_feature_subset(args.subset)
        if args.command == "generate":
            result = write_cohort(generate_cohort(args.count, args.seed, subset), args.output_dir)
        else:
            result = write_projection(project_profile(_read_json(args.input), subset,
                                      synthetic=args.synthetic), args.output_dir)
    except (OSError, ValueError, TypeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(_json_text(result), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

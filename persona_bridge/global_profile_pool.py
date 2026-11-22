"""One immutable, task-independent profile pool shared by every robot task.

The authored ambiguity layer is generated once from a user ID and a fixed seed.
It does not consume task IDs, task labels, model predictions or task-specific
HRI. The original background and life notes remain byte-for-byte text prefixes.
Only the separate HRI/instruction/native-option layer may vary between tasks.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import uuid


PROTOCOL = "shared-global-ambiguous-profile-pool/2.0"
DEFAULT_SEED = 20261109
EXPECTED_USERS = 1000
AXIS_TEXT = {
    "activity_and_duration_dependent_hand_roles": (
        "The hand that looks most practised changes with the activity. During a long session I sometimes swap which hand leads, whereas brief familiar actions can follow an older habit; my general notes do not identify one hand for every situation.",
        "Writing, eating, operating controls and handling small tools do not always use the same leading hand for me. Fatigue and the length of the session can change the division of work between my hands.",
        "I use different hand roles across detailed work and routine actions. A short session can look different from sustained work, and an observation from one activity is an unreliable guide to all the others.",
    ),
    "visible_access_and_closed_storage": (
        "I sometimes leave frequently used belongings visible for the next activity, but at other times close them away to make the space feel settled. The item, who is around and whether I expect to use it again all matter.",
        "Easy access can make an open arrangement convenient while I am active, yet I also like the uncluttered feeling of things being behind a cover or door. My notes describe both habits without giving a single rule for every possession.",
        "Some belongings stay in sight between repeated uses; others disappear behind panels once the activity is over. I can change that arrangement when the room is shared or the next use is uncertain.",
    ),
    "drying_ventilation_and_final_putaway": (
        "A place that I use while something airs or dries may differ from where I leave it once ready. On some days the temporary arrangement lasts, and on other days I finish by moving the item again.",
        "I distinguish a surface used during cleaning from the place used after cleaning, but the two sometimes coincide. Seeing an item at one stage does not always reveal where I want it at the end.",
        "Recently handled items sometimes remain exposed for ventilation before I return to the usual routine. Whether that exposed position is temporary or the final arrangement depends on the object and the occasion.",
    ),
    "reach_visibility_and_workspace_interference": (
        "Within easy reach is helpful for repeated actions, while keeping a working area clear helps concentration. I move between those priorities when the activity, available space or expected duration changes.",
        "I value seeing and reaching an item quickly, yet I also dislike it interrupting the space where another action happens. My everyday arrangements reflect both concerns rather than one universal distance or side.",
        "An accessible position can feel comfortable during active use and intrusive during focused work. I sometimes move the same belonging further away when another part of the activity becomes important.",
    ),
    "safety_spill_and_convenience": (
        "I weigh convenience against spills, delicate belongings and movement through a shared area. If visitors, children or animals are present, those considerations can change the arrangement, without that being my everyday situation.",
        "The quickest arrangement is not always the one I use when something can spill or be knocked. A crowded or shared occasion can produce a different choice from an ordinary quiet day.",
        "Fragility and accidental contact sometimes matter more than easy access, but on routine occasions I may accept a less protected position. My general background does not say which concern is active in every episode.",
    ),
    "audio_focus_and_shared_activity": (
        "For some focused activities I reduce surrounding sound, while shared or repetitive activities can be more comfortable with noticeable background audio. Distance, other people and the kind of work influence what feels suitable.",
        "A listening level that suits a social or repetitive activity can distract me during close concentration. I sometimes use a quieter setting or a different listening arrangement when the surroundings change.",
        "My sound environment varies between concentrated work and activities shared with others. Past loud and quiet sessions both appear in my notes, without establishing one level for every new situation.",
    ),
    "frequency_project_phase_and_organization": (
        "During an unfinished project I may group things by the next action, but after finishing I sometimes return to a category-based arrangement. Frequently used and occasional belongings need not follow the same system.",
        "I alternate between keeping the current set together and putting items back with similar items. How often I expect to use them and whether the project is ongoing affect that choice.",
        "An arrangement that looks untidy between steps can be useful to me, while a completed activity may end with a more regular layout. My general organization style alone does not specify the final position of each object.",
    ),
    "sequence_urgency_and_competing_priorities": (
        "I sometimes deal with the most immediate inconvenience first and sometimes secure a risk before continuing. Time pressure, hygiene and what another person needs can change the order of otherwise familiar actions.",
        "My usual sequence is flexible when a delicate object, a spill or an urgent interruption appears. I may prioritize clearing space on one occasion and protecting or cleaning something on another.",
        "Several concerns can compete at the start of a routine: making room, finishing quickly, keeping things clean and avoiding damage. Which one takes priority depends on the current episode rather than a fixed order for all activities.",
    ),
}


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def json_hash(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
            handle.write(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                                    allow_nan=False).encode() + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def ambiguity_notes(user_id, seed=DEFAULT_SEED):
    """Return eight task-independent notes; no task or label argument exists."""
    if not isinstance(user_id, str) or not user_id or type(seed) is not int:
        raise ValueError("A user identity and integer global seed are required")
    axes = sorted(AXIS_TEXT, key=lambda axis: json_hash([PROTOCOL, "order", seed, user_id, axis]))
    notes = []
    for axis in axes:
        options = AXIS_TEXT[axis]
        variant = int(json_hash([PROTOCOL, "variant", seed, user_id, axis]), 16) % len(options)
        notes.append(options[variant])
    return axes, notes


def _source_rows(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    lines = [line for line in raw.splitlines(keepends=True) if line.strip()]
    if len(lines) != EXPECTED_USERS:
        raise ValueError("The shared global pool requires exactly 1,000 frozen users")
    rows = []
    ids = set()
    for line in lines:
        row = json.loads(line)
        uid = row.get("contract", {}).get("user_id")
        if not isinstance(uid, str) or not uid or uid in ids:
            raise ValueError("Frozen user IDs must be nonempty and unique")
        ids.add(uid)
        request = row.get("request", {})
        for field in ("background", "history"):
            items = request.get(field)
            if (not isinstance(items, list) or not items
                    or any(not isinstance(text, str) or not text.strip() for text in items)):
                raise ValueError("Source background and life notes must be nonempty narrative lists")
        rows.append((uid, row, hashlib.sha256(line).hexdigest()))
    return path, hashlib.sha256(raw).hexdigest(), sorted(rows, key=lambda item: item[0])


def _profiles(source, seed):
    records = []
    for uid, row, source_row_hash in source:
        # Only identity and seed enter authoring. Source gold stays private and
        # is protected by source hashes rather than consulted for generation.
        axes, notes = ambiguity_notes(uid, seed)
        base_background = deepcopy(row["request"]["background"])
        base_history = deepcopy(row["request"]["history"])
        background = base_background + base_history + notes
        records.append({
            "user_id": uid, "background": background,
            "profile_sha256": json_hash(background),
            "base_background_sha256": json_hash(base_background),
            "base_history_sha256": json_hash(base_history),
            "ambiguity_notes": notes, "ambiguity_axes_order": axes,
            "base_background": base_background, "base_history": base_history,
            "source_row_sha256": source_row_hash,
        })
    return records


def _validate_profile(profile, *, seed=None):
    if not isinstance(profile, dict) or not isinstance(profile.get("user_id"), str):
        raise ValueError("Invalid shared profile record")
    for field in ("background", "base_background", "base_history", "ambiguity_notes"):
        if (not isinstance(profile.get(field), list)
                or any(not isinstance(item, str) or not item.strip() for item in profile[field])):
            raise ValueError("Shared narrative fields must be lists of nonempty strings")
    if (profile["background"] != profile["base_background"] + profile["base_history"] + profile["ambiguity_notes"]
            or profile.get("profile_sha256") != json_hash(profile["background"])
            or profile.get("base_background_sha256") != json_hash(profile["base_background"])
            or profile.get("base_history_sha256") != json_hash(profile["base_history"])):
        raise ValueError("Shared profile or original-text preservation hash differs")
    if (len(profile["ambiguity_notes"]) != len(AXIS_TEXT)
            or set(profile.get("ambiguity_axes_order", ())) != set(AXIS_TEXT)):
        raise ValueError("Every shared profile requires all eight global ambiguity axes")
    if seed is not None:
        axes, notes = ambiguity_notes(profile["user_id"], seed)
        if axes != profile["ambiguity_axes_order"] or notes != profile["ambiguity_notes"]:
            raise ValueError("Global ambiguity differs from its task-independent generation seed")


def load_global_pool(output_dir):
    """Read and verify the frozen pool, including its unmodified source file."""
    output = Path(output_dir).resolve()
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("Unsupported shared profile pool version")
    if manifest.get("implementation_sha256") != file_hash(__file__):
        raise ValueError("Shared-profile implementation changed after pool freeze")
    source_path, source_hash, source = _source_rows(manifest["source_rows_file"])
    if source_hash != manifest.get("source_rows_sha256"):
        raise ValueError("Original frozen profile/Task 1 data changed")
    profiles_path = output / "private" / "profiles.jsonl"
    if file_hash(profiles_path) != manifest.get("profiles_file_sha256"):
        raise ValueError("Frozen shared profile pool file changed")
    profiles = [json.loads(line) for line in profiles_path.read_bytes().splitlines() if line.strip()]
    if (len(profiles) != EXPECTED_USERS or len({row.get("user_id") for row in profiles}) != EXPECTED_USERS
            or json_hash(profiles) != manifest.get("profiles_canonical_sha256")):
        raise ValueError("Shared profile count, identities or canonical hash differ")
    for profile in profiles:
        _validate_profile(profile, seed=manifest["seed"])
    if profiles != _profiles(source, manifest["seed"]):
        raise ValueError("Shared profiles differ from their preserved original texts")
    return manifest, profiles


def build_global_pool(source_rows_path, output_dir, seed=DEFAULT_SEED):
    """Freeze one global pool exactly once; no task information is accepted."""
    if type(seed) is not int:
        raise ValueError("The global seed must be an integer")
    source_path, source_hash, source = _source_rows(source_rows_path)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (output / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (output / "manifest.json").exists():
            manifest, profiles = load_global_pool(output)
            if (manifest["seed"] != seed or manifest["source_rows_file"] != str(source_path)
                    or manifest["source_rows_sha256"] != source_hash):
                raise ValueError("Existing global pool has different immutable build parameters")
            return manifest, profiles
        private = output / "private"
        private.mkdir(exist_ok=True, mode=0o700)
        profiles_path = private / "profiles.jsonl"
        if profiles_path.exists():
            raise ValueError("Incomplete immutable pool exists; inspect it rather than overwriting")
        profiles = _profiles(source, seed)
        for profile in profiles:
            _validate_profile(profile, seed=seed)
        with os.fdopen(os.open(profiles_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
            for profile in profiles:
                handle.write(json_bytes(profile) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        manifest = {
            "protocol": PROTOCOL, "seed": seed, "users": EXPECTED_USERS,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_rows_file": str(source_path), "source_rows_sha256": source_hash,
            "profiles_file": "private/profiles.jsonl",
            "profiles_file_sha256": file_hash(profiles_path),
            "profiles_canonical_sha256": json_hash(profiles),
            "implementation_sha256": file_hash(__file__),
            "global_ambiguity_axes": list(AXIS_TEXT), "global_axes_per_user": len(AXIS_TEXT),
            "public_profile_composition": ["original background", "original frozen life notes", "one global authored ambiguity layer"],
            "generation_inputs": ["user_id", "global_seed"],
            "task_ids_or_labels_used_for_profile_authoring": False,
            "source_profile_and_Task1_gold_file_unchanged": file_hash(source_path) == source_hash,
            "existing_Task2_gold_scope": "Independent existing label pool remains unchanged; this builder neither reads nor writes it",
            "no_task_specific_persona_claim": True,
            "task_invariance_contract": "The complete background list and its profile_sha256 are identical for this user in every task and HRI condition",
            "inference_contract": "One fixed input and a forced native persona; no interactive clarification or additional evidence during inference",
            "model_calls": 0, "simulator_runs": 0,
        }
        _atomic_json(output / "manifest.json", manifest)
        return manifest, profiles


def build_task_request(profile, instruction, case_options, hri):
    """Combine a frozen full profile with already-authored task-local inputs."""
    _validate_profile(profile)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("A fixed task instruction is required")
    if (not isinstance(case_options, dict) or not 2 <= len(case_options) <= 4
            or not set(case_options) <= {"A", "B", "C", "D"}):
        raise ValueError("Native task options must supply two to four task-local alternatives")
    if (not isinstance(hri, list)
            or any(not isinstance(item, str) or not item.strip() for item in hri)):
        raise ValueError("HRI must be a fixed list of narrative observations")
    # Validate finite JSON data before detaching all caller-owned values.
    json_bytes(case_options)
    return {"instruction": instruction, "background": deepcopy(profile["background"]),
            "history": deepcopy(hri), "case_options": deepcopy(case_options)}


def verify_cross_task_invariance(profiles_or_pool_dir, native_catalog, output_path=None):
    """Stream all profile/task bindings without saving 100,000 request bodies."""
    pool_manifest = None
    if isinstance(profiles_or_pool_dir, (str, Path)):
        pool_manifest, profiles = load_global_pool(profiles_or_pool_dir)
    else:
        profiles = list(profiles_or_pool_dir)
    tasks = native_catalog.get("tasks") if isinstance(native_catalog, dict) else list(native_catalog)
    if (not isinstance(tasks, list) or len(tasks) != 100
            or {task.get("task_id") for task in tasks} != set(range(1, 101))):
        raise ValueError("The invariance audit requires all 100 canonical task contracts")
    if len(profiles) != EXPECTED_USERS or len({p.get("user_id") for p in profiles}) != EXPECTED_USERS:
        raise ValueError("The invariance audit requires the same 1,000 unique users")
    bindings = hashlib.sha256()
    count = 0
    for profile in profiles:
        _validate_profile(profile)
        expected = profile["profile_sha256"]
        for task in sorted(tasks, key=lambda item: item["task_id"]):
            request = build_task_request(profile, task["instruction"], task["case_options"], [])
            observed = json_hash(request["background"])
            if observed != expected or request["background"] != profile["background"]:
                raise ValueError("A task altered the shared user profile")
            bindings.update(json_bytes([profile["user_id"], task["task_id"], observed]) + b"\n")
            count += 1
    report = {
        "protocol": "shared-profile-cross-task-invariance/1.0", "audit_status": "passed",
        "users": len(profiles), "tasks": len(tasks), "verified_profile_task_bindings": count,
        "same_profile_sha256_for_all_tasks": True, "streamed_binding_sha256": bindings.hexdigest(),
        "profiles_file_sha256": pool_manifest["profiles_file_sha256"] if pool_manifest else None,
        "task_specific_background_rewrites": 0, "model_calls": 0, "simulator_runs": 0,
        "scope": "Profile reuse invariant only; user-task labels and HRI are separate frozen artifacts",
    }
    if output_path is not None:
        _atomic_json(output_path, report)
    return report

"""Source-bound V2D handoffs into persona_bridge's public sensor interface.

The pilot's ConditioningBundle remains responsible for checking source bytes,
subject mappings and admissible history. This adapter retains that contract;
it does not run a motion encoder or infer preferences from an identity/trait.
Private scoring lives in v2d_criteria, independently of the public instruction.
"""
from copy import deepcopy
from dataclasses import dataclass
import json

from .instructions import json_hash
from .memory import validate_user_evidence
from .profiles import normalize_profile
from .runtime import PublicPolicyContext, build_public_observation, create_public_policy


DATASET_CONTRACTS = {
    "gait3d": {
        "identity": "Anonymous subject ID; preserve leading zeros.",
        "persona": "Independent same-user walking support: body-normalized joint geometry and phase. No demographics or assumed capture FPS.",
        "task": "Locomotion goal and physically valid gait; fixed-root playback alone is insufficient.",
        "limitations": "Identity-conditioned gait support, not cross-action history. Timing needs verified source timestamps.",
    },
    "actionsense": {
        "identity": "Released subject ID.",
        "persona": "Source-mapped handedness, expertise, surveys and preferences; admissible action history with native timestamps.",
        "task": "Instrumented object outcome and physical validity for the named kitchen task.",
        "limitations": "Handedness and expertise are context, not automatically a required hand, speed or object order. Workload is a session condition.",
    },
    "autsl": {
        "identity": "Released signer ID.",
        "persona": "Same-signer, held-out-sign support: body-normalized wrist/upper-body geometry; timing only when verified.",
        "task": "Semantic sign check independent of signer-style constraints.",
        "limitations": "No participant demographics without an explicit mapping. Wrist matching does not establish correct handshape or sign semantics.",
    },
    "wlasl": {
        "identity": "Released signer ID; gloss and variation remain task conditions.",
        "persona": "Admissible same-signer, cross-sign support; control provider, camera and reconstruction confounds.",
        "task": "Semantic sign check independent of signer-style constraints.",
        "limitations": "Source appearance and website identity are not behavioral style. Geometry checker is not ASL semantic validation.",
    },
    "arctic": {
        "identity": "Verbatim released subject ID and verified subject templates.",
        "persona": "Object-relative bimanual motion from admissible same-user MANO/SMPL-X and articulated-object support.",
        "task": "Articulated-object state, measured contact and physical validity.",
        "limitations": "Gender/body templates do not imply preferences; changing object geometry requires a declared retarget/frame mapping.",
    },
    "epic_kitchens": {
        "identity": "Released participant ID.",
        "persona": "Observed tool/action-order choices in admissible history; narration supplies action semantics only.",
        "task": "Instrumented object outcome: e.g. cupboard hinge, drawer travel or tap flow.",
        "limitations": "Repeated labels alone do not prove habit. Choices require observable alternatives, source evidence and a matching detector.",
    },
    "ntu120": {
        "identity": "Performer Pxxx from the release ID, distinct from tracking ID.",
        "persona": "Cross-action same-performer support: body-normalized 25-joint geometry with tracking-quality checks.",
        "task": "Action goal plus relevant object state; finger semantics cannot be scored from a body-only skeleton.",
        "limitations": "Setup/view/repetition are conditions. No per-user demographics or absolute timing without released mappings/timestamps.",
    },
}

# The source bundle also archives post-session survey conditions. They are not
# pre-action observations. Retain only explicit task/acquisition context here.
_CONDITION_FIELDS = {
    "gait3d": {"camera_id", "video_id", "sequence_id"},
    "actionsense": set(),
    "autsl": {"class_id", "turkish_gloss", "repetition"},
    "wlasl": {"variation_id", "source"},
    "arctic": {"object", "intent", "repetition"},
    "epic_kitchens": {"verb", "verb_class", "noun", "noun_class", "all_nouns", "all_noun_classes", "annotation_split", "media_storage_split"},
    "ntu120": {"action_class", "setup", "camera", "repetition"},
}


def _leaves(value, prefix=""):
    for key, child in value.items():
        path = prefix + "/" + key.replace("~", "~0").replace("/", "~1")
        if isinstance(child, dict):
            yield from _leaves(child, path)
        elif child is not None:
            yield path, child


def _hash(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(x not in "0123456789abcdef" for x in value):
        raise ValueError(label + " requires a lowercase SHA256")
    return value


def _record_identity(record):
    # Pilot source index rows retain integer signer IDs, while PersonaSample's
    # user_id is a string. This conversion never strips source leading zeros.
    return str(record.get("user_id", record.get("user", {}).get("user_id")))


@dataclass(frozen=True)
class V2DHandoff:
    """Immutable public payload; caller cannot mutate the instruction after bind."""
    serialized: str

    @property
    def payload(self):
        return json.loads(self.serialized)

    @property
    def instruction(self):
        return self.payload["personalized_instruction"]

    @property
    def raw_instruction(self):
        return self.payload["raw_instruction"]

    @property
    def sha256(self):
        return json_hash(self.payload)

    def create_policy(self, factory, *, runtime_task_id, folder, joint_names, physics_dt):
        """Use main's policy factory ABI after the task package is registered.

        runtime_task_id is the runner's registered task ID, NOT a clip number.
        A task owner supplies this binding; this method does not register tasks.
        """
        context = PublicPolicyContext(runtime_task_id, folder, self.instruction,
                                      tuple(joint_names), physics_dt)
        return create_public_policy(factory, context)

    def observation(self, raw, *, time_s, camera_names):
        return build_public_observation(raw, self, time_s=time_s, camera_names=camera_names)


def compile_v2d_handoff(conditioning):
    """Compile a verified pilot bundle without consulting a goal/checker file.

    Serialized bundles are accepted for audit/replay, not authenticated by this
    function. The CLI constructs them fresh with the existing pilot adapter,
    which validates actual source files. Hashes here detect accidental drift.
    """
    bundle = conditioning.to_dict() if hasattr(conditioning, "to_dict") else deepcopy(conditioning)
    if bundle.get("format") != "persona_robot_bench.conditioning.v1":
        raise ValueError("Expected the existing pilot ConditioningBundle format")
    ep, persona, audit, provenance = (bundle[k] for k in ("episode", "persona", "audit", "provenance"))
    dataset, user, query = (ep[k] for k in ("source_dataset", "user_id", "query_id"))
    if dataset not in DATASET_CONTRACTS or not isinstance(user, str) or not user:
        raise ValueError("Unsupported dataset or missing verbatim user identity")
    identity = persona.get("identity")
    if not identity or identity.get("source_dataset") != dataset or identity.get("user_id") != user:
        raise ValueError("Conditioned identity differs from the intended dataset/user")
    forbidden = {query, *ep.get("candidate_ids", [])}
    hashes, records = provenance["source_sample_hashes"], provenance["source_index_records"]
    support = persona.get("history", [])
    if audit.get("target_trajectories_in_model_input") is not False:
        raise ValueError("History exclusion audit is missing")
    support_ids = [x["support_id"] for x in support]
    if len(support_ids) != len(set(support_ids)) or forbidden.intersection(support_ids):
        raise ValueError("Duplicate or target/candidate history leakage")
    if set(support_ids) - set(audit["support_ids"]):
        raise ValueError("History is not in the upstream admissible support set")
    for sid in [query, *support_ids]:
        if sid not in records or json_hash(records[sid]) != _hash(hashes.get(sid), "Source record"):
            raise ValueError("Source record hash changed")
        if _record_identity(records[sid]) != user:
            raise ValueError("Source record belongs to another user")
    contexts = provenance.get("source_contexts", {})
    target_hashes = {h for sid in forbidden for h in contexts.get(sid, {}).get("trajectory_hashes", [])}
    for item in support:
        sid = item["support_id"]
        source_action = records[sid].get("action", records[sid].get("task", {}).get("semantic_action"))
        if source_action is not None and source_action != item["semantic_action"]:
            raise ValueError("Support action differs from its source record")
        if target_hashes.intersection(contexts.get(sid, {}).get("trajectory_hashes", [])):
            raise ValueError("Target trajectory bytes leaked under another support ID")
    raw = bundle["task_context"].get("instruction")
    action = bundle["task_context"].get("semantic_action")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("Source task requires semantic_action")
    generated_instruction = raw is None or raw == ""
    if generated_instruction:
        # AUTSL/ARCTIC release labels but no imperative instruction. This is
        # explicitly benchmark-authored wording, not an invented annotation.
        raw = ("Perform the AUTSL sign labeled " if dataset == "autsl" else "Perform the annotated action ") + repr(action) + "."
    elif not isinstance(raw, str) or not raw.strip():
        raise ValueError("Source instruction must be text or missing")
    query_action = records[query].get("action", records[query].get("task", {}).get("semantic_action"))
    if query_action is not None and query_action != action:
        raise ValueError("Task semantics differ from the source query")
    profile = []
    for i, (key, value) in enumerate(_leaves(persona.get("explicit_persona", {}))):
        item = audit.get("explicit_leaf_evidence", {}).get(key)
        if not item or str(item.get("source_subject_id")) != str(identity["source_subject_id"]):
            raise ValueError("Explicit profile leaf has no matching source subject evidence")
        if item.get("scope") == "population_statistics_only":
            raise ValueError("Population statistics cannot supervise a user")
        profile.append({"evidence_id": "profile-" + str(i), "key": key, "value": value,
                        "source_kind": "verified_user_record", "source_ref": "sha256:" + _hash(item["source_sha256"], "Profile source"),
                        "task_scope": "dataset:" + dataset})
    memories = [{"evidence_id": "support-" + str(i), "user_id": dataset + ":" + user,
                 "event": "Released action label: " + h["semantic_action"],
                 "source_kind": "verified_user_record", "source_ref": "sha256:" + hashes[h["support_id"]],
                 "task_scope": "dataset:" + dataset, "event_time": None} for i, h in enumerate(support)]
    evidence = validate_user_evidence({"schema_version": "1.0", "user_id": dataset + ":" + user,
                    "synthetic": False, "history_mode": "support_set", "profile": profile, "memories": memories})
    normalized = normalize_profile({"persona_id": dataset + ":" + user,
                    "attributes": [{"id": p["key"], "value": p["value"], "source_path": p["key"]} for p in profile],
                    "metadata": {"source_dataset": dataset, "verbatim_user_id": user}})
    public_support = [{"evidence_id": m["evidence_id"], "support_id": h["support_id"],
                       "semantic_action": h["semantic_action"], "source_record_sha256": hashes[h["support_id"]],
                       "modalities": list(h.get("observation", {}).get("modalities", []))}
                      for m, h in zip(memories, support)]
    # Context is retained without raw paths, target objects or archived source
    # rows. Condition metadata has already been selected by the pilot adapter.
    source_condition = bundle["task_context"].get("condition", {})
    context = {key: deepcopy(value) for key, value in source_condition.items() if key in _CONDITION_FIELDS[dataset]}
    public = {"schema_version": "persona_bridge.v2d_handoff.v1", "status": "CONTEXT_READY",
              "binding": {"source_dataset": dataset, "user_id": user, "source_subject_id": identity["source_subject_id"],
                          "query_id": query, "source_record_sha256": hashes[query]},
              "raw_instruction": raw, "semantic_action": action, "condition": context,
              "withheld_condition_fields": sorted(set(source_condition) - set(context)),
              "profile": normalized, "user_evidence": evidence, "support": public_support,
              "history_protocol": {"mode": ep["history_mode"], "heldout_actions": ep.get("heldout_actions", []),
                                   "allow_same_recording": ep.get("allow_same_recording", False),
                                   "past_to_future_claim": bool(audit.get("past_to_future_claim"))},
              "persona_constraints_status": "NOT_EVALUATED",
              "unknowns": ["No behavior preference inferred from identity, action labels or traits.",
                           "No motion encoder was run; support labels alone establish no style constraint."],
              "dataset_contract": deepcopy(DATASET_CONTRACTS[dataset])}
    facts = {p["key"]: p["value"] for p in profile}
    public["personalized_instruction"] = (
        raw.rstrip() + "\nSource user: " + dataset + ":" + user + ".\n"
        "Verified user facts (context, not inferred preferences): " + json.dumps(facts, ensure_ascii=False, sort_keys=True) + ".\n"
        "Task conditions: " + json.dumps(context, ensure_ascii=False, sort_keys=True) + ".\n"
        "Admissible support inventory: " + json.dumps(public_support, ensure_ascii=False, sort_keys=True) + ".\n"
        "Support labels are not motion features. Do not infer demographics, style or robot constraints from IDs, expertise or action labels. "
        "Execute the stated task using the measured RGB/proprioception supplied by the runner."
    )
    if generated_instruction:
        public["instruction_origin"] = "Benchmark template from the released semantic action; source imperative instruction was absent."
    return V2DHandoff(json.dumps(public, sort_keys=True, ensure_ascii=False, allow_nan=False))

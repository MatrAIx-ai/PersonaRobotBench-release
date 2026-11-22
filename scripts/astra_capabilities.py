"""Versioned planner guidance for existing controls; never changes an action.

The constants document the frozen simulator implementation. Tests compare them
with real controller behavior so this guidance cannot silently expand abilities.
"""
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

CONTROL_CAPABILITIES_VERSION = "existing-controls/1"
CONTROL_CAPABILITIES = {
    "version": CONTROL_CAPABILITIES_VERSION,
    "scope": "Guidance only. No goals, collision margins, native checks, controller actions or physics are changed.",
    "move_base": {
        "pelvis_z_world_m": [0.5, 0.79],
        "pitch_rad": [0.0, 0.4363323129985824],
        "maximum_xy_speed_mps": 0.5,
        "maximum_yaw_speed_radps": 1.0,
        "semantics": "The existing controller silently clamps pelvis_z and pitch to these ranges. "
                     "move_base may report ok after reaching XY even when the requested height or lean was clamped. "
                     "Do not request a lower crouch, greater lean or higher pelvis: it cannot create more reach. "
                     "Use measured_state.commanded_base and base_matrix to check the actual stance. "
                     "speed_mps is a desired path speed, subject to the XY cap; yaw is radians. "
                     "These ranges do not imply every posture/path is collision-free or reachable."
    },
    "pick": {
        "carry_height_m": "Absolute world Z of the object center after lifting, not lift distance or height above the pelvis. "
                          "Choose it from current object/support geometry; null retains the existing carry search.",
        "fixed_base": "true searches at the current actual stance. false/default can select another stance. "
                      "A failed pick can leave an object attached; inspect fresh measured held state before picking again."
    },
    "operate_and_operate_handle": {
        "joint_units": {"revolute": "value radians; speed radians/second", "prismatic": "value metres; speed metres/second"},
        "default_speed": {"revolute": 0.8, "prismatic": 0.15},
        "value": "Absolute joint coordinate, subject to the fixture's configured joint limits; not handle world position.",
        "smoothstep": "Default. Duration=max(1 second, abs(target-current)/speed), rounded down to 30 Hz ticks. "
                      "Speed is nominal, not a peak bound: peak is about 1.5*abs(delta)/executed_duration, "
                      "and motion slows to zero near the endpoint. Regrasping restarts the profile.",
        "linear": "Duration rounded up to whole 30 Hz ticks; constant commanded joint speed is at most requested speed. "
                  "Actual measured motion may lag. Neither profile guarantees the native process criterion.",
        "strokes": "Maximum grasps/regrasps. More strokes cannot repair an unreachable first handle approach.",
        "stance": "Both skills choose an automatic contact stance. A preceding move_base does not lock that stance.",
        "handle_position": "operate_handle uses a CURRENT world-space point on a real collision-cube face, "
                           "within 5 mm, and its outward normal. Refresh after fixture or parent motion; "
                           "do not reuse the authored initial point. Higher reachable panel surfaces can be selected "
                           "only if the same face check and normal controller checks pass."
    },
    "place": {
        "position": "World object-center target; the existing skill adds 5 mm before releasing and settling.",
        "stance": "place can search/move the base; place_fixed_base uses the measured current stance.",
        "orientation": "yaw_options_deg are offsets relative to orientation_wxyz. Use only task-valid orientations. "
                       "A placement failure does not by itself prove the goal was missed after settling; inspect measured state."
    }
}


def load_attempt_policies(path):
    """Immutable startup snapshot: every previously started attempt keeps its policy."""
    if path is None:
        return MappingProxyType({}), None
    raw = Path(path).read_bytes()
    policies = json.loads(raw)
    if (not isinstance(policies, dict)
            or not all(isinstance(key, str) and key and value in ("v1", "v2", "v3", "v4")
                       for key, value in policies.items())):
        raise ValueError("--attempt-policy-map must contain a JSON object mapping attempt IDs to v1/v2/v3/v4")
    return MappingProxyType(policies), hashlib.sha256(raw).hexdigest()


def validate_attempt_policies(work, policies, legacy_ids, default):
    """Refuse a cutover that would change any retained invocation's policy.

    The operator snapshots all started remote attempt IDs into the map after
    draining. This local check independently protects attempts already served
    from this work directory, including failed and in-progress invocations.
    """
    if any(policies.get(attempt, "v1") != "v1" for attempt in legacy_ids):
        raise ValueError("Attempt policy map conflicts with a frozen legacy-v1 attempt")
    for path in Path(work).glob("*/invocation.json"):
        request_path = path.with_name("request.json")
        if not request_path.exists():
            continue
        request = json.loads(request_path.read_text())
        receipt = json.loads(path.read_text())
        attempt = request.get("attempt_id")
        previous = receipt.get("broker_policy_version", "v1")
        selected = policies.get(attempt, "v1" if attempt in legacy_ids else default)
        if not attempt or previous not in ("v1", "v2", "v3", "v4") or selected != previous:
            raise ValueError(f"Attempt {attempt!r} already used {previous}; new selection {selected} would change its policy")
        if previous == "v4" and ("diagnosis_guidance" not in receipt
                or receipt["diagnosis_guidance"] != diagnosis_provenance(request.get("task", {}).get("key"))):
            raise ValueError(f"Attempt {attempt!r} has different diagnosis guidance; refuse changing its version or evidence")


def v3_prompt(request, schema, instructions, hint=None):
    try:
        from .astra_prompt import v2_prompt
    except ImportError:
        from astra_prompt import v2_prompt
    guidance = json.dumps(CONTROL_CAPABILITIES, sort_keys=True, separators=(",", ":"), allow_nan=False)
    prompt, aliases = v2_prompt(request, schema,
                               instructions + "\n\nEXISTING CONTROLLER CAPABILITIES v3:\n" + guidance, hint)
    return prompt.replace("BROKER POLICY v2:", "BROKER POLICY v3:", 1), aliases


# Pinned diagnosis evidence; mixed sources retain their actual outcomes and
# never enter through the same-persona success-hint path.
DIAGNOSIS_GUIDANCE_VERSION = "measured-failure-diagnosis/1"
_DIAGNOSIS_SOURCES = {'pet_feeding_setup': [{'task': 'pet_feeding_setup',
                        'persona': 'A',
                        'seed': 100,
                        'source_commit': 'dcbaee1a00a70c20c0fc8602694a29e5d1f16996',
                        'episode_sha256': 'db5da9fb747178d7f7d5f8fc9ecb67f5929703d094aa866e09740c5e4d400061',
                        'result_sha256': '2bbd9ab417cbab0c055917e4cc4eaaeb28976fde447a9f40e5d6d1da178c2425',
                        'native_goal': False,
                        'execution_faithful': False,
                        'complete_physical_success': False},
                       {'task': 'pet_feeding_setup',
                        'persona': 'A',
                        'seed': 101,
                        'source_commit': 'dcbaee1a00a70c20c0fc8602694a29e5d1f16996',
                        'episode_sha256': '7c359ef9d4e3f565f1d6bd9721c91b854f97aa283dfcf04be9ef900c57bbd1b8',
                        'result_sha256': '0fc9d983b0455c00a7e4beaeb999e3ecda0eff84096c19b0c6a0f695ae0ef46c',
                        'native_goal': False,
                        'execution_faithful': True,
                        'complete_physical_success': False},
                       {'task': 'pet_feeding_setup',
                        'persona': 'A',
                        'seed': 102,
                        'source_commit': 'dcbaee1a00a70c20c0fc8602694a29e5d1f16996',
                        'episode_sha256': '82e3e44e38ea232c8d8e4a0df4e96cf32706b47262fc080ca9e04e2cc2d8031c',
                        'result_sha256': '2deaf4a26340bf0cb82950a8f122d020cd19fda7bcae5b723f277fb949290c88',
                        'native_goal': True,
                        'execution_faithful': False,
                        'complete_physical_success': False}],
 'cabinet_closing': [{'task': 'cabinet_closing',
                      'persona': 'A',
                      'seed': 100,
                      'source_commit': '6b280132aed9939a5a6acf6bd01dcdb1596f0806',
                      'episode_sha256': '0dca0e4fb571a823330a3932c2444df3b68902335b1eaef108aa83908f9efda1',
                      'result_sha256': 'dce142852044dd1b3e218c7bc6d32a96a103c52b57a7f0c523ebfb004493f55a',
                      'native_goal': False,
                      'execution_faithful': False,
                      'complete_physical_success': False},
                     {'task': 'cabinet_closing',
                      'persona': 'A',
                      'seed': 101,
                      'source_commit': '6b280132aed9939a5a6acf6bd01dcdb1596f0806',
                      'episode_sha256': '316c21edb3328739c402a1447d2337c3291003bc91d4aad6e56744eb9298d310',
                      'result_sha256': 'b73ce2c3836b3a78045630a7a3f37c99a6c9506a45d7f389b3cd5f686299fed1',
                      'native_goal': False,
                      'execution_faithful': False,
                      'complete_physical_success': False},
                     {'task': 'cabinet_closing',
                      'persona': 'B',
                      'seed': 100,
                      'source_commit': '6b280132aed9939a5a6acf6bd01dcdb1596f0806',
                      'episode_sha256': 'fb5e734d6d9dc91542157ecb298e3e7e2a87fe9436ac2541581e49c6c96c772b',
                      'result_sha256': '12f38875b34ca6ac6638fa5e345500ab0f0cce337c47d824ca5ca622b21df247',
                      'native_goal': False,
                      'execution_faithful': False,
                      'complete_physical_success': False}]}
_DIAGNOSIS_REPORT_SHA256 = 'd2b516834e17a82cf950dba6241336d75c4f9f66632568c9ce641397fed9f39f'
_DIAGNOSIS_IK_PROBES_SHA256 = 'b3a048c1277c8ddabfac71fa56be190a3e431980cc5a5d918c2bf2e84876b620'

_DIAGNOSIS_DETAILS = {
    "pet_feeding_setup": {
        "basis": "Successful individual pickup phases in failed A102; three instantaneous measured-posture CPU IK probes. No complete faithful Task97 sequence or full-body visual clearance was established.",
        "candidate_preconditions": "Use current measured bowl center and held state. Recorded pickups started with the relevant hand free and a bowl on the floor near center z=0.0325m. If already held or moved, reassess; do not reuse stale absolute coordinates or treat this candidate as guaranteed across seeds/personas.",
        "candidate_stance": {
            "offset_from_current_bowl_center_xy_m": {"food": [0.20, -0.32], "water": [-0.20, -0.32]},
            "yaw_rad": 1.5707963267948966, "pelvis_z_m": 0.5,
            "pitch_rad": 0.4363323129985824, "speed_mps": 0.25,
        },
        "candidate_pick": {"skill": "pick", "fixed_base": True, "speed_mps": 0.12},
        "optional_fields": "Do not force a named grasp_kind or a carry_height_m for this pickup candidate. Recorded normalized actions omitted both. The full response schema requires optional keys, so supply null where required; the existing controller removes null fields and retains its free-orientation fallback. A forced palm_down, forward or top_down failed in these probes. This does not mean arbitrary null grasp candidates succeed.",
        "bounds": "Actual pelvis range is [0.50,0.79]m and pitch [0,0.4363323129985824]rad. Lower/higher requests are clamped. carry_height_m is post-attachment object-center height; changing it cannot fix a pre-attachment stance failure. Check measured held state after any failed skill before another pick.",
        "limits": "A102 completed both pickups but the whole episode was unfaithful: authoritative held drift max0.087342m/p95≈0.032594m during lowering, 90s limit and no_drops=false. A100 carry height0.18m did not fix descent and penetrated the mat. No faithful placement remedy is established. Avoid repeating the same failed stance with unchanged state; different carry/placement choices remain unverified experiments.",
    },
    "cabinet_closing": {
        "basis": "Failed A100/A101/B100 recordings. Partial measured placement and door motion are diagnostic evidence, not a complete or faithful success hint.",
        "placement_observation": "A101 cereal was upright at release21.633s (cosine0.999985), remained upright at22.5s, and tipped by23.1s during the placement macro; A100 also tipped after release. Timing suggests release/retreat interaction, but no contact impulses identify a specific contact. Inspect current cereal upright/position after the entire placement skill, not only macro status or initial release pose.",
        "available_controls_and_limits": "place and place_fixed_base both internally release, retreat and fold before returning; there is no exposed skip-retreat or mid-macro intervention. Both approach modes have tipped cereal. Existing grasp hand/kind, placement orientation/approach and fixed-base stance are selectable, but no replacement grasp or retreat solution has been validated. Do not invent a new action or assume those alternatives solve it. Pelvis requests above0.79m are clamped; rear-search override is only for83/84.",
        "observed_A_door_action": {"skill": "operate", "fixture": "cabinet_door", "value": 0,
            "speed": 0.25, "tolerance": 0.01, "strokes": 3, "profile": "smoothstep"},
        "door_limitations": "A101 default operate reached measured door0 at56.8667s, then the planner reopened it. Default handle reach is therefore possible in some states. This closure had waist tracking p95≈0.314rad and was not faithful. The observed A action is not a B speed recipe: obey the current persona's native speed criterion and measured tracking. Do not reopen an already closed door solely because a previous approach failed; use fresh state and actual remaining cereal goal.",
        "handle_validity": "An explicit handle must lie on a current collision-cube face within5mm with outward normal. A100 point[-0.57,-0.48,1.225] validated but hand stopped78mm short; [-0.53,-0.48,1.225] was not on the initial door face. A raised B handle moved partly then timed out; it is not a verified solution. Refresh face coordinates after door motion. Finish only through actual measured stable cereal/door checks; no diagnostic example overrides native validity or faithful execution.",
    },
    "curtain_positioning": {
        "basis": "Mixed-persona partial-operation evidence. A101 was goal=false but faithful=true; C100 was goal=true and faithful=true. The proposed A/B combinations were not physically executed and are not success hints or guaranteed passes.",
        "native_targets_m": {"A": {"left": -0.85, "right": 0.85}, "B": {"left": -0.85, "right": 0}, "C": {"left": 0, "right": 0}},
        "contact_formulas": "Use CURRENT measured prismatic q in metres, not desired endpoint. Left lower panel contact=[q_left-0.58,-0.031,0.90]; right lower panel=[q_right+0.58,-0.031,0.90]; right silver handle=[q_right+0.40,-0.0635,1.02]. Outward normal=[0,-1,0]. Refresh on each external action after partial motion. Three static face probes validate initial/end surface membership only, not reach or full-body clearance.",
        "B_candidate": "First operate_handle(left,value=-0.85,left lower-panel contact,speed=0.12,profile=linear,strokes=6), then operate_handle(right,value=0,right silver-handle contact,speed=0.04,profile=smoothstep,strokes=1), then finish_if_success. Evaluate formulas numerically from current joints and use only existing schema fields. Inspect each actual result and held state; failure does not establish the batch goal.",
        "recorded_phase_limits": "A101 left opened -0.20 to -0.85 faithfully in33.133s, with two regrasps. C100 right closed to0 faithfully in21.067s. Their sum54.2s indicates possible budget headroom, not predicted execution time: starting arm/base states differed, and transfer/transit is untested. Do not transfer C's left endpoint0 to A/B, which require-0.85. Speeds here are metres/second; no native persona speed criterion applies.",
        "A_candidate_limits": "The same left operation followed by right lower-panel operate_handle(value=0.85,speed=0.12,profile=linear,strokes=6) matches A101's progressing portion. Right only reached0.714417 before timeout; its final segment is unverified. A101 first wasted20.333s on unsuccessful left approaches. Skipping those may leave more time, but no full A success is proven. Repeating narrow silver-handle grasps or raising the panel contact has previously failed or spent the time budget; the recorded lower-panel evidence is stronger, not universally reachable.",
    },
}

_DIAGNOSIS_SOURCES["curtain_positioning"] = [{'task': 'curtain_positioning',
  'persona': 'A',
  'seed': 101,
  'source_commit': '6b280132aed9939a5a6acf6bd01dcdb1596f0806',
  'episode_sha256': 'a2df6e60102433830338463d516dd9cc8a124660e3d7bcc80344756323e7f191',
  'result_sha256': '9a83a558796afb666464f585d36e9d63bca778a4d359a18c18e528038616639a',
  'native_goal': False,
  'execution_faithful': True,
  'complete_physical_success': False},
 {'task': 'curtain_positioning',
  'persona': 'C',
  'seed': 100,
  'source_commit': '6b280132aed9939a5a6acf6bd01dcdb1596f0806',
  'episode_sha256': '01aebfbefa1d3260953715be485ece7555e7a9da580190191aecbc287d16512b',
  'result_sha256': '8e271344cdcf55b2db6e1b92925086c49cd8d77c1ff2b6171d733217b073256a',
  'native_goal': True,
  'execution_faithful': True,
  'complete_physical_success': True}]
_DIAGNOSIS_EXTRA = {"curtain_positioning": {'evidence_kind': 'mixed_persona_partial_operations_not_verified_combination',
 'report_sha256': 'e87959bfc493b8cd0cc455745e36ec38fc79b9512e8bba99e530a4977d3558bb',
 'face_probes_sha256': '33755b5647ad6cc3d1728c69ca39194e71e41252ec33928e853407742a1cb1c5',
 'input_manifest_sha256': '46110bf54f669e2a3354af711a0b5e27eb8c02c4cd62264cfde7baaa3ba707b1'}}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


# Snapshot once when imported. A running broker cannot pick up later file edits
# as a different diagnosis midway through an attempt, unlike live review exclusions.
_DIAGNOSIS_SOURCE_PINS = MappingProxyType({key: _canonical(value) for key, value in _DIAGNOSIS_SOURCES.items()})
_DIAGNOSIS_PAYLOADS = MappingProxyType({key: _canonical({
    "version": DIAGNOSIS_GUIDANCE_VERSION, "task": key,
    "evidence_kind": "failed_episode_diagnosis_not_success_hint",
    "sources": _DIAGNOSIS_SOURCES[key], "report_sha256": _DIAGNOSIS_REPORT_SHA256,
    "ik_probes_sha256": _DIAGNOSIS_IK_PROBES_SHA256 if key == "pet_feeding_setup" else None,
    "guidance": details, **_DIAGNOSIS_EXTRA.get(key, {}),
}) for key, details in _DIAGNOSIS_DETAILS.items()})


def validate_diagnosis_sources(task, sources):
    """Only the exact reviewed task/identity/hash/outcome tuples are admissible."""
    if task not in _DIAGNOSIS_SOURCE_PINS or _canonical(sources) != _DIAGNOSIS_SOURCE_PINS[task]:
        raise ValueError("Diagnosis evidence does not match the pinned task, identities, hashes and failed outcomes")


def diagnosis_guidance(task):
    raw = _DIAGNOSIS_PAYLOADS.get(task)
    if raw is None:
        return None
    if len(raw.encode()) > 4096:
        raise ValueError("Diagnosis guidance exceeds its 4096-byte bound")
    payload = json.loads(raw)
    validate_diagnosis_sources(task, payload["sources"])
    return {"payload": payload, "sha256": hashlib.sha256(raw.encode()).hexdigest()}


def diagnosis_provenance(task):
    diagnosis = diagnosis_guidance(task)
    if diagnosis is None:
        return None
    payload = diagnosis["payload"]
    return {"version": payload["version"], "sha256": diagnosis["sha256"],
            **{key: payload[key] for key in ("task", "sources", "report_sha256", "ik_probes_sha256", "evidence_kind",
                                            "face_probes_sha256", "input_manifest_sha256") if key in payload}}


def v4_prompt(request, schema, instructions, hint=None):
    """Add bounded failed-episode diagnosis; keep earlier builders unchanged."""
    prompt, aliases = v3_prompt(request, schema, instructions, hint)
    prompt = prompt.replace("BROKER POLICY v3:", "BROKER POLICY v4:", 1)
    guidance = diagnosis_guidance(request.get("task", {}).get("key"))
    if guidance is not None:
        prompt += "\n\nMEASURED FAILURE DIAGNOSIS (NOT A SUCCESS HINT):\n" + _canonical(guidance["payload"])
    return prompt, aliases

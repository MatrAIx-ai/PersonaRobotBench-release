"""Strict read-only gate for a future main-reviewed clip464 supplement.

An assessor result is never final acceptance. This module requires a separate
case/supplemental_physical_acceptance.private.json with schema
``b07_reviewed_supplemental_physical_acceptance.v1``, id464,
reviewer_accepts=true, reviewer_role="main", nonempty reviewer and timezone-aware
reviewed_at_utc, original_episode_sha256, original_trace_sha256, assessment_path
and assessment_sha256, assessor_path and assessor_sha256,
qualification_directory and qualification_process_sha256. The latter pins the
comparison code dynamically imported by the assessor. Paths must be absolute.

No receipt is created and no original score is changed. Explicit input and
projected joint loads are never represented as isolated actual motor torque.
"""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys


RECEIPT_SCHEMA = 'b07_reviewed_supplemental_physical_acceptance.v1'
ASSESSMENT_SCHEMA = 'b07_laptop_bounded_native_qualification_assessment.v1'
REQUIRED_GATES = {
    'both_full_reproductions_and_native_journals_valid',
    'original_complete_medium_input_image_prompt_action_and_raw_cli_bindings_valid',
    'source_dependencies_equal', 'source_driver_equal',
    'frozen_contract_equal_except_clip_id', 'composed_physical_assets_equal',
    'runtime_backend_binaries_calibration_and_43_drive_parameters_equal',
    'initialization_all_twelve_arrays_equal', 'entire_clock_equal',
    'positive_raw_physical_checks_all_true',
    'positive_reference_geometry_no_pairs_over_threshold',
    'positive_reference_threshold_unchanged',
    'positive_all43_measured_speed_within_native_caps',
    'negative_validated_sat_exceeds_same_frozen_threshold',
    'only_known_missing_requirements',
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, 'Duplicate JSON key: '+key)
        result[key] = value
    return result


def _read(path):
    def reject_constant(value):
        raise ValueError('Nonfinite JSON number: '+value)
    try:
        return json.loads(Path(path).read_text(), object_pairs_hook=_pairs,
                          parse_constant=reject_constant)
    except OSError as error:
        raise ValueError('Required review/evidence file unavailable: '+str(path)) from error


def _sha(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError('Required hash-bound file unavailable: '+str(path)) from error


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(',', ':'))


def _digest(value, label):
    _require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None,
             label+' must be a lowercase SHA256')
    return value


def _absolute_path(value, label):
    _require(isinstance(value, str) and Path(value).is_absolute(),
             label+' must be an absolute path')
    try:
        return Path(value).resolve(strict=True)
    except OSError as error:
        raise ValueError(label+' does not exist') from error


def _recompute_assessment(project_root, qualification, assessor):
    """Import only the specifically reviewed assessor, not a receipt-selected API."""
    name = 'b07_reviewed_native_assessor_'+_sha(assessor)
    spec = importlib.util.spec_from_file_location(name, assessor)
    module = importlib.util.module_from_spec(spec)
    previous = list(sys.path)
    try:
        sys.path.insert(0, str(project_root/'scripts'))
        sys.path.insert(0, str(project_root))
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module.assess(project_root, qualification)
    finally:
        sys.path[:] = previous
        sys.modules.pop(name, None)


def verify_reviewed_physical_acceptance(case, episode_root, project_root):
    """Return a public-safe evidence summary, or raise ValueError; no writes.

    Arguments are Path-like: the clip464 report case, original measured episode
    directory, and project root. Call only when considering a reviewed
    supplement. A missing receipt is rejection, not permission to use PASS.
    """
    try:
        case, episode_root, root = [Path(p).resolve(strict=True)
                                   for p in (case, episode_root, project_root)]
    except OSError as error:
        raise ValueError('Original case, episode and project root must exist') from error
    expected_case = root/'handoff/b07_20261108/reports/remaining_native_batch_20261109_02/clip_464'
    expected_episode = root/'outputs/v2d_tasks/clip_464/review_native_family_candidate_20261109_01_execute'
    _require(case == expected_case.resolve(), 'Only the original clip464 qualification case is supported')
    _require(episode_root == expected_episode.resolve(), 'Another original episode cannot receive this supplement')
    receipt_path = case/'supplemental_physical_acceptance.private.json'
    receipt = _read(receipt_path)
    _require(isinstance(receipt, dict) and receipt.get('schema') == RECEIPT_SCHEMA,
             'A final main-review receipt with the exact schema is required')
    _require(type(receipt.get('id')) is int and receipt['id'] == 464,
             'The review receipt must belong to clip464')
    _require(receipt.get('reviewer_accepts') is True and receipt.get('reviewer_role') == 'main'
             and isinstance(receipt.get('reviewer'), str) and bool(receipt['reviewer'].strip()),
             'Final affirmative main-review acceptance is required')
    try:
        when = datetime.fromisoformat(receipt['reviewed_at_utc'].replace('Z', '+00:00'))
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError('Final main-review timestamp is required') from error
    _require(when.tzinfo is not None and when.utcoffset() is not None,
             'Final main-review timestamp must include its timezone')
    qualification = _absolute_path(receipt.get('qualification_directory'), 'Qualification directory')
    _require(qualification == (case/'native_qualification').resolve(),
             'Qualification directory belongs to another case')
    assessor = _absolute_path(receipt.get('assessor_path'), 'Assessor path')
    _require(assessor == (root/'scripts/assess_b07_laptop_native_qualification.py').resolve(),
             'Only the existing reviewed native qualification assessor may execute')
    assessment_path = _absolute_path(receipt.get('assessment_path'), 'Assessment path')
    _require(assessment_path.is_relative_to(qualification),
             'Assessment must be retained inside the qualified pair directory')
    for key, path in [('assessment_sha256', assessment_path), ('assessor_sha256', assessor),
                      ('qualification_process_sha256', qualification/'run_qualification.py')]:
        _require(_digest(receipt.get(key), key) == _sha(path),
                 'Main-review evidence fingerprint differs: '+key)
    episode_path, trace_path = episode_root/'episode.json', episode_root/'measured_state.npz'
    episode = _read(episode_path)
    episode_sha, trace_sha = _sha(episode_path), _sha(trace_path)
    _require(type(episode.get('id')) is int and episode['id'] == 464
             and episode.get('status') == 'MEASURED_POLICY_EPISODE',
             'A completed original clip464 model episode is required')
    _require(_digest(receipt.get('original_episode_sha256'), 'Original episode') == episode_sha
             and _digest(receipt.get('original_trace_sha256'), 'Original trace') == trace_sha
             and episode.get('trace_sha256') == trace_sha,
             'Final review belongs to different original episode/trace bytes')
    checks = episode.get('physical_checks')
    _require(episode.get('physical_quality') == 'NOT_EVALUATED'
             and isinstance(checks, dict) and bool(checks) and all(v is True for v in checks.values()),
             'Only incomplete original physical acceptance with all raw checks true may be supplemented')
    _require(episode.get('original_motion_modified') is False
             and episode.get('source_replay') is False and episode.get('source_scene_unchanged') is True,
             'Original source motion/scene must remain unchanged')
    score_path, contract_path = episode_root/'task_checker.private.json', episode_root/'frozen_contract.json'
    score, contract, world = _read(score_path), _read(contract_path), _read(case/'world_geometry.json')
    _require(score.get('physical_quality') == 'NOT_EVALUATED'
             and _canonical(score.get('physical_checks')) == _canonical(checks)
             and score.get('original_motion_modified') is False and score.get('source_replay') is False,
             'Original frozen checker result differs or has already been rewritten')
    _require(hashlib.sha256(_canonical(contract).encode()).hexdigest() == episode.get('contract_sha256')
             and contract.get('loaded_penetration_m') == .002,
             'Frozen contract or original2mm threshold differs')
    _require(world.get('trace_sha256') == trace_sha
             and world.get('scene_sha256') == episode.get('asset_scene_sha256')
             and world.get('frame_count') == 18768 and world.get('scope') == 'ALL_RECORDED_FRAMES'
             and world.get('pairs_above_tolerance') == []
             and world.get('unsupported_colliders') == [] and world.get('unmodeled_collision_groups') == []
             and world.get('reference_penetration_tolerance_m') == contract['loaded_penetration_m'],
             'Complete unchanged-threshold original world audit without flags is required')
    state = _read(qualification/'process_status.json')
    _require(state.get('status') == 'NATIVE_REPRODUCTION_PAIR_COMPLETE'
             and state.get('completed_ids') == [464, 459],
             'Both finite engineering reproductions must finish before final review')
    assessment = _read(assessment_path)
    tracked = [receipt_path, episode_path, trace_path, score_path, contract_path,
               case/'world_geometry.json', assessment_path, assessor, qualification/'run_qualification.py']
    before = {str(path): _sha(path) for path in tracked}
    recomputed = _recompute_assessment(root, qualification, assessor)
    _require(_canonical(recomputed) == _canonical(assessment),
             'Stored complete assessment JSON does not exactly match actual assessor recomputation')
    _require(assessment.get('schema') == ASSESSMENT_SCHEMA and type(assessment.get('id')) is int
             and assessment['id'] == 464 and assessment.get('status') == 'QUALIFIED_FOR_SUPPLEMENTAL_PHYSICAL_REVIEW'
             and assessment.get('proposed_supplemental_physical_quality') == 'PASS',
             'Actual qualification does not propose this narrowly scoped supplement')
    gates = assessment.get('gates')
    _require(isinstance(gates, dict) and REQUIRED_GATES.issubset(gates)
             and all(value is True for value in gates.values()),
             'Every required and additional qualification gate must be exactly true')
    _require(assessment.get('raw_frozen_physical_quality') == 'NOT_EVALUATED'
             and assessment.get('original_score_and_source_arrays_modified') is False
             and assessment.get('frozen_thresholds_modified') is False
             and assessment.get('final_acceptance_requires_main_reviewer') is True
             and assessment.get('delivery_complete') is False,
             'Assessment may not overwrite raw scoring or self-approve delivery')
    _require(type(assessment.get('new_model_calls')) is int and assessment['new_model_calls'] == 0
             and type(assessment.get('engineering_physics_frames')) is int
             and assessment['engineering_physics_frames'] == 37536,
             'Exactly the two zero-inference18768-frame engineering controls are required')
    original_episode_hashes, original_trace_hashes = assessment.get('source_episode_sha256'), assessment.get('source_trace_sha256')
    _require(isinstance(original_episode_hashes, list) and len(original_episode_hashes) == 2
             and isinstance(original_trace_hashes, list) and len(original_trace_hashes) == 2
             and original_episode_hashes[0] == episode_sha
             and original_trace_hashes[0] == trace_sha
             and assessment.get('assessor_sha256') == receipt['assessor_sha256'],
             'Assessment source or assessor fingerprint differs from final review')
    _require(before == {str(path): _sha(path) for path in tracked},
             'Review/evidence changed while the read-only qualification was recomputed')
    return dict(scope='Main-reviewed clip464 supplemental bounded-native physical assessment;raw original NOT_EVALUATED preserved.',
        effort_scope='Calibrated native force bounds and zero explicit bypass input;not isolated task motor torque or hardware acceptance.',
        geometry_scope='All-recorded-frame same-SDK reference geometry and matched negative control;not live hull-cache recovery.',
        review_receipt_path=str(receipt_path), review_receipt_sha256=before[str(receipt_path)],
        original_episode_path=str(episode_path), original_episode_sha256=episode_sha,
        original_trace_path=str(trace_path), original_trace_sha256=trace_sha,
        assessment_path=str(assessment_path), assessment_sha256=receipt['assessment_sha256'],
        assessor_path=str(assessor), assessor_sha256=receipt['assessor_sha256'],
        qualification_directory=str(qualification), qualification_process_sha256=receipt['qualification_process_sha256'],
        engineering_physics_frames=37536)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'episode-root', 'project-root'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(verify_reviewed_physical_acceptance(args.case, args.episode_root, args.project_root),
                     indent=2, allow_nan=False))

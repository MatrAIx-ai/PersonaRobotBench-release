"""Prospective source-only single-feature selection, preserving diagnostic v1.

This script reads source calibration reports and prior configuration only. It
never reads robot traces, candidate scores, control results or query motions.
"""
import copy
from datetime import datetime, timezone

from freeze_sign_history_amplitude import ROOT, freeze, read, sha
from sign_history_amplitude_calibration import admission, source_only_single_feature


def main():
    previous = ROOT / 'configs/persona/sign_history_amplitude_v1/clip214.json'
    criterion = copy.deepcopy(read(previous))
    studies = [read(ROOT / record['path']) for record in criterion['calibration']['studies']]
    cases = [next(case for case in study['cases'] if case['clip_id'] == 214) for study in studies]
    gates = criterion['calibration']['gates']
    feature = source_only_single_feature(cases, gates)
    selected = admission(cases, [feature], gates)
    assert feature == 'active_frontal_path' and selected['eligible']
    criterion['schema'] = 'sign_history_amplitude.v2'
    criterion['constraints'] = [rule for rule in criterion['constraints'] if rule['feature'] == feature]
    criterion['source_admission'] = selected
    criterion['calibration']['selection'] = ('Select one amplitude feature passing complete-rule gates in both source cohorts; '
        'maximize worst-cohort same-user coverage, then worst-cohort wrong-user rejection, then lexical feature name. '
        'Use the unchanged expanded-source interval. No robot output or query data is read.')
    criterion['previous_diagnostic_version'] = dict(path=str(previous.relative_to(ROOT)), sha256=sha(previous),
        reason='The two-feature conjunction fails source coverage; v1 remains frozen and unqualified. Single-feature selection is solely from source histories before native outputs were observed.')
    path = ROOT / 'configs/persona/sign_history_amplitude_v2/clip214.json'
    freeze(path, criterion)
    contract = read(ROOT / criterion['source_task_contract']['path'])
    contract['source_persona_candidate'] = dict(schema=criterion['schema'], explicit_opt_in=True,
        criterion_path=str(path.relative_to(ROOT)), criterion_sha256=sha(path), criterion=criterion)
    target = ROOT / 'configs/tasks/persona_candidates/autsl_heavy_humanoid_v1_clip214_history_amplitude_v2.json'
    freeze(target, contract)
    report = ROOT / 'reports/v2d_sign_development_20261113/history_amplitude_v2_freeze.json'
    if not report.exists():
        freeze(report, dict(schema=criterion['schema'], created_at_utc=datetime.now(timezone.utc).isoformat(),
            source_only=True, robot_outputs_read_for_selection=False, source_motion_modified=False,
            criterion_path=str(path.relative_to(ROOT)), criterion_sha256=sha(path),
            contract_path=str(target.relative_to(ROOT)), contract_sha256=sha(target),
            source_admission=selected, selected_feature=feature,
            prospective_control_reuse='May measure v2 on the already planned auxiliary214 controls because task, geometry and authored motions are unchanged and v2 was frozen before any control result was observed. The controls carry their actual v1 contract hashes; no artifact rewriting.',
            primary_persona_scores_enabled=0, original_rules_replaced=0))
    print(read(report))


if __name__ == '__main__':
    main()

"""Task interface and persona criteria for B11 clips 113 (peel potato) and 685 (cut nails), before any G1 episode.

Writes outputs/v2d_tasks/clip_<id>/interface01/{task_interface.json,persona/criteria.private.json,row.json}.
Nothing here runs a model. Physical quality is NOT_RUN_ON_G1 until a Unitree G1 scene exists: the earlier
component scenes (wrist-mounted blade for 113, joint-driven clipper for 685) are authored proxies, not a G1.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/v2d_tasks'
P = OUT/'_persona'


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=2, ensure_ascii=False))


G1 = 'Complete Unitree G1 (29 DOF) with two hands and the task tool/object, grasp and contact in the scene'
SPEC = {
    685: dict(task='Trim the exposed free edge of a fingernail with a nail clipper held by the G1, without damaging the surrounding tissue.',
              legacy='scripts/components_hands_run.py --number 685 (joint-driven clipper + breakable nail coupon; no G1)',
              task_checks=['retained nail length within trim target', 'free edge removed by fracture of the nail coupon, not deleted', 'tissue-patch damage below limit', 'clipper held by G1 hand through contact'],
              needs=['G1 scene with nail-clipper asset and a finger/nail target the G1 hand can reach', 'hand-tool grasp and squeeze controller', 'G1 nail scene controls (correct scripted execution passes, wrong ones fail)']),
    113: dict(task='Peel the skin from a potato with a peeler or knife held by the G1, removing skin strips without cutting deep into the flesh.',
              legacy='scripts/components_food_run.py --clip 113 (wrist-mounted blade, fixed core clamp; no G1)',
              task_checks=['skin removed fraction', 'flesh loss below limit', 'tool held by G1 hand through contact', 'potato stays in the work area'],
              needs=['G1 scene with potato, peeler/knife asset and support', 'two-hand hold (potato) and tool grasp controller', 'G1 peel scene controls']),
}


def main():
    idx = {r['number']: r for r in read(ROOT/'motion_player/index.json')['samples']}
    feats, valid = read(P/'source_features.json'), read(P/'validity.json')
    for clip, s in SPEC.items():
        r = idx[clip]; folder = OUT/f'clip_{clip}/interface01'
        binding = dict(source_dataset=r['dataset'], query_id=r['sample_id'], user_id=r['user_id'])
        crit = dict(schema='v2d_persona_criteria.v2', binding=binding, features_sha256=sha(P/'source_features.json'), validity_sha256=sha(P/'validity.json'), constraints=[], skipped=[],
                    scope='Consistency with independent same-user support; not proof of identity-specific style.')
        if r['dataset'] == 'ntu120':
            rows = [x for x in feats['rows'] if x['dataset'] == 'ntu120' and x['action'] == r['action']]
            others = [x for x in rows if x['user_id'] != r['user_id']]
            act = lambda x: x['right'] if x['right']['frontal_path'] >= x['left']['frontal_path'] else x['left']
            gate = valid['datasets']['ntu120_active_wrist']
            for f in ('lateral_range', 'frontal_path', 'vertical_range'):
                g = gate[f][r['user_id']]
                if g['admitted']:
                    base = float(np.median([act(x)[f] for x in others]))
                    crit['constraints'].append(dict(feature=f, kind='ratio_to_other_users_median', baseline=base, n_other_users=len(others), accepted_ratio_interval=g['interval'], support_n=g['n'], coverage=g['coverage'], rejection=g['rejection'],
                                                    status='DEFINED_NOT_CALIBRATED', calibration_needed='run the correct scripted G1 execution to confirm this scene can reach a comparable amplitude (as the headphone runner does) before it may score'))
                else:
                    crit['skipped'].append(dict(feature=f, reason=g['reason']))
            crit['status'] = 'CRITERIA_DEFINED_UNVERIFIED_ON_G1' if crit['constraints'] else 'NOT_EVALUATED'
            crit['baseline_recordings'] = [x['sample_id'] for x in others]
            missing = [] if crit['constraints'] else ['no admissible criterion']
        else:
            n = sum(1 for x in feats['rows'] if x['dataset'] == 'actionsense')
            crit['status'] = 'NOT_VALIDATED'
            crit['reason'] = f'source_features.json has {n} ActionSense rows; no user profile can be built or gated'
            missing = ['hand/wrist features of S00 and of other ActionSense subjects doing the same action, extracted with the NTU extractor or an equivalent',
                       'at least 2 other subjects for the baseline median, and >= 6 comparable S00 recordings over >= 3 other actions for the user gate (validity gates MIN_SUPPORT=6, MIN_COVERAGE=0.6, MIN_REJECTION=0.4)',
                       'local data present: data/pilot/actionsense/S00_split2_label020 (xsens + mp4) only']
        write(folder/'persona/criteria.private.json', crit)
        write(folder/'task_interface.json', dict(clip_id=clip, dataset=r['dataset'], source_user_id=r['user_id'], sample_id=r['sample_id'], semantic_action=r['action'], target_embodiment=G1,
            current_embodiment='NONE: earlier authored proxy, not a G1', task=s['task'], task_checks=s['task_checks'], legacy_runner=s['legacy'],
            model=dict(name='gpt-6-astra', effort='medium', seed='unseeded'),
            commands=dict(prepare=f'python scripts/v2d_g1_prep_113_685.py', execute='NOT_AVAILABLE: G1 runner not written yet'),
            artifacts=dict(criteria=str((folder/'persona/criteria.private.json').relative_to(ROOT))), missing_components=s['needs']+missing))
        write(folder/'row.json', dict(clip_id=clip, dataset=r['dataset'], interface_status='PARTIAL_NO_G1_RUNNER', environment_status='NOT_G1', astra_status='NOT_RUN_ON_G1', task_success='NOT_RUN_ON_G1', physical_quality='NOT_RUN_ON_G1',
            source_persona_success=crit['status'], criteria_path=str((folder/'persona/criteria.private.json').relative_to(ROOT)), remaining_issue='; '.join(s['needs']+missing), review_pending=True, utc=datetime.now(timezone.utc).isoformat()))
        print(clip, crit['status'], [c['feature'] for c in crit['constraints']])


if __name__ == '__main__':
    main()

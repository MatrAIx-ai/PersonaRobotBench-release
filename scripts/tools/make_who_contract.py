"""Write the WHO base contract (query 328, calibration 329; both B04) from the CANDY index-twist contract as template.

ASL-LEX codes WHO as one-handed at the chin with contact and a repeated finger flexion (an L hand). In both released
examples the thumb is hidden behind the hand, so the contract scores the measurable part: handshape 1, the index tip at
the chin, the index hooking and straightening repeatedly while its tip stays there. 328 and 329 calibrate each other's
contracts (no other WHO clip is released). The 329 contract is derived with scripts/build_wlasl_yes_clip_contract.py.
Run from the worktree root: python -I scripts/tools/make_who_contract.py   (refuses to overwrite)
"""
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'scripts'))
from build_wlasl_yes_clip_contract import identity, sample, support  # noqa: E402

ASL_LEX = ROOT / 'outputs/wlasl_team/sources/asllex/signdata.csv'
ASL_LEX_SHA = '080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3'
FIELDS = ['Code', 'Handshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'FlexionChange.2.0', 'ThumbPosition.2.0', 'SignType.2.0',
          'MajorLocation.2.0', 'MinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0', 'UlnarRotation.2.0']
CONTROLS = ('positive', 'no_action', 'static_touch', 'single_bend', 'bend_without_contact', 'wrong_handshape_h', 'wrong_location',
            'wrong_motion_twist')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'who')
    template = json.loads((ROOT / 'configs/tasks/wlasl_candy1_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 328)), identity(*sample(manifest, 329))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'who' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'who', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('One-handed, Head/Chin with contact, FlexionChange 1, repeated: the index bends repeatedly at the chin. ASL-LEX codes '
                      'an L hand (thumb open); the thumb is hidden in both released examples, so only the index and the closed fingers are scored.')
    out = ROOT / 'configs/tasks/wlasl_who_humanoid_v1.json'
    c = {
        'version': 'wlasl_who_humanoid_v1',
        'family': 'contact_motion',
        'form': 'who',
        'scope': ('Scoped WHO components on the welded G1 torso and right arm with the mounted Sharpa hand: handshape 1 with the index '
                  'tip on the chin, the index hooking and straightening repeatedly while the tip stays there, with a stable end. Not '
                  'complete ASL recognition, the thumb position, nonmanual production (the questioning face) or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('WHO is one-handed, made with the dominant right hand. Handshape 1: the index finger extended, the '
                                         'other fingers closed. The index fingertip rests on the chin just below the lower lip, pointing '
                                         'up, and the index hooks and straightens repeatedly while its tip stays at the chin. In the '
                                         'independent same-gloss example the index tip rests under the lower lip and the index hooks and '
                                         'straightens twice.'),
                                'sources': [asl_lex, {'id': 'calibration_329_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 329,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (a B04 query of its own). Not the held-out query.'}]},
        'calibration': {'clip_id': 329, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/who_v1_clip328_calibration.json',
                        'interpretation': ('Site, contact point, handshape and the repeated index bend from the source frames of the '
                                           'calibration example, checked against its retarget where usable; robot-geometry thresholds as '
                                           'in the earlier contact contracts.')},
        'criteria': {'handshape': '1', 'index_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'contact_site': 'chin', 'contact_point': 'index_tip', 'local_movement': 'finger_flexion_in_place', 'flexion_finger': 'index',
                     'hand_still_max_m': .03, 'flexion_span_min_rad': .8, 'flexion_reversals_min': 2, 'flexion_reversal_min_rad': .15,
                     'flexion_run_min_s': .3, 'contact_normal_band_m': [-.006, .012], 'contact_lateral_max_m': .025, 'contact_min_s': .05,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'wrong_location_site': 'forehead',
        'threshold_provenance': {
            'handshape': ('ASL-LEX l: selected index FullyOpen, thumb Open. The thumb is hidden in both examples, so the contract scores '
                          'handshape 1 (index at most 0.35 rad bent; middle, ring and little at least 1.05 rad) and leaves the thumb free.'),
            'contact': ('ASL-LEX Head/Chin with contact. Both examples rest the index tip under the lower lip; on the G1 the chin site (the '
                        'lower rim of the face ring, 5.8 mm from the visible mesh), with the contact bands of the earlier contact contracts.'),
            'flexion': ('ASL-LEX FlexionChange 1, RepeatedMovement 1. The index hooks and straightens while the tip stays at the chin: four '
                        'reversals in 328, two in 329, so two reversals are required, each counted after 0.15 rad of return. The bend is '
                        'the sum of the knuckle and middle-joint angles; 0.8 rad is about half of the fold skill at target half (1.5 rad) '
                        'and more than twice the extension bound, so a straight index cannot pass. The hand must stay (palm centre within 3 cm '
                        'of its place at the first contact) with the other fingers closed for at least 0.3 s: on this hand the fold bends '
                        'the knuckle as well and carries the tip up to 12 cm from the chin, returning it at each straightening, so the '
                        'tip itself is not required to stay.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured rigid-body '
                               'poses only. It requires handshape 1 with the index tip touching the chin at least once, and within one run '
                               'in which the hand stays still and the other fingers stay closed, the index must bend and '
                               'straighten repeatedly (the bend spanning flexion_span_min_rad with at least flexion_reversals_min reversals). '
                               'The hand must not sink into the body and the episode must end with a stable hand. The pelvis is welded. '
                               'Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of both released WHO clips (328, 329), which calibrate each other\'s '
                            'contracts; no other WHO clip exists in the release. Thresholds come from ASL-LEX, earlier contracts, the fold '
                            'skill and the G1 body; no query frame was measured for a threshold.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

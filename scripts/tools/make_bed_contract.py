"""Write the BED one-handed base contract (query 387, calibration 388) from the MOTHER template.

The B14 BED clips use two citation forms within one released variation: one-handed (387, 388;
palm on the cheek, ASL-LEX bed) and two-handed (386, 389; palms together beside the head,
ASL-LEX bed_2). 387 and 388 calibrate each other's contracts; both are signer 4.
Run from the worktree root: python -I scripts/tools/make_bed_contract.py
Refuses to overwrite the contract.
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
FIELDS = ['Code', 'Handshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'Spread.2.0', 'ThumbPosition.2.0', 'SignType.2.0',
          'MajorLocation.2.0', 'MinorLocation.2.0', 'SecondMinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0']
CONTROLS = ('positive', 'no_action', 'static_near_site', 'single_contact', 'wrong_handshape_5', 'wrong_handshape_s', 'wrong_location',
            'wrong_contact_point', 'wrong_orientation')
PASSING = ('positive', 'single_contact')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'bed')
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 387)), identity(*sample(manifest, 388))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'bed' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'bed', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Handshape open B, one-handedness, location on the side of the head with contact. The straight movement is the '
                      'approach to the head; the head tilt is a nonmanual component and is not evaluated.')
    out = ROOT / 'configs/tasks/wlasl_bed_humanoid_v1.json'
    c = {
        'version': 'wlasl_bed_humanoid_v1',
        'family': 'site_contact',
        'form': 'bed',
        'scope': ('Scoped BED (one-handed form) components on the welded G1 torso and right arm with the mounted Sharpa hand: '
                  'handshape B with the palm laid on the dominant side of the head, palm toward the head, with a stable end. Not '
                  'complete ASL recognition, the head tilt or other nonmanual production, or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('BED (one-handed form) is made with the dominant right hand. Handshape B: the four fingers '
                                         'extended and together, the thumb alongside. The palm is laid against the side of the face, '
                                         'in front of and below the ear, with the fingers pointing up, as if resting the head on a '
                                         'pillow; one contact. In the independent same-gloss example the palm rests on the right '
                                         'cheek with the fingers pointing up while the head tilts onto the hand.'),
                                'sources': [asl_lex, {'id': 'calibration_388_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 388,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': 388, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/bed_v1_clip387_calibration.json', 'palm_reading_key': 'palm_toward_head',
                        'interpretation': ('Handshape, palm direction, site, contact point and contact count from the source frames of '
                                           'the calibration example, checked against its retarget where that is usable; robot-geometry '
                                           'thresholds as in the earlier contact contracts. The two one-handed examples share signer 4.')},
        'criteria': {'handshape': 'B', 'finger_extension_max_rad': .35, 'finger_together_max_rad': .15,
                     'contact_site': 'ear_right', 'contact_point': 'palm', 'palm_axis': [0., 1., 0.], 'palm_axis_min': .5,
                     'contact_normal_band_m': [-.006, .012], 'contact_lateral_max_m': .025, 'contact_min_s': .05,
                     'release_min_m': .02, 'min_contacts': 1,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'wrong_location_site': 'chest',
        'control_placement': {'location': 'beside_head_right', 'orientation': 'palm_contralateral', 'wrong_orientation': 'palm_forward',
                              'wrong_location_placement': {'location': 'neutral_space_chest_height',
                                                           'orientation': 'fingers_up_left_palm_toward_body'}},
        'threshold_provenance': {
            'handshape': ('ASL-LEX open_b: selected index, middle, ring and little FullyOpen, thumb Open. Extension bound as for the 5 '
                          'hand; each neighbouring pair of fingers at most 0.15 rad apart, as for H, so a spread 5 hand fails. The '
                          'thumb is not scored.'),
            'contact': ('ASL-LEX Head/Other with contact. On the G1 the side of the head at cheekbone height (ear_right, 8.3 mm from '
                        'the visible mesh). The contact point is the middle of the palm surface, 18.8 mm from the palm centre along '
                        'the palmar axis (the support of the hand base collider). Contact bands as in the earlier contact contracts.'),
            'palm': ('Palm toward the non-dominant side, at least 0.5, as for MOTHER: beside the dominant side of the head this is '
                     'the palm facing the head. Both examples face the palm to the head.'),
            'count': 'One contact: ASL-LEX RepeatedMovement 0, and each example touches once.',
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured '
                               'rigid-body poses only. It requires handshape B while the middle of the palm touches the dominant side '
                               'of the head with the palm toward the head, at least once. The hand must not sink into the body and the '
                               'episode must end with a stable hand. The pelvis is welded. The head tilt, other nonmanual markers and '
                               'source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m in PASSING else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of all four B14 BED clips (386-389) to sort them into the '
                            'one-handed form (387, 388) and the two-handed form (386, 389; ASL-LEX bed_2). 387 and 388 calibrate '
                            'each other\'s contracts. Thresholds come from ASL-LEX, earlier contracts and robot geometry; no query '
                            'frame was measured for a threshold.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

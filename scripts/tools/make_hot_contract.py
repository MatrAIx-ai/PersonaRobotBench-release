"""Write the HOT base contract (query 364, calibration 365) from the MOTHER template.

HOT is made at the mouth, so the contract names the mouth site and asks the scene for the face visor
(components_sign_humanoid_scene.FACE_VISOR): without it the released G1 mesh shows no surface behind that site.
ASL-LEX codes no contact, so the hand is scored in front of the site, not on it. Clip 366 (same gloss and variation,
another signer) gets its contract with scripts/build_wlasl_yes_clip_contract.py, calibrated on 365 as well.
Run from the worktree root: python -I scripts/tools/make_hot_contract.py   (refuses to overwrite)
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
from components_sign_humanoid_scene import FACE_VISOR  # noqa: E402

ASL_LEX = ROOT / 'outputs/wlasl_team/sources/asllex/signdata.csv'
ASL_LEX_SHA = '080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3'
FIELDS = ['Code', 'Handshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'ThumbPosition.2.0', 'SignType.2.0', 'MajorLocation.2.0',
          'MinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0', 'UlnarRotation.2.0']
CONTROLS = ('positive', 'no_action', 'static_at_site', 'leave_without_turning', 'small_turn_in_place', 'turned_away_from_the_start',
            'wrong_location', 'wrong_handshape_5', 'wrong_handshape_s', 'reversed_order')
EXAMPLE = ('the claw hand rises to the open mouth, stays there briefly with the palm toward the face, then turns the palm outward and '
           'swings out to the dominant side, ending at shoulder height with the palm forward')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'hot')
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 364)), identity(*sample(manifest, 365))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'hot' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'hot', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('One hand, a spread 5 hand with bent fingers, at the head without contact (MinorLocation HeadAway), a curved '
                      'movement with ulnar rotation (the palm turns away), not repeated. ASL-LEX codes the fingers bent at the knuckles '
                      '(flat-spread 5); both released examples curve them at both joints (a claw), which the contract scores.')
    out = ROOT / 'configs/tasks/wlasl_hot_humanoid_v1.json'
    c = {
        'version': 'wlasl_hot_humanoid_v1',
        'family': 'site_turn_away',
        'form': 'hot',
        'scope': ('Scoped HOT components on the welded G1 torso and right arm with the mounted Sharpa hand: a curved spread hand held '
                  'with its index tip in front of the mouth and the palm toward the face, then turned away from the face and carried '
                  'away from it, with a stable end. Not complete ASL recognition, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'scene': {'face_visor': FACE_VISOR['version']},
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('HOT is one-handed, made with the dominant right hand. Handshape: a spread hand with the fingers '
                                         'bent like a claw, thumb open. The hand is held in front of the mouth with the fingertips at '
                                         'the mouth and the palm toward the face, without pressing on it; then the hand turns so that '
                                         'the palm faces away from the face and moves away from the mouth in one movement. In the '
                                         f'independent same-gloss example {EXAMPLE}.'),
                                'sources': [asl_lex, {'id': 'calibration_365_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 365,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': 365, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/hot_v1_clip364_calibration.json',
                        'interpretation': ('Handshape, place, palm direction, the turn and the movement away from the source frames of '
                                           'the calibration example (it has no packaged retarget); distances and angles follow the G1 '
                                           'head and arm.')},
        'criteria': {'handshape': 'C5', 'finger_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'finger_fan_min_rad': .2, 'thumb_extension_min_m': .07,
                     'near_site': 'mouth', 'near_point': 'index_tip', 'near_normal_max_m': .03, 'near_lateral_max_m': .025,
                     'palm_axis': [-1., 0., 0.], 'palm_axis_min': .7, 'near_min_s': .1,
                     'away_min_m': .1, 'away_palm_axis_max': .3, 'turn_away_max_s': 4.,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'location': 'in_front_of_mouth', 'orientation': 'fingers_up_palm_toward_face',
                              'away_location': 'neutral_space_shoulder_height', 'away_orientation': 'palm_down',
                              'wrong_location': 'neutral_space_chest_height', 'wrong_orientation': 'palm_forward'},
        'threshold_provenance': {
            'handshape': ('ASL-LEX flat-spread 5 with the thumb open; the examples bend the fingers at both joints. Scored as the '
                          'curved 5 of BOWLING with its bounds: each finger bent more than 0.35 rad and less than 1.05 rad at the '
                          'knuckle and the middle joint, fingers spread, thumb open.'),
            'place': ('ASL-LEX Head, away from it, no contact; in the examples the fingertips are at the open mouth. On the G1 the '
                      'mouth site is the head collider point 0.11 m above the shoulder line, behind which the face visor is the '
                      'visible surface. The index tip must be at most 3 cm out from the site and at most 2.5 cm to its side: the '
                      'chin site lies 2 cm below the mouth site and the nose site 3 cm above it, so the place is the lower face in '
                      'front of the mouth, not a point on the lips. The hand must be there for at least 0.1 s (the calibration '
                      'example stays about 0.17 s, the other released example longer).'),
            'palm': ('The examples hold the palm toward the face. On the G1 the arm reaches the place with the palm 15 degrees off '
                     'the face; the palm normal must point toward the face within 45 degrees (cosine 0.7).'),
            'turn_away': ('ASL-LEX UlnarRotation 1 with a curved movement, not repeated: the palm turns away and the hand leaves. The '
                          'palm must end at least 72 degrees off the direction of the face (cosine at most 0.3: palm down, sideways '
                          'or forward) with the index tip at least 10 cm from the mouth site (the examples move the hand 20 cm or '
                          'more), the handshape held until then. The examples take under 0.3 s; the bounded robot skills take '
                          'seconds, so the turn may take up to 4 s after the hand was last at the mouth.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured '
                               'rigid-body poses only. It requires the curved spread hand held with its index tip in front of the '
                               'mouth site and the palm toward the face, then, within turn_away_max_s, the palm turned away from the '
                               'face with the index tip at least away_min_m from the mouth site, the handshape held until then. '
                               'Touching the face is not required. The hand must not sink into the body and the episode must end with '
                               'a stable hand. The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of clip 365 (the calibration example, outside B04 and B14) and of '
                            'the B04 query 364, read on 2026-10-27 to identify the form; clip 366 was not viewed. Thresholds come '
                            'from ASL-LEX, earlier contracts and the G1 body; no query frame was measured for a threshold.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

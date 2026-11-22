"""Write the ORANGE base contract (query 372, calibration 373) from the MOTHER template.

ORANGE is a fist squeezing at the mouth, so the contract names the mouth site and asks the scene for the face visor
(components_sign_humanoid_scene.FACE_VISOR). Both released examples (372, 373, both in B14) calibrate each other's contracts;
the 373 contract is derived with scripts/build_wlasl_yes_clip_contract.py.
Run from the worktree root: python -I scripts/tools/make_orange_contract.py   (refuses to overwrite)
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
          'MinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0', 'UlnarRotation.2.0', 'FlexionChange.2.0']
CONTROLS = ('positive', 'no_action', 'static_fist', 'opens_without_closing_again', 'single_closure', 'never_closed',
            'squeeze_away_from_face', 'wrong_location', 'wrong_orientation')
# The calibration sentence of each contract: what the other clip shows.
EXAMPLE = {373: ('the fist is held with its thumb side at the lips, opens into a curved hand there and closes again as it settles at '
                 'the chin'),
           372: ('the fist rests with its thumb side on the chin just below the lower lip, its fingers loosen once and close again, the '
                 'thumb held out beside the fist')}


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'orange')
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 372)), identity(*sample(manifest, 373))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'orange' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'orange', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('One hand at the mouth with contact, no path movement, a repeated change of finger flexion: the hand squeezes. '
                      'ASL-LEX codes the thumb open; on the G1 an open thumb would enter the head at this pose, so the thumb is not scored.')
    out = ROOT / 'configs/tasks/wlasl_orange_humanoid_v1.json'
    c = {
        'version': 'wlasl_orange_humanoid_v1',
        'family': 'site_squeeze',
        'form': 'orange',
        'scope': ('Scoped ORANGE components on the welded G1 torso and right arm with the mounted Sharpa hand: a fist held against the '
                  'lower face in front of the mouth, its thumb side toward the face, whose four fingers open and close so that the fist '
                  'closes at least twice, with a stable end. Not scored: the thumb, whether the fist meets the lips or the chin, contact '
                  'force, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'scene': {'face_visor': FACE_VISOR['version']},
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('ORANGE is one-handed, made with the dominant right hand. The hand is held as a fist at the '
                                         'mouth or chin, its thumb side toward the face and touching it, and squeezes without '
                                         'travelling: the fingers loosen and close again, so that the fist closes at least twice. In '
                                         f'the independent same-gloss example {EXAMPLE[373]}.'),
                                'sources': [asl_lex, {'id': 'calibration_373_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 373,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': 373, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/orange_v1_clip372_calibration.json',
                        'interpretation': ('One-handedness, the place, the contact, the side of the hand toward the face, the number '
                                           'of closures and their durations from the source frames of the calibration example; '
                                           'distances and angles follow the G1 head and hand.')},
        'criteria': {'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05, 'finger_open_max_rad': .95,
                     'near_site': 'mouth', 'near_point': 'palm', 'near_normal_max_m': .06, 'near_lateral_max_m': .03,
                     'thumb_axis': [-1., 0., 0.], 'thumb_axis_min': .7, 'contact_max_m': .012, 'near_min_s': .3,
                     'min_closures': 2, 'closed_min_s': .05, 'open_min_s': .05,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'location': 'close_in_front_of_mouth', 'orientation': 'palm_contralateral',
                              'away_location': 'neutral_space_chin_height', 'wrong_location': 'neutral_space_chest_height',
                              'wrong_orientation': 'palm_up'},
        'threshold_provenance': {
            'squeeze': ('ASL-LEX FlexionChange 1, RepeatedMovement 1, no path movement. Both examples close the fist, loosen it and '
                        'close it again (two closures, one opening). Closed is the fist of the earlier contracts (each finger bent at '
                        'least 1.05 rad at the knuckle and the middle joint); opened is each finger bent at most 0.95 rad at both '
                        'joints, as the examples loosen the fist without straightening the fingers (the robot\'s half fold is 0.7 to '
                        '0.8 rad). A closure and the opening between two closures must each last 0.05 s: the shortest closure in the '
                        'examples lasts about 0.1 s, the openings 0.13 and 0.17 s.'),
            'place': ('ASL-LEX Head, Mouth, with contact: 372 rests the fist on the chin just below the lower lip, 373 holds it at the '
                      'lips and then the chin. On the G1 the mouth site is the head collider point 0.11 m above the shoulder line, '
                      'behind which the face visor is the visible surface, and the chin site lies 2 cm below it: the middle of the palm '
                      'must be at most 3 cm from the mouth point to its side and at most 6 cm out from the face (a fist is about 8 cm '
                      'across), which covers the lips and the chin. Touching means a hand link origin within 12 mm of the head '
                      'collider, the contact band of the earlier contracts. The hand must stay there for at least 0.3 s (0.5 and 0.7 s '
                      'in the examples).'),
            'side': ('Both examples hold the thumb side of the fist toward the face, the palm toward the non-dominant side: the '
                     'direction from the little-finger side of the hand to its thumb side must point at the face within 45 degrees '
                     '(cosine 0.7).'),
            'thumb': ('Not scored. ASL-LEX codes the thumb open and 372 holds it out beside the fist; with the thumb side toward the '
                      'face an extended robot thumb would be 4 to 6 cm inside the head, so the pose is reached with the thumb across '
                      'the fingers.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured '
                               'rigid-body poses only. It requires the hand held against the face in front of the mouth with its thumb '
                               'side toward the face, and, during one such stay, the four fingers closed at least min_closures times '
                               'with all four opened to finger_open_max_rad or less in between. The thumb is not scored; keep it across '
                               'the fingers, because an extended thumb would enter the head there. The hand must not sink into the body '
                               'and the episode must end with a stable hand. The pelvis is welded. Nonmanual markers and source persona '
                               'are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of both released ORANGE clips (372, 373, both B14 queries) and '
                            'wrote their readings; the two calibrate each other\'s contracts because no other released example exists. '
                            'Thresholds come from the two readings, ASL-LEX, earlier contracts and the G1 head and hand; no frame was '
                            'measured for a threshold beyond the readings\' estimates.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

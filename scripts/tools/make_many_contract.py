"""Write the MANY contract (query 369, calibration 368; both hands, mirrored) from the MOTHER template.

ASL-LEX codes MANY with two S hands, symmetrical, opening and spreading (FlexionChange, SpreadChange), repeated. The two
released variation-0 examples outside B14 (367, 368; both signer 6) open once. 368 calibrates the contract; the query
369 was not viewed.
Run from the worktree root: python -I scripts/tools/make_many_contract.py   (refuses to overwrite)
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
FIELDS = ['Code', 'SignType.2.0', 'Handshape.2.0', 'NonDominantHandshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'FlexionChange.2.0',
          'Spread.2.0', 'SpreadChange.2.0', 'ThumbPosition.2.0', 'MajorLocation.2.0', 'MinorLocation.2.0', 'Contact.2.0', 'Movement.2.0',
          'RepeatedMovement.2.0']
CONTROLS = ('positive', 'no_action', 'static_fists', 'static_open', 'closing', 'slow_opening', 'open_together', 'wrong_location',
            'right_hand_only')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'many')
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    yes = json.loads((ROOT / 'configs/tasks/wlasl_yes_humanoid_v2.json').read_text())['criteria']
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 369)), identity(*sample(manifest, 368))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'many' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'many', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Two S hands, symmetrical, neutral space without contact, the fingers opening and spreading (FlexionChange 1, '
                      'SpreadChange 1). ASL-LEX codes the movement as repeated; both released examples open once.')
    out = ROOT / 'configs/tasks/wlasl_many_humanoid_v1.json'
    c = {
        'version': 'wlasl_many_humanoid_v1',
        'family': 'two_hand_opening',
        'hands': 'mirrored',
        'form': 'many',
        'scope': ('Scoped MANY components on the welded G1 torso and both arms with the mounted Sharpa hands, the left side '
                  'mirroring the right: both hands raised in front between chest and shoulder height as S hands (fists) and '
                  'opening together into spread 5 hands, clear of the body and of each other, with a stable end. Not complete ASL '
                  'recognition, the repetition ASL-LEX codes, nonmanual production, contact between the hands (not simulated) or '
                  'source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('MANY is made with both hands, mirror-symmetric. Both hands start as S hands (fists, the thumb '
                                         'across the fingers) raised in front of the shoulders, each on its own side, and open '
                                         'together into 5 hands: the fingers spring open and spread, the thumbs open. In the '
                                         'independent same-gloss example the fists are held a little below shoulder height and both '
                                         'hands open at once, quickly (in about 0.2 s), once.'),
                                'sources': [asl_lex, {'id': 'calibration_368_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 368,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example outside B14. Not the held-out query.'}]},
        'calibration': {'clip_id': 368, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/many_v1_clip369_calibration.json',
                        'interpretation': ('Handshapes, two mirrored hands, the opening speed and count, and the height from the '
                                           'source frames of the calibration example (it has no packaged retarget); the location box '
                                           'follows the G1 body.')},
        'criteria': {'handshape_start': 'S', **{k: yes[k] for k in ('finger_mcp_flexion_min_rad', 'finger_pip_flexion_min_rad',
                                                                    'thumb_front_min_m', 'thumb_cross_max_m', 'thumb_contact_max_m')},
                     'handshape_end': '5', 'finger_extension_max_rad': .35, 'finger_fan_min_rad': .2, 'thumb_extension_min_m': .07,
                     'location_box_body_m': {'x': [.12, .42], 'y': [-.32, -.02], 'z': [-.15, .12]}, 'no_contact_clearance_min_m': .01,
                     'opening_max_s': .5, 'sync_max_s': .2, 'openings_min': 1, 'hands_gap_min_m': .02,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'location': 'neutral_space_shoulder_height_wide', 'orientation': 'palm_forward',
                              'wrong_location_placement': {'location': 'neutral_space_waist_height_wide', 'orientation': 'palm_up'}},
        'threshold_provenance': {
            'handshape_start': ('ASL-LEX s (FullyClosed, thumb Closed): the S hand of the YES contract, every finger bent at least '
                                '1.05 rad at the knuckle and the middle joint, the thumb across the front of the fingers.'),
            'handshape_end': ('ASL-LEX FlexionChange 1 and SpreadChange 1, and both examples end in spread hands: the 5 hand of MOTHER '
                              'and FINISH (palmward bend at most 0.35 rad, fan at least 0.2 rad, thumb out at least 0.07 m).'),
            'location': ('ASL-LEX Neutral space without contact. Both examples hold the fists in front of the shoulders, a little below '
                         'shoulder height; on the G1 a box 0.12 to 0.42 m forward, 0.02 to 0.32 m from the midline on the hand\'s own '
                         'side and from 0.15 m below to 0.12 m above the shoulder line, with the 1 cm body clearance of the other '
                         'contracts. The left hand meets the same box as its mirror image.'),
            'opening': ('Both examples open once, both hands in the same frames, in 0.17 s (368) and 0.21 s (367). opening_max_s 0.5 s '
                        'is about 2.4 times the slower example and leaves time for the finger drives; opening finger by finger takes '
                        'several seconds. A left opening must finish within 0.2 s of the right one. ASL-LEX codes the movement as '
                        'repeated; both examples open once, so one opening suffices.'),
            'hands': ('Contact between the hands is not simulated, so their link origins must stay at least 2 cm apart; the controller '
                      'refuses motions that would bring them within 4 cm.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign: every action moves the right '
                               'hand and the controller makes the left hand its mirror image. The independent checker reads measured '
                               'rigid-body poses only, the left hand measured as its mirror image. It requires both hands to go from '
                               'handshape S to handshape 5 inside the box in front of the body within opening_max_s, the two openings '
                               'within sync_max_s of each other, clear of the body, the hands apart, and a stable end. The pelvis is '
                               'welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of 367 and 368, both outside B14 and both signed by signer 6; 368 '
                            'calibrates the contract. The B14 query 369 was not viewed. Thresholds come from ASL-LEX, earlier contracts, '
                            'the two examples and the G1 body; no query frame was measured.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

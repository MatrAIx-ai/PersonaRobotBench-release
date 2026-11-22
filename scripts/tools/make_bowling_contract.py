"""Write the BOWLING base contract (query 390, calibration 393 from outside B14) from the MOTHER template.

The B14 BOWLING queries 390-392 (signer 31) were not viewed; 393 (signer 38) and 394 (signer 4), both
outside B14, are the calibration examples. Run from the worktree root:
python -I scripts/tools/make_bowling_contract.py   (refuses to overwrite the contract)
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
FIELDS = ['Code', 'Handshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'ThumbPosition.2.0', 'SignType.2.0', 'MajorLocation.2.0',
          'MinorLocation.2.0', 'SecondMinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0']
CONTROLS = ('positive', 'no_action', 'static_in_front', 'reversed_swing', 'palm_down_swing', 'wrong_handshape_5', 'wrong_handshape_s',
            'flat_swing', 'high_swing')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'bowling')
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 390)), identity(*sample(manifest, 393))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'bowling' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'bowling', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Handshape curved 5, one-handedness, neutral space without contact, and a curved (forward and upward) movement. '
                      'ASL-LEX codes the movement as repeated; both examples swing once, so one swing suffices.')
    out = ROOT / 'configs/tasks/wlasl_bowling_humanoid_v1.json'
    c = {
        'version': 'wlasl_bowling_humanoid_v1',
        'family': 'neutral_swing',
        'form': 'bowling',
        'scope': ('Scoped BOWLING components on the welded G1 torso and right arm with the mounted Sharpa hand: handshape curved 5 '
                  'and one forward and upward swing from beside the body to the front, ending palm up, with a stable end. Not '
                  'complete ASL recognition, the arc shape of the path, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('BOWLING is one-handed, made with the dominant right hand. Handshape curved 5: the fingers '
                                         'spread and bent as around a ball, the thumb open. The hand swings forward and upward from '
                                         'beside the hip to the front of the body and ends with the palm up, as if releasing a bowling '
                                         'ball. In the independent same-gloss example the curved hand swings forward and up from beside '
                                         'the hip to chest height in front of the body, the palm turning up.'),
                                'sources': [asl_lex, {'id': 'calibration_393_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 393,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example outside B14. Not a held-out query.'}]},
        'calibration': {'clip_id': 393, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/bowling_v1_clip390_calibration.json',
                        'interpretation': ('Handshape, swing and palm-up end from the source frames of an example outside B14; the '
                                           'start and end bounds follow the reach of the G1 arm.')},
        'criteria': {'handshape': 'C5', 'finger_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'finger_fan_min_rad': .2, 'thumb_extension_min_m': .07,
                     'swing_start_x_max_m': .10, 'swing_start_z_max_m': -.20, 'swing_end_x_min_m': .20, 'swing_end_z_m': [-.30, -.05],
                     'swing_forward_min_m': .12, 'swing_up_min_m': .05, 'swing_max_s': 3., 'palm_up_min': .5,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'start': 'beside_hip_right', 'start_orientation': 'palm_down', 'end': 'neutral_space_chest_height',
                              'end_orientation': 'palm_up', 'flat_end': 'neutral_space_waist_height', 'high_end': 'neutral_space_shoulder_height'},
        'threshold_provenance': {
            'handshape': ('ASL-LEX curved_5: selected index, middle, ring and little Curved, thumb Open. Curved means each finger is bent '
                          'by more than the extension bound (0.35 rad) and less than the closure bounds (1.05 rad) at the knuckle and '
                          'the middle joint; fan and thumb bounds as for the 5 hand.'),
            'swing': ('ASL-LEX Neutral space without contact, Movement Curved. Both examples swing once, forward and up from beside '
                      'the hip to the front, palm up. The G1 arm reaches no lower than 0.30 m below the shoulder line (its hip joint is '
                      '0.39 m below), so the swing starts beside the body (palm centre at most 0.10 m forward, at least 0.20 m below the '
                      'shoulders) and ends in front (at least 0.20 m forward, 0.30 to 0.05 m below the shoulders, waist to chest on the '
                      'G1), gaining at least 0.12 m forward and 0.05 m up within 3 s. Only the end points are scored, not the arc.'),
            'palm': 'Both examples end with the palm up: palm normal z at least 0.5 at the end of the swing.',
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured '
                               'rigid-body poses only. It requires handshape curved 5 throughout one swing that starts beside the body '
                               'and ends in front of it, palm up, gaining the required distance forward and upward. The hand must not '
                               'sink into the body and the episode must end with a stable hand. The pelvis is welded. Nonmanual markers '
                               'and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of 393 and 394, both outside B14, which serve as calibration '
                            'examples. The B14 queries 390-392 were not viewed. Thresholds come from ASL-LEX, the two examples and the '
                            'reach of the G1 arm; no query frame was measured.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

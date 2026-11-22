"""Write the BLACK base contract (query 360, calibration 361) from the MOTHER template.

Run from the worktree root: python -I scripts/tools/make_black_contract.py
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
FIELDS = ['Code', 'Handshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'ThumbPosition.2.0', 'SignType.2.0', 'MajorLocation.2.0',
          'MinorLocation.2.0', 'SecondMinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0', 'UlnarRotation.2.0']
CONTROLS = ('positive', 'no_action', 'static_touch', 'reversed_stroke', 'wrong_handshape_5', 'wrong_handshape_closed',
            'wrong_location', 'hover_stroke')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'black')
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 360)), identity(*sample(manifest, 361))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'black' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'black', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Handshape 1, one-handedness, forehead location and straight movement. Contact is coded 0, but both '
                      'examples brush the forehead; the end location HeadAway and the ulnar rotation are not required.')
    out = ROOT / 'configs/tasks/wlasl_black_humanoid_v1.json'
    c = {
        'version': 'wlasl_black_humanoid_v1',
        'family': 'index_stroke',
        'form': 'black',
        'scope': ('Scoped BLACK components on the welded G1 torso and right arm with the mounted Sharpa hand: handshape 1 and the '
                  'index fingertip drawn across the forehead from the non-dominant side to the dominant side while on or near the '
                  'surface, with a stable end. Not complete ASL recognition, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('BLACK is one-handed, made with the dominant right hand. Handshape 1: the index finger extended, '
                                         'the other fingers closed. The index finger is drawn across the forehead from the non-dominant '
                                         'side to the dominant side, brushing it. In the independent same-gloss example the index lies '
                                         'across the brow pointing to the non-dominant side, palm down, and its tip ends on the '
                                         'dominant-side temple.'),
                                'sources': [asl_lex, {'id': 'calibration_361_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 361,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': 361, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/black_v1_clip360_calibration.json',
                        'interpretation': ('Handshape and stroke direction from the source frames, checked against the retarget where it '
                                           'resolves them; robot-geometry thresholds set the forehead band and the stroke extent.')},
        'criteria': {'index_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'stroke_point': 'index_tip', 'stroke_height_m': [.16, .23], 'stroke_start_y_min_m': .03, 'stroke_end_y_max_m': -.04,
                     'surface_band_m': [-.006, .02], 'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03,
                     'final_hold_angular_speed_max_rad_s': .3, 'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03,
                     'max_sample_gap_s': .1},
        'stroke_sites': {'start': 'forehead_left', 'end': 'temple_right'},
        'wrong_location_site': 'chin',
        'threshold_provenance': {
            'handshape': ('ASL-LEX 1: selected index FullyOpen, thumb closed. The index uses the 5-hand extension bound (palmward bend '
                          'and middle-joint bend at most 20 degrees); middle, ring and little fingers use the YES closure bound '
                          '(at least 1.05 rad at the knuckle and middle joint).'),
            'stroke': ('ASL-LEX Head/Forehead with a straight movement. On the G1 the forehead band is 0.16-0.23 m above the shoulder '
                       'line, where the head hull lies within 1 cm of the visible mesh. The index tip must stay between -6 mm and '
                       '+20 mm of the head hull (brushing, as both examples do although ASL-LEX codes no contact) while travelling '
                       'from at least 3 cm on the non-dominant side to at least 4 cm on the dominant side of the midline.'),
            'direction': 'Both independent examples move from the non-dominant side to the dominant-side temple; the reverse stroke must fail.',
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured '
                               'rigid-body poses only. It requires handshape 1 while the index fingertip stays on or near the forehead '
                               '(within the surface band) and travels across it from the non-dominant side to the dominant side. The '
                               'hand must not sink into the body and the episode must end with a stable hand. The pelvis is welded. '
                               'Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of both BLACK clips (360 and 361) while designing this adapter; each '
                            'is the query of one contract and the calibration example of the other. Thresholds come from ASL-LEX, '
                            'earlier contracts and robot geometry; no query frame was measured for a threshold.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

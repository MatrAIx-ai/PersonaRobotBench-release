"""Write the DEAF base contract (query 340, calibration 337 from outside B14) from the MOTHER template.

Run from the worktree root: python -I scripts/tools/make_deaf_contract.py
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
          'MinorLocation.2.0', 'SecondMinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0']
CONTROLS = ('positive', 'no_action', 'static_near_sites', 'first_site_only', 'second_site_only', 'reversed_order',
            'swapped_first_handshape', 'wrong_handshape_closed', 'wrong_contact_point', 'wrong_location')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'deaf_1')
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 340)), identity(*sample(manifest, 337))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'deaf_1' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'deaf_1', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Handshape 1, one-handedness, contact near the ear (Head/Other) and at the chin. ASL-LEX codes ear then chin; '
                      'the released variation-0 examples show both orders (336 and 339 ear first, 337 and 340 chin first).')
    out = ROOT / 'configs/tasks/wlasl_deaf_humanoid_v1.json'
    c = {
        'version': 'wlasl_deaf_humanoid_v1',
        'family': 'thumb_contact_sequence',
        'form': 'deaf_1',
        'scope': ('Scoped DEAF components on the welded G1 torso and right arm with the mounted Sharpa hand: handshape 1 and '
                  'index-tip contacts with the cheek in front of the ear and with the chin, in either order, with a stable end. '
                  'Not complete ASL recognition, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('DEAF is one-handed, made with the dominant right hand. Handshape 1: the index finger extended, '
                                         'the other fingers closed. The index fingertip touches the cheek in front of the ear and then '
                                         'the chin, or the chin first and then the cheek in front of the ear; both orders occur in the '
                                         'released examples. In the independent same-gloss example the index tip touches the jaw beside '
                                         'the chin and then the upper cheek in front of the ear.'),
                                'sources': [asl_lex, {'id': 'calibration_337_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 337,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example outside B14. Not a held-out query.'}]},
        'calibration': {'clip_id': 337, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/deaf_v1_clip340_calibration.json',
                        'interpretation': ('Sites, order, contacting point and handshape from the source frames of a clip outside '
                                           'B14; robot-geometry thresholds as in the earlier contact contracts.')},
        'criteria': {'index_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'palm_axis': [0., 1., 0.], 'palm_axis_min': -1., 'contact_point': 'index_tip',
                     'sequence': [{'site': 'ear_right', 'handshape': '1'}, {'site': 'chin', 'handshape': '1'}], 'sequence_any_order': True,
                     'contact_normal_band_m': [-.006, .012], 'contact_lateral_max_m': .025, 'contact_min_s': .05, 'release_min_m': .02,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'wrong_location_site': 'forehead',
        'threshold_provenance': {
            'handshape': ('ASL-LEX 1: selected index FullyOpen, thumb closed. Index extension bound as for 5 hands; middle, ring and '
                          'little closure bounds as for the YES fist.'),
            'contact': ('ASL-LEX Head/Other (in front of the ear) with contact, second location Chin. On the G1 the ear site is the side '
                        'of the head at cheekbone height (within 1 cm of the visible mesh); contacts as in the earlier contact contracts.'),
            'order': ('Either order passes: the released examples of this one variation use both. The reversed-order control is '
                      'therefore expected to pass; single-site, wrong-site and wrong-point controls must fail.'),
            'palm': 'Palm direction is not required; the examples differ and ASL-LEX does not code it.',
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured '
                               'rigid-body poses only. It requires handshape 1 while the index tip touches the cheek in front of the '
                               'ear and the chin, one after the other in either order, leaving the first site before the second '
                               'contact, each for at least contact_min_s. The hand must not sink into the body and the episode must '
                               'end with a stable hand. The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m in ('positive', 'reversed_order') else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of the B14 queries 336 and 340, to establish that both orders '
                            'occur, and of 337 and 339 (outside B14), which serve as calibration examples. Clip 338 was not viewed. '
                            'Thresholds come from ASL-LEX, earlier contracts and robot geometry; no query frame was measured.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

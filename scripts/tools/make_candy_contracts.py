"""Write the two CANDY base contracts from the MOTHER template.

candy_1 (variation 1): query 334, calibration 335 from outside B14 (index twist on the cheek).
candy_2 (variation 0): query 331, calibration 333 (open H brushing the chin); no variation-0
example exists outside B14, so 331 and 333 calibrate each other's contracts, as for FINE.
Run from the worktree root: python -I scripts/tools/make_candy_contracts.py
Refuses to overwrite a contract.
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
FIELDS = ['Code', 'Handshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'FlexionChange.2.0', 'Spread.2.0', 'ThumbPosition.2.0',
          'SignType.2.0', 'MajorLocation.2.0', 'MinorLocation.2.0', 'SecondMinorLocation.2.0', 'Contact.2.0', 'Movement.2.0',
          'RepeatedMovement.2.0', 'UlnarRotation.2.0']
TWIST_CONTROLS = ('positive', 'no_action', 'static_touch', 'single_twist', 'twist_without_contact', 'wrong_handshape_5',
                  'wrong_handshape_closed', 'wrong_location', 'wrong_contact_point')
FLEX_CONTROLS = ('positive', 'no_action', 'static_touch', 'single_brush', 'flex_without_contact', 'flex_after_release',
                 'wrong_handshape_1', 'wrong_handshape_v', 'wrong_location')
PHYSICAL = {'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
            'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1}
CONTACT = {'contact_normal_band_m': [-.006, .012], 'contact_lateral_max_m': .025, 'contact_min_s': .05}


def build(entry, version, query_clip, cal_clip, criteria, wrong_site, scope, text, use, provenance, execution, controls, exposure, lex, template, manifest):
    query, cal = identity(*sample(manifest, query_clip)), identity(*sample(manifest, cal_clip))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != entry or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    row = next(r for r in lex if r['EntryID'] == entry)
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': entry, **{k: row[k] for k in FIELDS}}
    asl_lex['use'] = use
    return {
        'version': version, 'family': 'contact_motion', 'form': entry, 'scope': scope, 'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': text,
                                'sources': [asl_lex, {'id': f'calibration_{cal_clip}_source_frames', 'sample_id': cal['sample_id'], 'clip_id': cal_clip,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': cal_clip, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': f"reports/wlasl_sign_smoke/{version.split('_humanoid')[0].removeprefix('wlasl_')}_v1_clip{query_clip}_calibration.json",
                        'interpretation': ('Site, contact point, handshape and the repeated local movement from the source frames of '
                                           'the calibration example; robot-geometry thresholds as in the earlier contact contracts.')},
        'criteria': {**criteria, **CONTACT, **PHYSICAL},
        'wrong_location_site': wrong_site,
        'threshold_provenance': {**provenance, 'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': execution,
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in controls},
        'design_exposure': exposure,
    }


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = list(csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')))
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    exposure = ('The coding agent viewed source frames of clip 335 (variation 1, outside B14) and of the B14 queries 331 and 333 '
                '(variation 0) to identify the two citation forms; 331 and 333 calibrate each other\'s contracts because no '
                'variation-0 example exists outside B14. Clips 332 and 334 were not viewed. Thresholds come from ASL-LEX, earlier '
                'contracts and robot geometry; no query frame was measured for a threshold.')
    candy1 = build(
        'candy_1', 'wlasl_candy1_humanoid_v1', 334, 335,
        {'handshape': '1', 'index_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
         'contact_site': 'cheek_right', 'contact_point': 'index_tip', 'local_movement': 'forearm_twist',
         'twist_min_rad': .35, 'twist_reversals_min': 2, 'twist_reversal_min_rad': .1},
        'chin',
        ('Scoped CANDY (candy_1) components on the welded G1 torso and right arm with the mounted Sharpa hand: handshape 1 and '
         'the index tip on the dominant-side cheek while the hand twists back and forth about the finger axis, with a stable '
         'end. Not complete ASL recognition, nonmanual production or source-motion fidelity.'),
        ('CANDY (index-twist form) is one-handed, made with the dominant right hand. Handshape 1: the index finger extended, the '
         'other fingers closed. The index fingertip rests on the cheek beside the corner of the mouth while the hand twists back '
         'and forth by turning the forearm, more than once. In the independent same-gloss example the index tip stays on the '
         'cheek beside the mouth corner, pointing up and across the face, while the forearm turns back and forth.'),
        ('Handshape 1, one-handedness, cheek location with contact, ulnar rotation (forearm twist) and repetition. Movement '
         'None: no path movement.'),
        {'handshape': 'ASL-LEX 1: selected index FullyOpen, thumb closed; bounds as for BLACK and DEAF.',
         'contact': ('ASL-LEX Head/CheekNose with contact. On the G1 the dominant-side cheek site (cheek_right, 9.1 mm from the '
                     'visible mesh); contact bands as in the earlier contact contracts.'),
         'twist': ('ASL-LEX UlnarRotation 1 with RepeatedMovement 1; the calibration example shows at least two reversals while '
                   'the tip stays on the cheek. One camera does not give the 3D forearm rotation: twist_min_rad (0.35 rad) '
                   'matches the swing of the index in the example image (about 20 degrees) and is a lower bound on a visible '
                   'twist; a reversal counts after 0.1 rad of return.')},
        ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured rigid-body poses '
         'only. It requires handshape 1 while the index tip touches the dominant-side cheek, and within one continuous contact '
         'the hand must turn about its finger axis back and forth (at least twist_min_rad overall, with at least '
         'twist_reversals_min reversals). The hand must not sink into the body and the episode must end with a stable hand. '
         'The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
        TWIST_CONTROLS, exposure, lex, template, manifest)
    candy2 = build(
        'candy_2', 'wlasl_candy2_humanoid_v1', 331, 333,
        {'handshape': 'H', 'finger_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
         'finger_together_max_rad': .15, 'contact_site': 'chin', 'contact_point': 'index_tip', 'release_min_m': .02,
         'local_movement': 'finger_flexion', 'flexion_fingers': ['index', 'middle'], 'flexion_min_rad': .7, 'bend_onset_rad': .1,
         'brushes_min': 2, 'brush_window_s': 2.5},
        'forehead',
        ('Scoped CANDY (candy_2) components on the welded G1 torso and right arm with the mounted Sharpa hand: handshape H with '
         'the fingertips on the chin, the index and middle fingers bending at the knuckles as the tips leave the chin, twice, '
         'with a stable end. Not complete ASL recognition, nonmanual production or source-motion fidelity.'),
        ('CANDY (H-hand form) is one-handed, made with the dominant right hand. Handshape H: the index and middle fingers '
         'extended side by side, the ring and little fingers closed, the thumb open. The index and middle fingertips touch the '
         'chin and the two fingers bend at the knuckles so the tips brush down off the chin; this is done at least twice. In '
         'the independent same-gloss example the two fingertips touch the chin from below and in front and bend so they brush '
         'down off it while the hand drops away, twice.'),
        ('Handshape open H (index and middle, not spread), one-handedness, chin location with contact, flexion change and '
         'repetition. The second location HeadAway is not required: one example keeps the hand at the chin.'),
        {'handshape': ('ASL-LEX open_h: selected index and middle FullyOpen, Spread 0. Extension and closure bounds as for the 5 '
                       'and 1 hands. finger_together_max_rad (0.15 rad) is half the robot\'s spread step at the index (0.30 rad), '
                       'so a V hand fails. The thumb (Open) is not scored: one example hides it.'),
         'contact': 'ASL-LEX Head/Chin with contact; chin site and bands as in the earlier contact contracts.',
         'flexion': ('ASL-LEX FlexionChange 1 with RepeatedMovement 1; both examples bend the two fingers at the knuckles while '
                     'the tips are on the chin, twice. flexion_min_rad (0.7 rad) is twice the extension bound, a bend that cannot '
                     'pass as an extended finger. The bend must start (bend_onset_rad, 0.1 rad) before the tip is release_min_m '
                     'off the chin. brush_window_s (2.5 s) lets the robot fold the two fingers one after the other at skill speed.')},
        ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured rigid-body poses '
         'only. It requires handshape H while the index tip touches the chin; the two fingers must then start to bend before the '
         'tip has left the chin by release_min_m, and both must bend by flexion_min_rad, at least brushes_min times. The hand '
         'must not sink into the body and the episode must end with a stable hand. The pelvis is welded. Nonmanual markers and '
         'source persona are not evaluated.'),
        FLEX_CONTROLS, exposure, lex, template, manifest)
    for c in (candy1, candy2):
        out = ROOT / f"configs/tasks/{c['version']}.json"
        with out.open('x') as f:
            json.dump(c, f, indent=1, ensure_ascii=False)
            f.write('\n')
        print(out.relative_to(ROOT), c['source_condition']['sample_id'], 'support', len(c['user_history']),
              hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

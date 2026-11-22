"""Write the two WOMAN base contracts (5-hand form on 382, A-hand form on 384) from the MOTHER template.

Run from the worktree root: python -I scripts/tools/make_woman_contracts.py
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
FIELDS = ['Code', 'Handshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'Spread.2.0', 'ThumbPosition.2.0', 'SignType.2.0',
          'MajorLocation.2.0', 'MinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0',
          'HandshapeM2.2.0', 'FlexionM2.2.0', 'SpreadM2.2.0', 'ThumbPositionM2.2.0', 'MajorLocationM2.2.0', 'MinorLocationM2.2.0', 'ContactM2.2.0']
FIVE = {'finger_extension_max_rad': .35, 'finger_fan_min_rad': .2, 'thumb_extension_min_m': .07}
A_HAND = {'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05, 'thumb_cross_max_m': .008}
ENGINEERING = {'contact_normal_band_m': [-.006, .012], 'contact_lateral_max_m': .025, 'contact_min_s': .05, 'release_min_m': .02,
               'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
               'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1}
CONTROLS = ('positive', 'no_action', 'static_near_sites', 'first_site_only', 'second_site_only', 'reversed_order',
            'swapped_first_handshape', 'wrong_handshape_closed', 'wrong_contact_point', 'wrong_location')
EXPOSURE = ('The coding agent viewed source frames of all four WOMAN clips (382-385) to sort them into the two citation forms '
            'that ASL-LEX lists (woman: 5 hand at the chin, then the chest; woman_2: A hand at the chin, then 5 at the chest). '
            'Each clip is the query of one contract and the calibration example of another. Thresholds come from ASL-LEX, the '
            'MOTHER and FINE contracts and robot geometry; no query frame was measured for a threshold.')

SPECS = {
    'woman5': dict(query=382, calibration=383, entry='woman', steps=[('chin', '5'), ('chest', '5')], criteria=FIVE,
        text=('WOMAN (5-hand form) is one-handed, made with the dominant right hand. Handshape 5: all four fingers extended and '
              'spread apart, thumb extended. The tip of the thumb touches the chin, then the hand moves down and the thumb tip '
              'touches the upper chest. In the independent same-gloss example the thumb tip touches the chin with the palm forward '
              'and then the upper chest with the fingers toward the non-dominant side.'),
        handshape=('ASL-LEX woman: 5, FullyOpen, spread, thumb open, at both locations. 5 bounds as in MOTHER and FINE: palmward '
                   'bend at most 20 degrees per finger, an index-to-little fan of at least 0.2 rad and a thumb tip at least 7 cm '
                   'from the index knuckle.'),
        palm='The two 5-form examples differ at the chin (382 palm toward the non-dominant side, 383 palm forward), so palm direction is not required.'),
    'womana': dict(query=384, calibration=385, entry='woman_2', steps=[('chin', 'A'), ('chest', '5')], criteria={**FIVE, **A_HAND},
        text=('WOMAN (A-hand form) is one-handed, made with the dominant right hand. First an A hand: the four fingers closed into '
              'the palm and the thumb open beside them; the thumb tip touches the chin. Then the hand opens to handshape 5 (four '
              'fingers extended and spread, thumb extended) and the thumb tip touches the upper chest. In the independent same-gloss '
              'example the thumb of the fist points up onto the chin, and the open hand then rests on the upper chest with the palm '
              'toward the body.'),
        handshape=('ASL-LEX woman_2: A with the selected thumb open at the chin, then 5 (FullyOpen, spread, thumb open) at the '
                   'chest. The A step uses the YES closure bounds (palmward knuckle and middle-joint bend at least 1.05 rad) and '
                   'requires the thumb tip beside the index (thumb.cross_m above 8 mm), which separates A from S; the 5 step uses '
                   'the MOTHER and FINE bounds.'),
        palm='Palm direction is not required: the A hand at the chin has no coded palm direction and the two examples differ at the chest.'),
}


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = {r['EntryID']: r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace'))}
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    for name, s in SPECS.items():
        out = ROOT / f'configs/tasks/wlasl_{name}_humanoid_v1.json'
        query = identity(*sample(manifest, s['query']))
        cal = identity(*sample(manifest, s['calibration']))
        reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
        if reading['asl_lex_entry'] != s['entry'] or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
            raise ValueError(f'{name}: calibration example does not match the form, gloss or variation')
        asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
        asl_lex['entry'] = {'EntryID': s['entry'], **{k: lex[s['entry']][k] for k in FIELDS}}
        asl_lex['use'] = 'Handshapes, one-handedness, the chin and upper-chest locations with contact and their order. Palm direction and the contacting hand point are not coded.'
        sequence = [{'site': site, 'handshape': hs} for site, hs in s['steps']]
        first = 'handshape ' + s['steps'][0][1]
        c = {
            'version': f'wlasl_{name}_humanoid_v1',
            'family': 'thumb_contact_sequence',
            'form': s['entry'],
            'scope': (f'Scoped WOMAN ({s["entry"]}) components on the welded G1 torso and right arm with the mounted Sharpa hand: '
                      f'thumb-tip contact with the chin in {first}, then with the upper chest in handshape 5, with a stable end. '
                      'Not complete ASL recognition, nonmanual production or source-motion fidelity.'),
            'source_condition': query,
            'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                    'text': s['text'],
                                    'sources': [asl_lex, {'id': f"calibration_{s['calibration']}_source_frames", 'sample_id': cal['sample_id'],
                                                          'clip_id': s['calibration'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                          'video_sha256': reading['video_sha256'],
                                                          'use': f"Independent same-gloss, same-form example ({s['entry']}). Not the held-out query."}]},
            'calibration': {'clip_id': s['calibration'], 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                            'report': f"reports/wlasl_sign_smoke/{name}_v1_clip{s['query']}_calibration.json",
                            'interpretation': 'Sites, order, contacting point and handshapes from the source frames; robot-geometry thresholds separate the forms from each other and from closed hands.'},
            'criteria': {**s['criteria'], 'palm_axis': [0., 1., 0.], 'palm_axis_min': -1., 'contact_point': 'thumb_tip', 'sequence': sequence, **ENGINEERING},
            'wrong_location_site': 'forehead',
            'threshold_provenance': {
                'handshape': s['handshape'],
                'contact': ('ASL-LEX Head/Chin with contact, then Body/TorsoTop with contact. The thumb tip must reach each site as in '
                            'MOTHER and FINE (-6 to +12 mm along the outward normal, 25 mm laterally); the chest step counts only after '
                            'the thumb has left the chin by 2 cm. The chin-only (MOTHER-like), chest-only (FINE-like) and reversed '
                            'sequences must fail.'),
                'palm': s['palm'],
                'engineering': template['threshold_provenance']['engineering']},
            'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured '
                                   'rigid-body poses only. It requires, in this order: the thumb tip touching the chin in '
                                   f'{first}, then, after leaving the chin, the thumb tip touching the upper chest in handshape 5, '
                                   'each for at least contact_min_s. The hand must not sink into the body and the episode must end '
                                   'with a stable hand. The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
            **{k: template[k] for k in ('persona', 'source_persona_status')},
            'user_history': support(manifest, query),
            **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
            'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
            'design_exposure': EXPOSURE,
        }
        with out.open('x') as f:
            json.dump(c, f, indent=1, ensure_ascii=False)
            f.write('\n')
        print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

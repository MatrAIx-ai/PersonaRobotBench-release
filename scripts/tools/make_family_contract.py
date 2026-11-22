"""Write the FAMILY (released variation 0) contract: query 395 (B14), calibration 396 (outside B14).

ASL-LEX codes FAMILY (C_01_025) as two f hands, symmetrical, in neutral space, with contact and a curved movement, not repeated.
In the independent example 396 (signer 36, StartASL) the hands meet palms forward with the index-thumb sides touching, part out
and up to either side of the face, and come round and back together with the little-finger sides touching and the palms
toward the body. The contract scores that sequence on two mirrored F hands; the path between the contacts is not scored.
Run from the worktree root: python -I scripts/tools/make_family_contract.py   (refuses to overwrite)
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
FIELDS = ['Code', 'SignType.2.0', 'Handshape.2.0', 'NonDominantHandshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'ThumbPosition.2.0',
          'MajorLocation.2.0', 'MinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0']
CONTROLS = ('positive', 'no_action', 'no_start_contact', 'no_end_contact', 'no_palm_turn', 'start_only', 'wrong_handshape_end_5',
            'right_hand_only')
# Chosen on the kinematic emulator (2026-11-07). The mirrored F hands meet palms forward at together_upper_chest (index-thumb sides 6.2
# mm apart), go out and up 8 cm each, turn the palms toward the midline at apart_chest_height_wide and meet palms toward the body at
# together_lower_chest (little-finger sides 2.8 mm apart). The wrong handshape changes to 5 after the turn: a 5 hand's little-finger side
# is where the F hand's is, while B, C and 5 hands from the start collide at it and S or 1 hands miss both contacts by 2-3 cm.
PLACEMENT = {'start': {'location': 'together_upper_chest', 'orientation': 'palm_forward'},
             'out': [['away_from_midline', 'large'], ['up', 'large']],
             'turn': {'location': 'apart_chest_height_wide', 'orientation': 'palm_contralateral'},
             'end': {'location': 'together_lower_chest', 'orientation': 'palm_toward_body'},
             'start_apart': {'location': 'neutral_space_shoulder_height', 'orientation': 'palm_forward'},
             'end_apart': {'location': 'apart_chest_height_wide', 'orientation': 'palm_toward_body'},
             'wrong_handshape': '5'}


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'family')
    template = json.loads((ROOT / 'configs/tasks/wlasl_before2_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 395)), identity(*sample(manifest, 396))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'family' or seen.get('handshapes') != {'right': 'F', 'left': 'F'} or not seen.get('contact_hand_hand')
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'family', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Two f hands, symmetrical, neutral space, contact, a curved movement, not repeated; the released variation-0 '
                      'calibration example signs this form.')
    out = ROOT / 'configs/tasks/wlasl_family_humanoid_v1.json'
    c = {
        'version': 'wlasl_family_humanoid_v1',
        'family': 'two_hand_arc_meet',
        'hands': 'two',
        'hand_contact': True,
        'form': 'family',
        'scope': ('Scoped FAMILY (variation 0) components on the welded G1 torso and both arms with the mounted Sharpa hands: two F hands '
                  'together with the palms forward and the index-thumb sides touching, parting at least 20 cm, then together again with '
                  'the palms toward the body and the little-finger sides touching, then a stable end. Contact between the hands is '
                  'geometric (collider hulls; self-contact is not simulated). Not complete ASL recognition, the path between the '
                  'contacts, contact force, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('FAMILY, in the released variation 0, is made with two F hands (the index and the thumb touching '
                                         'in a ring, the other three fingers straight and spread). The hands start together in front of '
                                         'the chest with the palms forward and the index-thumb sides touching, move apart in an arc, '
                                         'and come back together with the palms toward the body and the little-finger sides touching. '
                                         'In the independent same-gloss example the hands part out and up to either side of the face, '
                                         'wider than the shoulders, turning, and meet again in front of the chest for about 0.3 s.'),
                                'sources': [asl_lex, {'id': 'calibration_396_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 396,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (outside B14). Not the held-out query.'}]},
        'calibration': {'clip_id': 396, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/family_v1_clip395_calibration.json',
                        'interpretation': ('The calibration example has no packaged retarget: its source frames give the handshapes, the '
                                           'palms at the start and the end, both contacts and the parting in between.')},
        'criteria': {'handshape': 'F', 'finger_extension_max_rad': .35, 'index_curve_min_rad': .5, 'thumb_index_tip_max_m': .015,
                     'palm_forward_min': .5, 'palm_back_min': .5, 'contact_max_m': .012, 'contact_min_s': .1, 'end_hold_s': .3,
                     'apart_min_m': .20, 'out_min_m': .10,
                     'hands_penetration_max_m': .01,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': PLACEMENT,
        'threshold_provenance': {
            'handshapes': ('F on both hands in the example (ASL-LEX f): the middle, ring and little fingers straight (at most 0.35 rad, '
                           'as for straight fingers elsewhere), the index curved (knuckle at least 0.5 rad) with its tip on the thumb '
                           'tip (thumb.index_tip_m at most 0.015 m between the fingertip link origins, which lie a few millimetres inside '
                           'the pads). The robot\'s F: index knuckle 0.91 rad, tips 0 mm apart (thumb joints optimised on the kinematic '
                           'model).'),
            'start': ('Palms forward on both hands (palm normal x at least 0.5, within 60 degrees of forward) with the index-thumb '
                      'sides touching for about 0.13 s in the example: hand_regions_m["index_side|index_side"] within 12 mm (the '
                      'contact band of the other hand-contact contracts), never more than 10 mm deep, for at least 0.1 s.'),
            'parting': ('The example parts to either side of the face, wider than the shoulders: the palm centres at least 0.20 m '
                        'apart and each at least 0.10 m from the midline (both hands open the arc; the controls reach 0.31 m).'),
            'end': ('Palms toward the body on both hands (palm normal x at most -0.5) with the little-finger sides touching for about '
                    '0.33 s in the example: hand_regions_m["little_side|little_side"] within the same band for at least 0.3 s.'),
            'path': ('Not scored: the example goes out, up and round; the controls go out and up, turn the palms toward the midline '
                     'at the side and come in.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves (both_mirrored moves them as mirror images). The independent checker reads measured rigid-body poses '
                               'only (the left hand measured as its mirror image; hand-hand contact from the collider hulls of both hands). '
                               'It requires two F hands with the palms forward and the index-thumb sides touching for at least '
                               'contact_min_s, then the hands at least apart_min_m apart, each at least out_min_m from the midline, then '
                               'the palms toward the body with the little-finger sides touching for at least end_hold_s, neither hand '
                               'sinking into the body or into the other hand, and a stable end. The pelvis is welded. Nonmanual markers and '
                               'source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent that wrote this contract read every source frame of the calibration example 396 (outside B14) '
                            'and wrote its reading; the query 395 was not viewed. Thresholds come from ASL-LEX, the reading, earlier contracts '
                            'and the G1 body; no query frame was measured. The F hand and the placements of the controls were chosen on '
                            'the kinematic model and emulator.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

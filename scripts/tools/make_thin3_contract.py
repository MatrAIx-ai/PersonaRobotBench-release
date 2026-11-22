"""Write the THIN contract of clip 351 (B04; released variation 1, a one-handed form no other released clip shows).

ASL-LEX codes THIN (C_02_002) with I hands in neutral space, a straight movement, not repeated: the two-handed form of
clips 345 and 346 (wlasl_thin2_humanoid_v1). The released variation-1 clips 347 to 350 touch the chin and come straight down
(wlasl_thin_humanoid_v1, handshape free). Clip 351 was read in round 2 (2026-11-07) to learn its form: one I hand that
starts at the collar, without a contact at the chin, and comes straight down; the release holds no second clip of that
form. The independent example is therefore an instance of the WLASL release outside this benchmark, 57942 (same gloss and
variation, signer 13, read 2026-11-12): one closed hand held in front of the nose, drawn straight down the midline to the
collar and held. The contract scores what these independent sources give: the I hand of ASL-LEX, held in front of the
body's midline, drawn straight down by at least two thirds of the example's stroke, and an end lowered and still. Where the
stroke starts and ends is not scored.
Run from the worktree root: python -I scripts/tools/make_thin3_contract.py   (refuses to overwrite)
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
QUERY, CALIBRATION_SAMPLE = 351, '57942'
G1_HEAD_M = .15  # chin rim to crown on the G1 collision outline: the unit in which the readings give lengths
CONTROLS = ('positive', 'no_action', 'hold_without_stroke', 'short_stroke', 'upward_stroke', 'down_and_back', 'sideways_stroke',
            'off_midline', 'wrong_handshape_1', 'wrong_handshape_s')
# Chosen on the kinematic emulator (2026-11-12): the right arm holds an upright I hand 2 cm from the midline at chin height
# with the palm toward the other side (the palm toward the body is out of reach there) and lowers it by three 8 cm steps.
PLACEMENT = {'location': 'midline_chin_height', 'orientation': 'palm_contralateral', 'steps': 3,
             'low_location': 'midline_lower_chest_height', 'side_location': 'beside_chin_height'}


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'thin')
    template = json.loads((ROOT / 'configs/tasks/wlasl_thin_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query = identity(*sample(manifest, QUERY))
    reading = json.loads((ROOT / f'reports/wlasl_sign_smoke/source_readings/{CALIBRATION_SAMPLE}.json').read_text())
    seen, record = reading['visible'], reading['release_record']
    if (reading['gloss'] != query['semantic_action'] or reading['variation_id'] != query['variation_id'] or reading['asl_lex_entry'] != 'thin'
            or reading['signer_id'] == query['user_id'] or reading['sample_id'] == query['sample_id'] or reading['clip_id'] is not None
            or record['video_id'] != CALIBRATION_SAMPLE or not seen.get('one_handed') or seen.get('movement') != 'straight_down'
            or not seen.get('on_midline') or lex['Handshape.2.0'] != 'i'):
        raise ValueError('Calibration example does not match the gloss, variation or form, or is the query or its signer')
    drop = round(2 / 3 * seen['travel_head_heights'] * G1_HEAD_M, 2)
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'thin', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('The I hand (the little finger selected and straight, the thumb closed), neutral space, a straight movement, not '
                      'repeated. ASL-LEX codes the two-handed form; the one-handed forms of the release keep one hand of it.')
    out = ROOT / 'configs/tasks/wlasl_thin3_humanoid_v1.json'
    c = {
        'version': 'wlasl_thin3_humanoid_v1',
        'family': 'neutral_stroke_down',
        'form': 'thin',
        'scope': ('Scoped THIN (a one-handed form of the released variation 1, the form of clip 351) components on the welded G1 torso '
                  'and right arm with the mounted Sharpa hand: an I hand (the little finger straight, the other fingers closed, the '
                  'thumb across them) held in front of the body\'s midline and drawn straight down by at least '
                  f'{drop} m, then a stable end, still lowered. Not complete ASL recognition; where the stroke starts and ends (the '
                  'other-source example comes down from the nose to the collar, the released clips 347 to 350 from the chin, and '
                  'clip 351 itself, read in round 2, from the collar to the waist), the direction of the palm (toward the body in '
                  'the examples; the G1 holds an upright I hand in front of its midline with the palm to the side), contact with the '
                  'body, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('THIN, in this one-handed form of the released variation 1, is made with the right hand alone: an I '
                                         'hand (the little finger straight, the other fingers closed, the thumb across them) is held in '
                                         'front of the middle of the body and drawn straight down, once, and stays down. In the '
                                         'independent same-gloss example a closed hand is held in front of the nose for about 0.4 s, '
                                         'comes straight down the midline by about 0.8 of the head height in about 0.3 s and is held at '
                                         'the collar for 0.5 s; its little finger is turned away from the camera.'),
                                'sources': [asl_lex, {'id': f'calibration_{CALIBRATION_SAMPLE}_source_frames', 'sample_id': CALIBRATION_SAMPLE,
                                                      'clip_id': None, 'signer_id': reading['signer_id'], 'variation_id': reading['variation_id'],
                                                      'video_sha256': reading['video_sha256'], 'video_url': reading['video_url'],
                                                      'use': ('Independent same-gloss, same-variation example of another signer: an instance '
                                                              'of the WLASL release that is not a clip of this benchmark, downloaded from '
                                                              'the release URL. Not the held-out query.')}]},
        'calibration': {'clip_id': None, 'sample_id': CALIBRATION_SAMPLE, 'signer_id': reading['signer_id'], 'variation_id': reading['variation_id'],
                        'report': f'reports/wlasl_sign_smoke/thin3_v1_clip{QUERY}_calibration.json',
                        'interpretation': ('The example has no packaged retarget: its source frames give one hand, a closed hand, the '
                                           'midline, the straight stroke down, its length in head heights (converted with the G1 head) and '
                                           'the hold at the end. The extended little finger comes from ASL-LEX alone: the example turns '
                                           'that side of the hand away from the camera.')},
        'criteria': {'handshape': 'I', 'finger_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'thumb_cross_max_m': .008, 'midline_max_m': .08, 'start_min_s': .1, 'stroke_drop_min_m': drop,
                     'stroke_vertical_dominance_min': 2.,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': PLACEMENT,
        'threshold_provenance': {
            'handshape': ('ASL-LEX codes THIN with the I hand, the thumb closed: the little finger at most 0.35 rad at the knuckle and '
                          'middle joint, the index, middle and ring fingers at least 1.05 rad, the thumb across them (thumb.cross_m at '
                          'most 0.008 m), the bounds of the I hands of clips 345 and 346. The independent example shows a closed hand '
                          'and hides its little-finger side, so it neither shows nor contradicts the extended little finger.'),
            'midline': ('The example holds the hand at the midline (the knuckles at the bridge of the nose, then at the placket) and '
                        'drifts about 1 cm sideways: the palm centre within 0.08 m of the midline, about the width of the hand.'),
            'stroke': (f"The example comes down {seen['travel_head_heights']} of the head height, {seen['travel_head_heights'] * G1_HEAD_M:.2f} m on the "
                       f'G1 head of {G1_HEAD_M} m (the unit of the other stroke contracts): the palm centre at least {drop} m, two '
                       'thirds of that, below its highest point of the same hold, with at most half as much sideways and forward '
                       'change (the bound of THIN variation 1; the example: 7 px sideways on 144 px down).'),
            'end': ('The example holds the hand at the collar for 0.5 s: the episode ends with the handshape, on the midline, still '
                    'at least the stroke bound below the highest point.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured '
                               'rigid-body poses only. It requires the I hand held in front of the body\'s midline (the palm centre '
                               'within midline_max_m of it) for at least start_min_s and, in the same hold, the palm centre brought '
                               'down at least stroke_drop_min_m from its highest point with at most 1 / stroke_vertical_dominance_min '
                               'as much sideways and forward change; the hand not sinking into the body; and an end still lowered, '
                               'with the handshape, stable throughout final_hold_s. The pelvis is welded. Nonmanual markers and source '
                               'persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': (f'The frames of the query {QUERY} were read in round 2 (2026-11-07, source_readings/57937.json), before this '
                            'contract existed, to learn that its form differs from clips 347 to 350 (no contact at the chin); that reading '
                            'decided that the clip needs a contract of its own, and nothing else: no threshold comes from the query. The '
                            f'coding agent that wrote this contract read every source frame of the other-source example {CALIBRATION_SAMPLE} '
                            'and wrote its reading. Thresholds come from ASL-LEX, that reading, earlier contracts and the G1 body. The '
                            'start, the orientation and the steps of the controls were chosen on the kinematic emulator.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), 'drop', drop, hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()

"""Independent same-sign calibration record for the Turkish Sign Language (AUTSL) contracts: ACIKMAK (neutral_shake),
AFIYET OLSUN (site_offer), AGIR (two_hand_lower), ABI (site_carry), AGLAMAK (point_stroke_down) and AILE
(two_hand_wrist_cross).

Reads only the contract's calibration example: a manual reading of its source frames and its packaged G1+Sharpa retarget.
The retarget frames are measured as the checker measures them, both hands, the left one as its mirror image. The released
AUTSL colour frames are mirrored, so the active hand of a one-handed sign is the retarget's left hand; it is taken as the
hand whose palm centre travels farther in the reading's window. A packaged retarget fits the arm to the wrist positions
only: it gives the path of the hand (heights, travel, reversals), but neither the turn of the forearm nor contact with the
body, which come from the source reading. Refuses the query and an example of another sign.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_two_hand import frames_two_hands
from components_sign_humanoid_metrics import HANDSHAPES, _angle, _lateral_travel, _reversals, in_location, measurements
from components_sign_humanoid_scene import build_scene

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ROOT / 'examples/real_human'
READINGS = ROOT / 'reports/autsl_sign/source_readings'
FAMILIES = ('neutral_shake', 'site_offer', 'two_hand_lower', 'site_carry', 'point_stroke_down', 'two_hand_wrist_cross')
NOT_APPLICABLE = 'NOT_APPLICABLE: robot execution requirement.'


def sample_dir(sample_id):
    found = sorted(BUNDLES.glob(f'signing_humanoid_*/samples/autsl_{sample_id}'))
    if not found:
        raise FileNotFoundError(f'No packaged retarget for AUTSL {sample_id}')
    return found[0]


def met(ok, note=''):
    return ('MET_BY_SOURCE_READING' if ok else 'NOT_MET') + (f' ({note})' if note else '')


def judged(rows, test, seen_ok, summary, name):
    """MET when the retarget meets test in MIN_FRACTION of the window frames; otherwise the source reading decides."""
    fraction = float(np.mean([bool(test(r)) for r in rows])) if rows else 0.
    summary[name] = fraction
    if rows and fraction >= MIN_FRACTION:
        return 'MET'
    return met(seen_ok, f'retarget meets it in {fraction:.0%} of the window frames')


def measured(ok, seen_ok, note):
    return f'MET ({note})' if ok else met(seen_ok, 'retarget: ' + note)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--scene-dir', type=Path, required=True, help='New folder for the two-hand scene the retarget is measured in')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c, family = contract['criteria'], contract.get('family')
    if family not in FAMILIES or contract['source_condition']['dataset'] != 'autsl':
        raise ValueError('Use the calibration script of this contract family and dataset')
    calibration_id, query_id = contract['calibration']['sample_id'], contract['source_condition']['sample_id']
    if calibration_id == query_id:
        raise ValueError('Calibration must use an independent example, never the held-out query')
    reading_path = READINGS / f'{calibration_id}.json'
    reading = json.loads(reading_path.read_text())
    if (reading['gloss'] != contract['source_condition']['semantic_action'] or reading['sample_id'] != calibration_id
            or reading.get('dictionary_entry') != contract['form']):
        raise ValueError('Calibration reading must be the same sign, sample and dictionary entry as the contract calibration example')
    folder = sample_dir(calibration_id)
    meta = json.loads((folder / 'sample.json').read_text())
    a.scene_dir.mkdir(parents=True, exist_ok=False)
    spec = build_scene(a.scene_dir / 'initial.usda', two_hands=True, face_visor=contract.get('scene', {}).get('face_visor'),
                       extra_sites=contract.get('scene', {}).get('extra_sites'))
    motion = folder / 'robot_motion.npz'
    with np.load(motion) as z:
        right, left = set(z['right_link_names'].tolist()), set(z['left_link_names'].tolist())
        links = {n: ('/World/Hand/' + n if n in right else '/World/LeftHand/' + n if n in left else n)
                 for n in [*z['g1_link_names'].tolist(), *right, *left]}
        pelvis = z['g1_positions_m'][0, z['g1_link_names'].tolist().index('pelvis')].tolist()
        source_frames = z['source_frame_indices'].tolist()
        rows = [measurements(f, {**spec, 'links': links, 'base': {'position_m': pelvis}}) for f in frames_two_hands(z, links)]

    def window(key):
        return [r for r, s in zip(rows, source_frames) if any(first <= s <= last for first, last in reading[key])]

    seen, summary = reading['visible'], {}
    centre = lambda rs: np.array([r['palm_center_body_m'] for r in rs], float)
    if family == 'two_hand_lower':
        both = lambda rs: {'right': rs, 'left_mirrored': [r['left'] for r in rs]}
        start, lowering, end = both(window('start_frames')), both(window('lowering_frames')), both(window('end_frames'))
        hands = {}
        for side in start:
            s, e = centre(start[side]), centre(end[side])
            top = s[np.argmax(s[:, 2])]
            drop, drift = top[2] - e[:, 2], np.linalg.norm(e[:, :2] - top[:2], axis=1)
            hands[side] = {'start_z_m': [float(s[:, 2].min()), float(s[:, 2].max())], 'end_z_m': [float(e[:, 2].min()), float(e[:, 2].max())],
                           'drop_m': [float(drop.min()), float(drop.max())], 'sideways_forward_m': [float(drift.min()), float(drift.max())],
                           'sideways_forward_over_drop_max': float((drift / drop).max())}
        apart = float(np.abs(centre(lowering['right'])[:, 2] - centre(lowering['left_mirrored'])[:, 2]).max())
        summary.update(hands=hands, height_difference_while_lowering_max_m=apart)
        every = [r for w in (start, lowering, end) for rs in w.values() for r in rs]
        status = {
            'two_handed_symmetric': met(seen.get('two_handed') is True and seen.get('symmetric') is True),
            f"handshape_{c['handshape']}": judged(every, lambda r: HANDSHAPES[c['handshape']](r, c), seen.get('fingers_closed') is False,
                                               summary, 'handshape'),
            'start_z_min_m': measured(all(h['start_z_m'][0] >= c['start_z_min_m'] for h in hands.values()), seen.get('start_height') == 'shoulder',
                                      'palm centres ' + ', '.join(f"{h['start_z_m'][0]:+.3f} to {h['start_z_m'][1]:+.3f} m" for h in hands.values())
                                      + ' from the shoulder line in the start window'),
            'start_min_s': met(seen.get('start_s', 0.) >= c['start_min_s'], f"{seen.get('start_s')} s at shoulder height, bound {c['start_min_s']} s"),
            'palms_carried_at_the_start': met(seen.get('start_palms') in ('toward the signer', 'up'), f"reading: {seen.get('start_palms')}"),
            'lower_drop_min_m': measured(all(h['drop_m'][0] >= c['lower_drop_min_m'] for h in hands.values()), seen.get('movement') == 'lowered_together',
                                         'drop from the highest point to the end window ' + ', '.join(f"{h['drop_m'][0]:.3f} to {h['drop_m'][1]:.3f} m"
                                                                                                        for h in hands.values())),
            'end_z_max_m': measured(all(h['end_z_m'][1] <= c['end_z_max_m'] for h in hands.values()), seen.get('end_height') in ('stomach', 'abdomen'),
                                    'palm centres ' + ', '.join(f"{h['end_z_m'][0]:+.3f} to {h['end_z_m'][1]:+.3f} m" for h in hands.values())
                                    + ' from the shoulder line in the end window'),
            'together_max_m': measured(apart <= c['together_max_m'], seen.get('symmetric') is True, f'heights at most {apart:.3f} m apart while lowering'),
            'lower_vertical_dominance_min': measured(
                all(h['sideways_forward_over_drop_max'] * c['lower_vertical_dominance_min'] <= 1. for h in hands.values()),
                seen.get('movement') == 'lowered_together',
                'sideways and forward change at most ' + ', '.join(f"{h['sideways_forward_over_drop_max']:.2f}" for h in hands.values()) + ' of the drop'),
            'lower_max_s': met(0. < seen.get('lowering_s', 0.) <= c['lower_max_s'], f"{seen.get('lowering_s')} s, bound {c['lower_max_s']} s"),
            'palms_up_at_the_end': met(seen.get('end_palms') == 'up'),
            'end_held': met(seen.get('end_hold_s', 0.) > 0., f"{seen.get('end_hold_s')} s"),
            'palm_carry_axis, palm_carry_min, palm_up_min, location_box_body_m': (
                'THRESHOLDS_FROM_THE_FORM_AND_ROBOT_GEOMETRY: the retarget does not reproduce the turn of the forearms, so the palm '
                'directions come from the source frames; the box follows the G1 trunk and arms'),
        }
        frames = [{'source_frame': s, **{side: {'palm_center_body_m': r['palm_center_body_m'], 'palm_normal_body': r['palm_normal_body']}
                                         for side, r in (('right', row), ('left_mirrored', row['left']))}}
                  for row, s in zip(rows, source_frames) if any(first <= s <= last for k in ('start_frames', 'lowering_frames', 'end_frames')
                                                                for first, last in reading[k])]
        active = None
    elif family == 'two_hand_wrist_cross':
        held = window('contact_frames')
        flip = np.array([1., -1., 1.])  # a left-hand measurement is a mirror image: y negated back
        wrists = {s: np.array([r['wrists_body_m'][s] for r in held], float) for s in ('right', 'left')}
        apart = np.linalg.norm(wrists['right'] - wrists['left'], axis=1)
        line = (wrists['right'] - wrists['left']) / apart[:, None]
        gap = np.array([r['wrists_gap_m'] for r in held], float)
        overlap = -min(r['hands_separation_m'] for r in held)
        facing = float(np.mean([float(np.asarray(r['left']['palm_normal_body'], float) * flip @ d) >= c['inner_side_min']
                                and float(np.asarray(r['palm_normal_body'], float) @ d) <= -c['inner_side_min'] for r, d in zip(held, line)]))
        angle = np.array([_angle(np.asarray(r['metacarpal_body'], float), np.asarray(r['left']['metacarpal_body'], float) * flip) for r in held])
        box, left = c['location_box_body_m'], wrists['left']
        inside = all(box[k][0] <= v <= box[k][1] for p in left for k, v in zip('xyz', p))
        summary.update(wrist_joint_distance_m=[float(apart.min()), float(apart.max())], wrists_gap_m=[float(gap.min()), float(gap.max())],
                       hands_overlap_max_m=float(overlap), inner_sides_facing=facing, hands_angle_rad=[float(angle.min()), float(angle.max())],
                       left_wrist_body_m={'min': left.min(axis=0).tolist(), 'max': left.max(axis=0).tolist()})
        status = {
            'two_handed': met(seen.get('two_handed') is True),
            f"handshape_{c['handshape']}": judged(held + [r['left'] for r in held], lambda r: HANDSHAPES[c['handshape']](r, c),
                                               seen.get('fingers_closed') is False, summary, 'handshape'),
            'wrists_together': measured(
                bool((gap <= c['contact_max_m']).all() and (apart <= c['wrist_joint_distance_max_m']).all()), seen.get('wrists_together') is True,
                f'the wrist joints stay {apart.min():.3f} to {apart.max():.3f} m apart, each on its own side, and the wrist bodies '
                f'{gap.min():.3f} to {gap.max():.3f} m apart; it does not reproduce the crossing (its hands overlap by up to '
                f'{overlap * 1000:.0f} mm instead)'),
            'inner_sides_together': ('MET' if facing >= MIN_FRACTION else
                                     met(seen.get('inner_sides_together') is True, f'retarget meets it in {facing:.0%} of the window frames')),
            'cross_min_rad': measured(bool(angle.min() >= c['cross_min_rad']), seen.get('hands_crossed') is True,
                                      f'the two hands point {angle.min():.2f} to {angle.max():.2f} rad apart'),
            'location_box_body_m': measured(inside, seen.get('location') in ('chest', 'abdomen'),
                                            f'the left wrist joint {left[:, 2].min():+.3f} to {left[:, 2].max():+.3f} m from the shoulder line, '
                                            f'{np.abs(left[:, 1]).min():.3f} to {np.abs(left[:, 1]).max():.3f} m from the midline'),
            'contact_hold_min_s': met(seen.get('contact_s', 0.) >= c['contact_hold_min_s'],
                                      f"{seen.get('contact_s')} s together, bound {c['contact_hold_min_s']} s"),
            'holds_min': met(seen.get('holds', 0) >= c['holds_min'], f"{seen.get('holds')} hold"),
            'which_wrist_lies_on_the_other_and_the_direction_of_the_fingers': (
                f"NOT_SCORED (reading: the forearms {seen.get('forearms')}, in front {seen.get('wrist_in_front')}; the G1 crosses its "
                'hands level, the right wrist on the left one)'),
            'contact_max_m, hands_penetration_max_m, wrist_joint_distance_max_m, rest_speed_max_m_s': (
                'THRESHOLDS_FROM_ROBOT_GEOMETRY: one camera does not give the distance between the wrists; the band is that of the '
                'hand-contact contracts, the joint distance that of two G1 wrists laid together'),
        }
        frames = [{'source_frame': s, 'wrists_body_m': row['wrists_body_m'], 'wrists_gap_m': row['wrists_gap_m'],
                   'hands_separation_m': row['hands_separation_m'],
                   **{side: {'palm_normal_body': r['palm_normal_body'], 'metacarpal_body': r['metacarpal_body']}
                      for side, r in (('right', row), ('left_mirrored', row['left']))}}
                  for row, s in zip(rows, source_frames) if any(first <= s <= last for first, last in reading['contact_frames'])]
        active = None
    else:
        keys = {'neutral_shake': ('sign_frames',), 'site_offer': ('contact_frames', 'turn_frames', 'offered_frames'),
                'site_carry': ('contact_frames', 'carry_frames', 'end_frames'),
                'point_stroke_down': ('contact_frames', 'stroke_frames', 'end_frames')}[family]
        span = [r for k in keys for r in window(k)]
        path = {side: float(np.linalg.norm(np.diff(centre([pick(r) for r in span]), axis=0), axis=1).sum())
                for side, pick in (('right', lambda r: r), ('left', lambda r: r['left']))}
        active = max(path, key=path.get)
        hand = (lambda r: r) if active == 'right' else (lambda r: r['left'])
        summary.update(active_hand_in_retarget=active, palm_centre_path_m=path)
        one = met(seen.get('one_handed') is True and not seen.get('two_handed'))
        if family == 'neutral_shake':
            w = [hand(r) for r in window('sign_frames')]
            p3 = centre(w)
            counted = _lateral_travel(p3, c['shake_lateral_dominance_min'])
            travel = {'counted_span_m': float(np.ptp(counted)), 'counted_reversals': _reversals(counted, c['shake_reversal_min_m']),
                      'unfiltered_sideways_range_m': float(np.ptp(p3[:, 1])), 'unfiltered_reversals': _reversals(p3[:, 1], c['shake_reversal_min_m']),
                      'palm_center_range_body_m': {k: [float(p3[:, i].min()), float(p3[:, i].max())] for i, k in enumerate('xyz')},
                      'body_clearance_min_m': float(min(r['body_clearance_m'] for r in w))}
            summary['side_to_side'] = travel
            status = {
                'one_handed': one,
                f"handshape_{c['handshape']}": judged(w, lambda r: HANDSHAPES[c['handshape']](r, c), seen.get('handshape') == c['handshape'],
                                                   summary, 'handshape'),
                'palm_up': judged(w, lambda r: r['palm_normal_body'][2] >= c['palm_up_min'], seen.get('palm') == 'up', summary, 'palm_up'),
                'location_in_front_of_the_abdomen': judged(w, lambda r: in_location(r, c), seen.get('height') in ('stomach', 'abdomen'),
                                                           summary, 'location'),
                'side_to_side_movement': measured(
                    travel['counted_span_m'] >= c['shake_amplitude_min_m'] and travel['counted_reversals'] >= c['shake_reversals_min'],
                    seen.get('movement') == 'side_to_side' and seen.get('reversals', 0) >= c['shake_reversals_min'],
                    f"{travel['counted_span_m']:.3f} m and {travel['counted_reversals']} reversals counted with dominance "
                    f"{c['shake_lateral_dominance_min']}; unfiltered sideways range {travel['unfiltered_sideways_range_m']:.3f} m with "
                    f"{travel['unfiltered_reversals']} reversals (the frame-to-frame noise of the retarget in height and depth is as large as "
                    'its sideways steps)'),
                'shake_run_min_s': met(seen.get('sign_s', 0.) >= c['shake_run_min_s'], f"{seen.get('sign_s')} s at the stomach, bound {c['shake_run_min_s']} s"),
                'clear_of_the_body': measured(travel['body_clearance_min_m'] >= c['no_contact_clearance_min_m'], seen.get('contact') is False,
                                              f"body clearance at least {travel['body_clearance_min_m']:.3f} m"),
            }
            frames_rows = w
        elif family == 'point_stroke_down':
            at, end = [hand(r) for r in window('contact_frames')], [hand(r) for r in window('end_frames')]
            tip = lambda rs: np.array([r['hand_points_body_m'][c['contact_point']] for r in rs], float)
            top = tip(at)[np.argmax(tip(at)[:, 2])]
            drop, side = top[2] - tip(end)[:, 2], np.abs(tip(end)[:, 1] - top[1])
            lowered = {'point_drop_m': [float(drop.min()), float(drop.max())], 'sideways_m': [float(side.min()), float(side.max())],
                       'sideways_over_drop_max': float((side / drop).max()),
                       'point_in_front_of_the_site_m': [float(min(r['site_offsets'][c['contact_site']][c['contact_point']]['normal_m'] for r in at)),
                                                        float(max(r['site_offsets'][c['contact_site']][c['contact_point']]['normal_m'] for r in at))]}
            summary['lowered'] = lowered
            status = {
                'one_handed': one,
                f"handshape_{c['handshape']}": judged(at + end, lambda r: HANDSHAPES[c['handshape']](r, c), seen.get('handshape') in ('1', 'H', 'V'),
                                                   summary, 'handshape'),
                f"{c['contact_point']}_at_the_eye": met(
                    seen.get('contact') is True and 'eye' in str(seen.get('start_site')),
                    f"reading: {seen.get('point_on_site')} at the {seen.get('start_site')}; the retarget holds the point "
                    f"{lowered['point_in_front_of_the_site_m'][0]:.2f} m in front of the site, it does not reproduce contact"),
                'contact_min_s': met(seen.get('contact_s', 0.) >= c['contact_min_s'], f"{seen.get('contact_s')} s at the eye, bound {c['contact_min_s']} s"),
                'stroke_drop_min_m': measured(drop.min() >= c['stroke_drop_min_m'], seen.get('movement') == 'down_the_cheek',
                                              f"the point {drop.min():.3f} to {drop.max():.3f} m below its highest position at the eye"),
                'stroke_lateral_dominance_min': measured(lowered['sideways_over_drop_max'] * c['stroke_lateral_dominance_min'] <= 1.,
                                                         seen.get('movement') == 'down_the_cheek',
                                                         f"sideways change at most {lowered['sideways_over_drop_max']:.2f} of the drop"),
                'stroke_max_s': met(0. < seen.get('stroke_s', 0.) <= c['stroke_max_s'], f"{seen.get('stroke_s')} s, bound {c['stroke_max_s']} s"),
                'second_eye_and_middle_finger_of_the_dictionary_entry': (
                    f"NOT_SCORED (reading: {seen.get('eyes_touched')} eye touched, middle finger {seen.get('middle_finger')})"),
                'contact_normal_band_m, contact_lateral_max_m': (
                    'THRESHOLDS_FROM_ROBOT_GEOMETRY: one camera does not give the distance of the fingertip from the face; the band is '
                    'that of the one-site contact signs on the G1 head'),
            }
            frames_rows = at + end
        elif family == 'site_carry':
            at, end = [hand(r) for r in window('contact_frames')], [hand(r) for r in window('end_frames')]
            lay, out = centre(at), centre(end)
            tip = lambda rs: np.array([r['hand_points_body_m'][c['contact_point']] for r in rs], float)
            moved = np.linalg.norm(tip(end) - tip(at).mean(axis=0), axis=1)
            rise = out[:, 2] - lay[-1, 2]
            thumb = lambda r: r['hand_points_body_m']['thumb_tip'][2] - r['palm_center_body_m'][2]
            carried = {'point_travel_m': [float(moved.min()), float(moved.max())], 'palm_centre_rise_m': [float(rise.min()), float(rise.max())],
                       'thumb_above_palm_m': {'contact': [float(min(map(thumb, at))), float(max(map(thumb, at)))],
                                              'end': [float(min(map(thumb, end))), float(max(map(thumb, end)))]},
                       'point_in_front_of_the_site_m': [float(min(r['site_offsets'][c['contact_site']][c['contact_point']]['normal_m'] for r in at)),
                                                        float(max(r['site_offsets'][c['contact_site']][c['contact_point']]['normal_m'] for r in at))]}
            summary['carried'] = carried
            status = {
                'one_handed': one,
                f"handshape_{c['handshape']}": judged(at + end, lambda r: HANDSHAPES[c['handshape']](r, c), seen.get('handshape') == c['handshape'],
                                                   summary, 'handshape'),
                f"{c['contact_point']}_on_the_{c['contact_site']}": met(
                    seen.get('contact') is True and c['contact_site'] in str(seen.get('start_site')),
                    f"reading: {seen.get('point_on_site')} at the {seen.get('start_site')}; the retarget holds the point "
                    f"{carried['point_in_front_of_the_site_m'][0]:.2f} m in front of the site, it does not reproduce contact"),
                'thumb_up_at_the_site': judged(at, lambda r: thumb(r) >= c['thumb_up_min_m'], seen.get('thumb') == 'up', summary, 'thumb_up_at_the_site'),
                'contact_min_s': met(seen.get('contact_s', 0.) >= c['contact_min_s'], f"{seen.get('contact_s')} s at the chin, bound {c['contact_min_s']} s"),
                'carry_min_m': measured(moved.min() >= c['carry_min_m'], seen.get('movement') == 'carried_away',
                                        f"the point {moved.min():.3f} to {moved.max():.3f} m from where it lay"),
                'carry_rise_max_m': measured(rise.max() <= c['carry_rise_max_m'], seen.get('raised') is False,
                                             f"palm centre {rise.min():+.3f} to {rise.max():+.3f} m against its height at the end of the contact"),
                'thumb_up_when_carried': judged(end, lambda r: thumb(r) >= c['thumb_up_min_m'], seen.get('end_thumb') == 'up', summary, 'thumb_up_when_carried'),
                'carry_max_s': met(0. < seen.get('carry_s', 0.) <= c['carry_max_s'], f"{seen.get('carry_s')} s, bound {c['carry_max_s']} s"),
                'ends_carried': met(seen.get('end_hold_s', 0.) > 0., f"held {seen.get('end_hold_s')} s before the hand drops to rest"),
                'direction_of_the_carry': f"NOT_SCORED (reading: {seen.get('direction')}; the dictionary entry: down and forward)",
                'contact_normal_band_m, contact_lateral_max_m': (
                    'THRESHOLDS_FROM_ROBOT_GEOMETRY: one camera does not give the distance of the thumb tip from the chin; the band is that '
                    'of the one-site contact signs on the G1 chin site'),
            }
            frames_rows = at + end
        else:
            at, offered = [hand(r) for r in window('contact_frames')], [hand(r) for r in window('offered_frames')]
            lay, out = centre(at), centre(offered)
            gain = out[:, 0] - lay[:, 0].mean()
            side = np.linalg.norm(out[:, 1:] - lay[:, 1:].mean(axis=0), axis=1)
            carried = {'forward_gain_m': [float(gain.min()), float(gain.max())], 'side_and_height_change_m': [float(side.min()), float(side.max())],
                       'palm_centre_in_front_of_the_chest_site_m': [float(min(r['site_offsets'][c['contact_site']][c['contact_point']]['normal_m'] for r in at)),
                                                                    float(max(r['site_offsets'][c['contact_site']][c['contact_point']]['normal_m'] for r in at))]}
            summary['carried'] = carried
            travel_min = c['offer_forward_min_m'] - c['contact_normal_band_m'][1]  # from a palm on the site to the offered distance
            status = {
                'one_handed': one,
                f"handshape_{c['handshape']}": judged(at + offered, lambda r: HANDSHAPES[c['handshape']](r, c), seen.get('handshape') == c['handshape'],
                                                   summary, 'handshape'),
                f"palm_on_the_{c['contact_site']}": met(
                    seen.get('palm_on_site') is True and seen.get('contact') is True and c['contact_site'] in str(seen.get('start_site')),
                    f"reading: palm on the {seen.get('start_site')}; the retarget holds the palm {carried['palm_centre_in_front_of_the_chest_site_m'][0]:.2f} "
                    'm in front of the site, it does not reproduce contact'),
                'palm_toward_the_body_there': met(seen.get('palm_at_site') == 'toward the body'),
                'contact_min_s': met(seen.get('contact_s', 0.) >= c['contact_min_s'], f"{seen.get('contact_s')} s on the chest, bound {c['contact_min_s']} s"),
                'offer_forward_min_m': measured(gain.min() >= travel_min, seen.get('movement') == 'forward_palm_up',
                                                f"palm centre {gain.min():.3f} to {gain.max():.3f} m forward of where it lay; a palm on the site must "
                                                f"travel {travel_min:.3f} m to be offered"),
                'offer_lateral_max_m': measured(side.max() <= c['offer_lateral_max_m'], seen.get('end_height') == 'chest',
                                                f"{side.min():.3f} to {side.max():.3f} m to the side or in height"),
                'palm_up_when_offered': judged(offered, lambda r: r['palm_normal_body'][2] >= c['palm_up_min'], seen.get('end_palm') == 'up',
                                               summary, 'palm_up_when_offered'),
                'offer_max_s': met(0. < seen.get('offer_s', 0.) <= c['offer_max_s'], f"{seen.get('offer_s')} s, bound {c['offer_max_s']} s"),
                'ends_offered': met(seen.get('offered_hold_s', 0.) > 0., f"held {seen.get('offered_hold_s')} s before the hand drops to rest"),
                'circle_of_the_dictionary_entry': f"NOT_SCORED (reading: {seen.get('circle')}; the entry places a circle over the stomach)",
                'contact_normal_band_m, contact_lateral_max_m, palm_axis_min, palm_up_min': (
                    'THRESHOLDS_FROM_ROBOT_GEOMETRY: one camera gives neither the distance of the palm from the chest nor the palm angle; the '
                    'band is that of the one-site contact signs on the G1 chest site'),
            }
            frames_rows = at + offered
        frames = [{'palm_center_body_m': r['palm_center_body_m'], 'palm_normal_body': r['palm_normal_body'],
                   'finger_palmar_flexion_rad': {f: v['mcp_palmar_flexion_rad'] for f, v in r['fingers'].items()},
                   'finger_pip_flexion_rad': {f: v['pip_flexion_rad'] for f, v in r['fingers'].items()}} for r in frames_rows]
    status['final_stable_hold'] = NOT_APPLICABLE
    record = {
        'scope': 'Independent same-sign calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query_id, 'heldout_query_read': False,
        'calibration_sample': {k: reading[k] for k in ('sample_id', 'signer_id', 'gloss', 'variation_id', 'dictionary_entry')},
        'retarget': {'path': str(motion.relative_to(ROOT)), 'sha256': hashlib.sha256(motion.read_bytes()).hexdigest(),
                     'status': meta['overall_status'], 'offscreen_upper_target_frame_counts': meta['offscreen_upper_target_frame_counts'],
                     'measured_as': 'both hands, the left one as its mirror image' + (f'; active hand: {active}' if active else ''),
                     'limits': 'wrist positions fitted; the turn of the forearm and contact with the body are not reproduced'},
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'retarget_summary': summary, 'retarget_frames': frames, 'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()

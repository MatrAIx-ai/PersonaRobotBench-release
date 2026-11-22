"""Candidate authored ASL DRINK: Lifeprint general C version (drink-c.gif) only.

Right C hand is first held upright (thumb side up) below/in front of the authored
lower-front mouth-role shell proxy, makes one short upward approach that tips the
C toward the proxy, ends with the thumb pad at the proxy and holds. Y-hand
(alcohol), G-hand (shot) and drink-up/chug variants are excluded. The proxy is a
released robot-shell point, not human lips. No native recognition claim.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe, sha
from signing_digit_geometry_v8 import measure as digit_geometry
from signing_lower_front_region_v34 import mapping as mouth_mapping
from signing_collider_regions_v29 import world_point
from signing_shell_guard_v26 import ShellGuard
from signing_hand_body_guard_v1 import HandBodyGuard, __file__ as GUARD_MODULE
from signing_phases_v5 import phases
from signing_measured_v2 import unit

ROOT = Path(os.environ.get('PRB_RUNTIME_ROOT', Path(__file__).resolve().parents[1]))
BASE = ROOT / 'outputs/claims/full_plan_20261022'
BODY_MAP = BASE / 'body_surface_v8/mesh_map.json'
VISUAL_MAP = BASE / 'head_regions_v21/landmarks_candidate.json'
HAND_MAP = BASE / 'book_v7/hand_collision_map.json'
VERSION = 'ASL-DRINK-C-UPRIGHT-TO-MOUTH-TIP-CANDIDATE-39.0'
FINGERS = ['index', 'middle', 'ring', 'pinky']
T = dict(
    finger_curvature_deg=(35., 140.), finger_mcp_bend_rad=(.15, 1.3), fingertip_distal_min_span=.25,
    fingertip_palmar_min_span=.6, adjacent_fingertip_max_span=.55, thumb_tip_palmar_min_span=.6,
    thumb_tip_radial_span=(-.4, .9), index_above_thumb_distal_min_span=.25, aperture_span=(.4, 1.3),
    ready_thumb_side_up_min=.5, ready_drop_widths=(.15, .8), ready_lateral_max_widths=.6,
    ready_forward_widths=(-.1, .8), quiet_speed=.04, velocity_noise=.005, rise_widths=(.15, .8),
    approach_seconds=(.25, 3.), backtrack_max_widths=.05, mouth_gap_max_span=.15,
    final_finger_elevation_min_deg=30., tip_increase_min_deg=30., opening_toward_mouth_min=.3,
    left_displacement_max_widths=.05, pose_fraction_min=.95, final_hold_frames=3)


def observe(trace, v):
    series = base_observe(trace, v)
    mouth_map = mouth_mapping(BODY_MAP, VISUAL_MAP)
    body = json.loads(BODY_MAP.read_text())
    head = next(m for m in body['meshes'] if m['path'] == mouth_map['collision_mesh_path'])
    shell = ShellGuard(json.loads(HAND_MAP.read_text()), head)
    guard = HandBodyGuard()
    names = [Path(x).name for x in v['link_paths']]
    for raw, f in zip(trace, series):
        p = dict(zip(names, map(np.asarray, raw['link_positions_m'])))
        width = f['shoulder_width_m']
        left = unit(p['left_shoulder_pitch_link'] - p['right_shoulder_pitch_link'])
        up = np.asarray(f['head_center_m']) - p['pelvis']
        up = unit(up - left * (up @ left))
        axes = np.stack([unit(np.cross(left, up)), left, up])
        origin = p['right_index_PP']
        span = float(np.linalg.norm(origin - p['right_pinky_PP']))
        radial = unit(origin - p['right_pinky_PP'])
        distal = p['right_middle_PP'] - p['right_hand_C_MC']
        distal = unit(distal - radial * (distal @ radial))
        palmar = unit(np.cross(radial, distal))
        basis = np.stack([radial, distal, palmar])
        tips = {d: basis @ (p[f'right_{d}_fingertip'] - origin) / span for d in ['thumb'] + FINGERS}
        h = f['hands']['right']
        mcp = digit_geometry(raw, v)['right']
        lo, hi = T['finger_curvature_deg']
        mlo, mhi = T['finger_mcp_bend_rad']
        rlo, rhi = T['thumb_tip_radial_span']
        alo, ahi = T['aperture_span']
        aperture = float(np.linalg.norm(tips['thumb'] - tips['index']))
        adjacent = [float(np.linalg.norm(tips[a] - tips[b])) for a, b in zip(FINGERS, FINGERS[1:])]
        terms = dict(
            fingers_curved=all(lo <= h['digits'][d]['curvature_deg'] <= hi for d in FINGERS),
            fingers_mcp_bent=all(mlo <= mcp[d]['mcp_palmar_bend_rad'] <= mhi for d in FINGERS),
            fingertips_open_forward=all(tips[d][1] >= T['fingertip_distal_min_span'] and tips[d][2] >= T['fingertip_palmar_min_span'] for d in FINGERS),
            fingers_together=max(adjacent) <= T['adjacent_fingertip_max_span'],
            thumb_opposed_below=bool(tips['thumb'][2] >= T['thumb_tip_palmar_min_span'] and rlo <= tips['thumb'][0] <= rhi and tips['index'][1] - tips['thumb'][1] >= T['index_above_thumb_distal_min_span']),
            open_aperture=alo <= aperture <= ahi)
        mouth = world_point(raw, v, mouth_map)
        thumb = axes @ (p['right_thumb_fingertip'] - p['pelvis']) / width
        toward = unit(mouth - p['right_hand_C_MC'])
        h.update(drink_c_terms={k: bool(x) for k, x in terms.items()}, drink_c_shape=bool(all(terms.values())),
                 drink_tips_palm_span={k: x.tolist() for k, x in tips.items()}, drink_aperture_span=aperture,
                 drink_adjacent_tip_span=adjacent, drink_thumb_tip_body=thumb.tolist(),
                 drink_mouth_body=(axes @ (mouth - p['pelvis']) / width).tolist(),
                 drink_thumb_pad_gap_span=shell.point_gap(raw, v, 'right_thumb_elastomer', mouth) / span,
                 drink_radial_body=(axes @ radial).tolist(), drink_distal_body=(axes @ distal).tolist(),
                 drink_palmar_body=(axes @ palmar).tolist(), drink_palmar_toward_mouth=float(palmar @ toward),
                 drink_hand_span_m=span)
        g = guard.measure(raw, v)
        f['body_nonpenetration'] = bool(g['nonpenetration'])
        f['body_max_intersection_inradius_m'] = g['max_intersection_inradius_m']
    return series


def check(series):
    if len(series) < 15:
        raise ValueError('insufficient measured states')
    t = np.array([f['t'] for f in series], float)
    h = [f['hands']['right'] for f in series]
    thumb = np.array([x['drink_thumb_tip_body'] for x in h], float)
    mouth = np.array([x['drink_mouth_body'] for x in h], float)
    left = np.array([f['hands']['left']['palm_body'] for f in series], float)
    gap = np.array([x['drink_thumb_pad_gap_span'] for x in h], float)
    elevation = np.degrees(np.arcsin(np.clip([x['drink_distal_body'][2] for x in h], -1, 1)))
    if not all(np.isfinite(x).all() for x in [t, thumb, mouth, left, gap, elevation]) or not np.allclose(np.diff(t), 1 / 30, atol=1e-6):
        raise ValueError('finite 30fps measured geometry required')
    good = np.array([x['drink_c_shape'] for x in h])
    clear = np.array([f['body_nonpenetration'] for f in series])
    quiet = np.linalg.norm(np.diff(thumb, axis=0), axis=1) / np.diff(t) + T['velocity_noise'] <= T['quiet_speed']
    delta = thumb - mouth
    dlo, dhi = T['ready_drop_widths']
    flo, fhi = T['ready_forward_widths']
    ready_pose = (good & np.array([x['drink_radial_body'][2] >= T['ready_thumb_side_up_min'] for x in h])
                  & (-delta[:, 2] >= dlo) & (-delta[:, 2] <= dhi) & (np.abs(delta[:, 1]) <= T['ready_lateral_max_widths'])
                  & (delta[:, 0] >= flo) & (delta[:, 0] <= fhi))
    phase = phases(t, thumb[:, [0, 2, 1]], ready_pose)
    ready = phase['ready_frame']
    terms = dict(stationary_upright_c_ready_below_mouth=ready is not None)
    result = dict(version=VERSION, authored_task_success='FAIL', general_linguistic_recognition='NOT_VALIDATED',
                  source_persona_success='N/A', terms=terms, metrics=dict(phase=phase))
    runs = []
    if ready is not None:
        for run in phase['runs']:
            if runs and run['sign'] == runs[-1]['sign']:
                runs[-1]['last'] = run['last']
            else:
                runs.append(dict(run))
    single = ready is not None and [r['sign'] for r in runs] == [1]
    terms['c_handshape_maintained'] = bool(ready is not None and good[ready:].mean() >= T['pose_fraction_min'])
    terms['single_upward_approach'] = bool(single)
    if single:
        a, b = runs[0]['first'], runs[0]['last']
        rise = float(thumb[b, 2] - thumb[ready, 2])
        duration = float(t[b] - t[a])
        z = thumb[ready:, 2]
        backtrack = float(np.max(np.maximum.accumulate(z) - z))
        rlo, rhi = T['rise_widths']
        slo, shi = T['approach_seconds']
        terms.update(short_rise_to_mouth=rlo <= rise <= rhi, approach_duration=slo <= duration <= shi,
                     no_downward_backtrack=backtrack <= T['backtrack_max_widths'],
                     final_hold_after_approach=len(t) - 1 - b >= T['final_hold_frames'])
        result['metrics'].update(approach_onset_s=float(t[a]), approach_end_s=float(t[b]), rise_widths=rise,
                                 approach_seconds=duration, downward_backtrack_widths=backtrack)
    else:
        terms.update(short_rise_to_mouth=False, approach_duration=False, no_downward_backtrack=False,
                     final_hold_after_approach=False)
    tail = slice(len(t) - T['final_hold_frames'], len(t))
    terms['thumb_pad_at_mouth_proxy_final'] = bool(np.all(gap[tail] <= T['mouth_gap_max_span']))
    if ready is not None:
        terms['c_tipped_toward_mouth'] = bool(elevation[-1] >= T['final_finger_elevation_min_deg'] and elevation[-1] - elevation[ready] >= T['tip_increase_min_deg'])
        terms['left_hand_inactive'] = bool(np.max(np.linalg.norm(left[ready:] - left[ready], axis=1)) <= T['left_displacement_max_widths'])
        result['metrics'].update(ready_s=float(t[ready]), ready_finger_elevation_deg=float(elevation[ready]),
                                 ready_thumb_minus_mouth_widths=delta[ready].tolist(),
                                 ready_thumb_side_up=float(h[ready]['drink_radial_body'][2]),
                                 pose_fraction=float(good[ready:].mean()),
                                 left_max_displacement_widths=float(np.max(np.linalg.norm(left[ready:] - left[ready], axis=1))))
    else:
        terms['c_tipped_toward_mouth'] = False
        terms['left_hand_inactive'] = False
    terms['c_opening_toward_mouth_final'] = bool(all(x['drink_palmar_toward_mouth'] >= T['opening_toward_mouth_min'] for x in h[tail]))
    terms['final_c_quiet_hold'] = bool(good[tail].all() and quiet[-(T['final_hold_frames']):].all())
    terms['hand_head_torso_and_interhand_nonpenetration'] = bool(clear.all())
    result['metrics'].update(final_thumb_pad_gap_span=gap[tail].tolist(), final_finger_elevation_deg=float(elevation[-1]),
                             final_palmar_toward_mouth=float(h[-1]['drink_palmar_toward_mouth']),
                             final_aperture_span=float(h[-1]['drink_aperture_span']),
                             merged_runs=runs, max_intersection_inradius_m=float(max(f['body_max_intersection_inradius_m'] for f in series)))
    result['terms'] = {k: bool(x) for k, x in terms.items()}
    if all(result['terms'].values()):
        result['authored_task_success'] = 'PASS*'
    return result


def evaluate(run, out):
    run, out = Path(run), Path(out)
    v = json.loads((run / 'verification.json').read_text())
    if v['status'] != 'EXECUTED' or v['pose_updates_after_reset'] != 0:
        raise ValueError('physical execution failure')
    if v['mode'] == 'astra':
        row = next(r for r in json.loads((ROOT / 'motion_player/index.json').read_text())['samples'] if r['number'] == v['clip'])
        if row['dataset'] != 'wlasl' or row['action'] != 'drink':
            raise ValueError('wrong language/class')
    trace = json.loads((run / 'trace.json').read_text())
    series = observe(trace, v)
    r = check(series)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'timeseries.json').write_text(json.dumps(series, allow_nan=False))
    r.update(checker_sha256=sha(__file__), phase_module_sha256=sha(Path(__file__).with_name('signing_phases_v5.py')),
             body_guard_sha256=sha(GUARD_MODULE), mouth_proxy_module_sha256=sha(Path(__file__).with_name('signing_lower_front_region_v34.py')),
             trace_sha256=sha(run / 'trace.json'), verification_sha256=sha(run / 'verification.json'),
             timeseries_sha256=sha(out / 'timeseries.json'))
    (out / 'result.json').write_text(json.dumps(r, indent=2))
    return r


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    r = evaluate(a.run, a.out)
    print(r['authored_task_success'], json.dumps(r['terms']))

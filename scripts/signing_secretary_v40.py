"""Candidate authored ASL SECRETARY: Lifeprint recommended general version (secretary-3.gif).

Full ordered source sequence on the robot: right writing grip (thumb/index pinch, other
fingers folded) held quietly at the authored mouth-role shell proxy; the grip moves to and
touches the palm of the left flat upright hand (palm facing right) which stays put while it
is written on; the grip departs from the palm; then the right hand opens flat and both flat
hands, palms facing each other, move down together once (agent/person phase) and hold.
K/U/ear/P versions and typing shortcuts are excluded. Proxies are robot shell points, not
human lips. No native recognition claim.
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
from signing_surface_queries_v10 import SurfaceQueries
from signing_pair_contact_v33 import PairContact
from signing_hand_body_guard_v1 import HandBodyGuard, __file__ as GUARD_MODULE
from signing_phases_v5 import phases
from signing_measured_v2 import unit

ROOT = Path(os.environ.get('PRB_RUNTIME_ROOT', Path(__file__).resolve().parents[1]))
BASE = ROOT / 'outputs/claims/full_plan_20261022'
BODY_MAP = BASE / 'body_surface_v8/mesh_map.json'
VISUAL_MAP = BASE / 'head_regions_v21/landmarks_candidate.json'
HAND_MAP = BASE / 'book_v7/hand_collision_map.json'
VERSION = 'ASL-SECRETARY-MOUTH-GRIP-PALM-WRITE-AGENT-DOWN-CANDIDATE-40.0'
FINGERS = ['index', 'middle', 'ring', 'pinky']
PALM_SIDE = ['hand_C_MC'] + [f'{d}_{x}' for d in FINGERS for x in ['PP', 'MP']]
GRIP_PARTS = ['index_elastomer', 'thumb_elastomer']
FAR_SPANS = 99.  # reported when the pinch midpoint is >12 cm from the left palm core (surface query skipped)
SAME_HAND_PAIRS = [('thumb_elastomer', 'index_elastomer'), ('thumb_elastomer', 'index_DP'), ('thumb_DP', 'index_elastomer'), ('thumb_DP', 'index_DP')]
T = dict(
    pinch_max_span=.35, index_curvature_min_deg=30., folded_curvature_min_deg=60., folded_reach_max=.75, folded_mcp_min_rad=.6,
    flat_curvature_max_deg=25., flat_reach_min=.9, flat_mcp_abs_max_rad=.25, adjacent_tip_max_span=.55,
    mouth_gap_max_span=.15, quiet_speed=.04, velocity_noise=.005, active_speed=.08, ready_frames=6,
    contact_gap_max_span=.15, left_palm_right_min_dot=.6, left_fingers_up_min_dot=.5, departure_gap_min_span=.6,
    left_still_during_writing_max_widths=.1, contact_after_onset_s=(.2, 8.), grip_fraction_min=.95,
    no_mouth_return_gap_min_span=.5, facing_min_dot=.6, opposed_normals_max_dot=-.5, agent_separation_min_widths=.3,
    descent_widths=(.25, 1.2), descent_seconds=(.25, 3.), onset_sync_s=.15, end_sync_s=.2, extent_ratio_max=2.,
    upward_backtrack_max_widths=.05, agent_pose_fraction_min=.9, final_hold_frames=3)


def shape_terms(h, mcp, tips, span):
    folded = all(h['digits'][d]['curvature_deg'] >= T['folded_curvature_min_deg'] and h['digits'][d]['reach_ratio'] <= T['folded_reach_max']
                 and mcp[d]['mcp_palmar_bend_rad'] >= T['folded_mcp_min_rad'] for d in ['middle', 'ring', 'pinky'])
    grip = dict(pinch_closed=float(np.linalg.norm(tips['thumb'] - tips['index'])) <= T['pinch_max_span'],
                index_flexed=h['digits']['index']['curvature_deg'] >= T['index_curvature_min_deg'], others_folded=folded)
    adjacent = max(float(np.linalg.norm(tips[a] - tips[b])) for a, b in zip(FINGERS, FINGERS[1:]))
    flat = all(h['digits'][d]['curvature_deg'] <= T['flat_curvature_max_deg'] and h['digits'][d]['reach_ratio'] >= T['flat_reach_min']
               and abs(mcp[d]['mcp_palmar_bend_rad']) <= T['flat_mcp_abs_max_rad'] for d in FINGERS) and adjacent <= T['adjacent_tip_max_span']
    return grip, bool(flat)


def observe(trace, v):
    series = base_observe(trace, v)
    mouth_map = mouth_mapping(BODY_MAP, VISUAL_MAP)
    body = json.loads(BODY_MAP.read_text())
    hand_map = json.loads(HAND_MAP.read_text())
    head = next(m for m in body['meshes'] if m['path'] == mouth_map['collision_mesh_path'])
    shell = ShellGuard(hand_map, head)
    surface = SurfaceQueries(hand_map)
    pair = PairContact(hand_map)
    guard = HandBodyGuard()
    names = [Path(x).name for x in v['link_paths']]
    for raw, f in zip(trace, series):
        p = dict(zip(names, map(np.asarray, raw['link_positions_m'])))
        width = f['shoulder_width_m']
        left = unit(p['left_shoulder_pitch_link'] - p['right_shoulder_pitch_link'])
        up = np.asarray(f['head_center_m']) - p['pelvis']
        up = unit(up - left * (up @ left))
        axes = np.stack([unit(np.cross(left, up)), left, up])
        mcp_all = digit_geometry(raw, v)
        frames = {}
        for side in ['left', 'right']:
            origin = p[side + '_index_PP']
            span = float(np.linalg.norm(origin - p[side + '_pinky_PP']))
            radial = unit(origin - p[side + '_pinky_PP'])
            distal = p[side + '_middle_PP'] - p[side + '_hand_C_MC']
            distal = unit(distal - radial * (distal @ radial))
            palmar = unit(np.cross(radial, distal)) * (-1 if side == 'left' else 1)
            basis = np.stack([radial, distal, palmar])
            tips = {d: basis @ (p[f'{side}_{d}_fingertip'] - origin) / span for d in ['thumb'] + FINGERS}
            h = f['hands'][side]
            grip, flat = shape_terms(h, mcp_all[side], tips, span)
            frames[side] = dict(origin=origin, span=span, basis=basis, palm=p[side + '_hand_C_MC'])
            h.update(sec_grip_terms={k: bool(x) for k, x in grip.items()}, sec_grip=bool(all(grip.values())), sec_flat=flat,
                     sec_palm_body=(axes @ (p[side + '_hand_C_MC'] - p['pelvis']) / width).tolist(),
                     sec_palmar_body=(axes @ palmar).tolist(), sec_distal_body=(axes @ distal).tolist(),
                     sec_pinch_span=float(np.linalg.norm(tips['thumb'] - tips['index'])), sec_hand_span_m=span)
        r, l = f['hands']['right'], f['hands']['left']
        pinch = (p['right_index_fingertip'] + p['right_thumb_fingertip']) / 2
        r['sec_pinch_body'] = (axes @ (pinch - p['pelvis']) / width).tolist()
        mouth = world_point(raw, v, mouth_map)
        r['sec_mouth_gap_span'] = min(shell.point_gap(raw, v, 'right_' + g, mouth) for g in GRIP_PARTS) / frames['right']['span']
        gaps = []
        lpalm = frames['left']['palm']
        if np.linalg.norm(pinch - lpalm) <= .12:
            for g in GRIP_PARTS:
                for s in PALM_SIDE:
                    gaps.append(surface.pair(raw, v, 'right_' + g, 'left_' + s)['gap_m'])
        r['sec_left_palm_gap_span'] = (min(gaps) / frames['left']['span']) if gaps else FAR_SPANS
        r['sec_pinch_left_palmar_span'] = float(frames['left']['basis'][2] @ (pinch - frames['left']['origin']) / frames['left']['span'])
        same = [pair.measure(raw, v, 'right_' + a, 'right_' + b) for a, b in SAME_HAND_PAIRS]
        r['sec_same_hand_grip_nonpenetration'] = bool(all(x['nonpenetration'] for x in same))
        r['sec_same_hand_max_inradius_m'] = max(x['signed_intersection_inradius_m'] for x in same)
        delta = frames['left']['palm'] - frames['right']['palm']
        u = unit(delta)
        nr, nl = axes @ (frames['right']['basis'][2]), axes @ (frames['left']['basis'][2])
        f['sec_facing'] = dict(right_toward_left=float(frames['right']['basis'][2] @ u), left_toward_right=float(frames['left']['basis'][2] @ -u),
                               normals_dot=float(nr @ nl), lateral_separation_widths=float(abs((axes @ delta)[1]) / width))
        g = guard.measure(raw, v)
        f['body_nonpenetration'] = bool(g['nonpenetration'])
        f['body_max_intersection_inradius_m'] = g['max_intersection_inradius_m']
    return series


def runs_after(t, position, start, axis=2):
    """Exact replica of the frozen phase5 run loop (signing_phases_v5): direction/activity from the vertical
    velocity component (|v|-noise>0.08), run end on 3D quiet speed (speed+noise<=0.04), from a given start frame."""
    velocity = np.diff(np.asarray(position, float), axis=0) / np.diff(t)[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    runs, current = [], None
    for i in range(start, len(velocity)):
        direction = 1 if velocity[i, axis] > 0 else -1
        active = abs(velocity[i, axis]) - T['velocity_noise'] > T['active_speed']
        quiet = speed[i] + T['velocity_noise'] <= T['quiet_speed']
        if current is None:
            if active:
                current = dict(sign=direction, first=i, last=i + 1)
                runs.append(current)
        elif active and direction != current['sign']:
            current = dict(sign=direction, first=i, last=i + 1)
            runs.append(current)
        elif quiet:
            current = None
        else:
            current['last'] = i + 1
    merged = []
    for run in runs:
        if merged and merged[-1]['sign'] == run['sign']:
            merged[-1]['last'] = run['last']
        else:
            merged.append(dict(run))
    return merged


def check(series):
    if len(series) < 15:
        raise ValueError('insufficient measured states')
    t = np.array([f['t'] for f in series], float)
    R = [f['hands']['right'] for f in series]
    L = [f['hands']['left'] for f in series]
    pinch = np.array([x['sec_pinch_body'] for x in R], float)
    pr = np.array([x['sec_palm_body'] for x in R], float)
    pl = np.array([x['sec_palm_body'] for x in L], float)
    mouth_gap = np.array([x['sec_mouth_gap_span'] for x in R], float)
    palm_gap = np.array([x['sec_left_palm_gap_span'] for x in R], float)
    if not all(np.isfinite(x).all() for x in [t, pinch, pr, pl, mouth_gap, palm_gap]) or not np.allclose(np.diff(t), 1 / 30, atol=1e-6):
        raise ValueError('finite 30fps measured geometry required')
    grip = np.array([x['sec_grip'] for x in R])
    flat_r = np.array([x['sec_flat'] for x in R])
    flat_l = np.array([x['sec_flat'] for x in L])
    left_base = flat_l & np.array([-x['sec_palmar_body'][1] >= T['left_palm_right_min_dot'] and x['sec_distal_body'][2] >= T['left_fingers_up_min_dot'] for x in L])
    fac = [f['sec_facing'] for f in series]
    agent = flat_r & flat_l & np.array([x['right_toward_left'] >= T['facing_min_dot'] and x['left_toward_right'] >= T['facing_min_dot']
                                         and x['normals_dot'] <= T['opposed_normals_max_dot'] and x['lateral_separation_widths'] >= T['agent_separation_min_widths'] for x in fac])
    clear = np.array([f['body_nonpenetration'] for f in series])
    same = np.array([x['sec_same_hand_grip_nonpenetration'] for x in R])
    quiet_r = np.linalg.norm(np.diff(pr, axis=0), axis=1) / np.diff(t) + T['velocity_noise'] <= T['quiet_speed']
    quiet_l = np.linalg.norm(np.diff(pl, axis=0), axis=1) / np.diff(t) + T['velocity_noise'] <= T['quiet_speed']
    phase = phases(t, pinch[:, [0, 2, 1]], grip & (mouth_gap <= T['mouth_gap_max_span']))
    onset = phase['ready_frame']
    terms = dict(quiet_grip_at_mouth_proxy_onset=onset is not None)
    result = dict(version=VERSION, authored_task_success='FAIL', general_linguistic_recognition='NOT_VALIDATED', source_persona_success='N/A',
                  terms=terms, metrics=dict(onset_phase=phase))
    contact = depart = start = None
    if onset is not None:
        ok = (palm_gap <= T['contact_gap_max_span']) & grip & left_base & np.array([x['sec_pinch_left_palmar_span'] >= 0 for x in R])
        contact = next((i for i in range(onset + 1, len(t)) if ok[i]), None)
    if contact is not None:
        depart = next((i for i in range(contact + 1, len(t)) if palm_gap[i] >= T['departure_gap_min_span'] and grip[i]), None)
    agent_phase = None
    if depart is not None:
        # Agent start = first six-frame quiet window (frozen phase5 detector on the right palm, left palm also
        # quiet) with both hands flat, facing and apart, strictly after the grip departure. The transition into
        # the agent pose (source frames 6-7) is not counted as a stroke; every later run of either hand counts.
        left_quiet_frame = np.r_[quiet_l[0], quiet_l[:-1] & quiet_l[1:], quiet_l[-1]]
        mask = agent & left_quiet_frame
        mask[:depart + 1] = False
        agent_phase = phases(t, pr[:, [0, 2, 1]], mask)
        start = agent_phase['ready_frame']
    clo, chi = T['contact_after_onset_s']
    terms['grip_touches_left_upright_palm'] = bool(contact is not None and clo <= t[contact] - t[onset] <= chi)
    terms['grip_departs_from_palm'] = depart is not None
    terms['grip_maintained_mouth_to_departure'] = bool(depart is not None and grip[onset:depart + 1].mean() >= T['grip_fraction_min'])
    terms['left_palm_still_while_written_on'] = bool(depart is not None and np.max(np.linalg.norm(pl[contact:depart + 1] - pl[contact], axis=1)) <= T['left_still_during_writing_max_widths'])
    terms['no_return_to_mouth_after_contact'] = bool(contact is not None and np.all(mouth_gap[contact:] >= T['no_mouth_return_gap_min_span']))
    terms['no_second_palm_contact'] = bool(depart is not None and np.all(palm_gap[depart:] > T['contact_gap_max_span']))
    terms['bilateral_flat_palms_facing_quiet_after_writing'] = start is not None
    metrics = result['metrics']
    descent_ok = False
    if start is not None:
        rr = []
        for run in agent_phase['runs']:
            if rr and rr[-1]['sign'] == run['sign']:
                rr[-1]['last'] = run['last']
            else:
                rr.append(dict(run))
        rl = runs_after(t, pl, start)
        metrics.update(agent_start_s=float(t[start]), right_runs=rr, left_runs=rl, agent_phase=agent_phase)
        one = [x['sign'] for x in rr] == [-1] and [x['sign'] for x in rl] == [-1]
        terms['one_bilateral_downward_movement'] = bool(one)
        if one:
            a1, b1, a2, b2 = rr[0]['first'], rr[0]['last'], rl[0]['first'], rl[0]['last']
            ext = [float(pr[start, 2] - pr[b1, 2]), float(pl[start, 2] - pl[b2, 2])]
            dur = [float(t[b1] - t[a1]), float(t[b2] - t[a2])]
            dlo, dhi = T['descent_widths']
            slo, shi = T['descent_seconds']
            back = [float(np.max(z - np.minimum.accumulate(z))) for z in [pr[start:, 2], pl[start:, 2]]]
            terms.update(descent_extent=all(dlo <= x <= dhi for x in ext), descent_duration=all(slo <= x <= shi for x in dur),
                         descent_synchronous=bool(abs(t[a1] - t[a2]) <= T['onset_sync_s'] and abs(t[b1] - t[b2]) <= T['end_sync_s'] and min(ext) > 0 and max(ext) / min(ext) <= T['extent_ratio_max']),
                         no_upward_backtrack_after_agent_start=max(back) <= T['upward_backtrack_max_widths'],
                         agent_pose_maintained=bool(agent[start:].mean() >= T['agent_pose_fraction_min']),
                         final_hold_after_descent=bool(len(t) - 1 - max(b1, b2) >= T['final_hold_frames']))
            metrics.update(descent_extents_widths=ext, descent_seconds=dur, onset_difference_s=float(abs(t[a1] - t[a2])), end_difference_s=float(abs(t[b1] - t[b2])),
                           upward_backtrack_widths=back, agent_pose_fraction=float(agent[start:].mean()))
            descent_ok = True
    else:
        terms['one_bilateral_downward_movement'] = False
    if not descent_ok:
        terms.update(descent_extent=False, descent_duration=False, descent_synchronous=False, no_upward_backtrack_after_agent_start=False,
                     agent_pose_maintained=False, final_hold_after_descent=False)
    k = T['final_hold_frames']
    terms['final_bilateral_flat_facing_quiet_hold'] = bool(agent[-k:].all() and quiet_r[-k:].all() and quiet_l[-k:].all())
    terms['same_hand_grip_nonpenetration'] = bool(same.all())
    terms['hand_head_torso_and_interhand_nonpenetration'] = bool(clear.all())
    metrics.update(onset_s=float(t[onset]) if onset is not None else None, contact_s=float(t[contact]) if contact is not None else None,
                   departure_s=float(t[depart]) if depart is not None else None, min_mouth_gap_span=float(mouth_gap.min()),
                   min_left_palm_gap_span=float(palm_gap.min()), max_same_hand_inradius_m=float(max(x['sec_same_hand_max_inradius_m'] for x in R)),
                   max_intersection_inradius_m=float(max(f['body_max_intersection_inradius_m'] for f in series)))
    result['terms'] = {k2: bool(x) for k2, x in terms.items()}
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
        if row['dataset'] != 'wlasl' or row['action'] != 'secretary':
            raise ValueError('wrong language/class')
    trace = json.loads((run / 'trace.json').read_text())
    series = observe(trace, v)
    r = check(series)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'timeseries.json').write_text(json.dumps(series, allow_nan=False))
    r.update(checker_sha256=sha(__file__), phase_module_sha256=sha(Path(__file__).with_name('signing_phases_v5.py')),
             body_guard_sha256=sha(GUARD_MODULE), mouth_proxy_module_sha256=sha(Path(__file__).with_name('signing_lower_front_region_v34.py')),
             pair_contact_module_sha256=sha(Path(__file__).with_name('signing_pair_contact_v33.py')),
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

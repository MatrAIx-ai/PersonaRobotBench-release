"""Candidate sourced MEB AİLE (official AUTSL aile / class 8) authored robot manual form.

Selected variant: MEB TİD dictionary printed page 15 / PDF page 30 entry AİLE:
"Her iki el karın hizasında düz ve kıvrık, bilek içleri birbirine değecek şekilde,
bilekler birbirine dokundurulur." Both hands at abdomen level, flat-and-bent
(fingers together and bent, thumb open per the entry's handshape photo); the inner
(palmar) sides of the wrists are brought into contact once and the contact is held.

Robot anatomical proxies (released geometry, not human landmarks):
* inner wrist = palmar half of the released G1 wrist_yaw_link convexHull collider
  (arm_surface_v17, PhysX approximation convexHull); mount19 maps wrist -Z to the
  Sharpa palmar axis. The Sharpa palm-core proximal patch (v35) is not reachable
  without wrist-shell overlap because the shell protrudes ~7-9 mm further palmward.
* abdomen level = unchanged lower-torso mesh band of signing_tid_abdomen_v3 applied
  to each measured palm-core origin (the hand base at the wrist flange).
Contact is measured geometrically on actual collider hulls (gap and signed
intersection radius); penetration is never accepted. Not force sensing, not native
TİD recognition, not original-recording reconstruction, no persona inference.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from signing_go_v3 import observe as base_observe
from signing_tid_v5 import LANDMARKS
from signing_measured_v2 import rotation, sha
from signing_digit_geometry_v8 import measure as digit_geometry
from signing_pair_contact_v33 import PairContact
from signing_hand_contact_v7 import HandMeshes
from signing_hand_body_guard_v1 import HandBodyGuard, intersection_radius
from signing_phases_v5 import READY_SPEED, ACTIVE_SPEED, VELOCITY_UNCERTAINTY, READY_FRAMES

ROOT = Path(os.environ.get('PRB_RUNTIME_ROOT', Path(__file__).resolve().parents[1]))
BASE = ROOT / 'outputs/claims/full_plan_20261022'
COMBINED_MAP = BASE / 'arm_surface_v17/combined_hand_arm_map.json'
ARM_MAP = BASE / 'arm_surface_v17/mesh_map.json'
BODY_MAP = BASE / 'body_surface_v8/mesh_map.json'
VERSION = 'TID-AILE-INNER-WRIST-CONTACT-41.0'
DIGITS = ['index', 'middle', 'ring', 'pinky']
THRESHOLDS = dict(
    units='Positions in shoulder widths unless suffixed _m; seconds; degrees/radians as named.',
    finger_total_flexion_deg=[60.0, 170.0],
    finger_interphalangeal_curvature_max_deg=110.0,
    finger_reach_ratio_min=0.75,
    finger_radial_splay_range_max_rad=0.25,
    thumb_tip_radial_min_palmspan=0.5,
    thumb_tip_palmar_abs_max_palmspan=0.5,
    thumb_curvature_max_deg=45.0,
    abdomen_band_torso_frame='palm-core origin: z in [torso mesh minZ, minZ+0.5*(maxZ-minZ)], |y-centerY|<=0.75 width, x in [maxX-0.1 width, maxX+0.75 width] (signing_tid_abdomen_v3, unchanged)',
    contact_shell_gap_max_m=0.004,
    contact_palmar_depth_fraction_min=0.5,
    contact_palmar_facing_dot_min=0.5,
    ready_shell_gap_min_widths=0.2,
    release_shell_gap_widths=0.05,
    reopening_max_widths=0.05,
    ready_frames=READY_FRAMES,
    quiet_speed_plus_noise_max_widths_s=READY_SPEED,
    active_closing_speed_minus_noise_min_widths_s=ACTIVE_SPEED,
    velocity_noise_widths_s=VELOCITY_UNCERTAINTY,
    approach_duration_s=[0.25, 3.0],
    pose_fraction_min=0.95,
    final_hold_frames=READY_FRAMES,
    nonpenetration='All dense30fps measured convex hull pairs either hand-vs-head/torso and left-vs-right hand. Intersection inradius <=8*float32_eps*max(1,maxabsworldvertex). Actual collider geometry, not bounding boxes. Metric is not surface penetration depth.',
    forearm_nonpenetration='Class-specific extension for wrist contact: every dense 30fps frame, released G1 elbow/wrist_roll/wrist_pitch/wrist_yaw convexHull colliders (arm_surface_v17) of one side vs every hand and forearm hull of the other side, and each forearm hull vs head/torso hulls; the touching wrist_yaw pair itself must also not overlap. Same analytic float32 inradius bound.',
)


class ArmBodyGuard:
    """Released G1 forearm/wrist convexHull colliders versus enabled head/torso hulls."""

    def __init__(self):
        arm = json.loads(ARM_MAP.read_text())
        body = json.loads(BODY_MAP.read_text())
        self.meshes = []
        for m in arm['meshes']:
            self.add(m['points_local_m'], m['body'], 'arm')
        kinds = []
        for m in body['meshes']:
            if not m['collision_enabled']:
                continue
            part = Path(m['path']).name
            kind = 'torso' if part == 'torso_link' else 'head' if part.startswith('head_link') else None
            if kind:
                self.add(m['points_in_rigid_parent_m'], m['rigid_parent'], kind)
                kinds.append(kind)
        if sorted(kinds) != ['head', 'torso'] or len([m for m in self.meshes if m['kind'] == 'arm']) != 8:
            raise ValueError('eight released forearm hulls and enabled head/torso hulls required')

    def add(self, points, body, kind):
        points = np.asarray(points, float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
            raise ValueError('finite collider vertices required')
        hull = ConvexHull(points)
        self.meshes.append(dict(body=body, kind=kind, points=points[hull.vertices], planes=hull.equations))

    def measure(self, frame, v):
        names = [Path(x).name for x in v['link_paths']]
        p = dict(zip(names, map(np.asarray, frame['link_positions_m'])))
        R = dict(zip(names, map(rotation, frame['link_quaternions_wxyz'])))
        world = []
        for m in self.meshes:
            pts = m['points'] @ R[m['body']].T + p[m['body']]
            n = m['planes'][:, :3] @ R[m['body']].T
            world.append(dict(m, wp=pts, n=n, off=m['planes'][:, 3] - n @ p[m['body']], lo=pts.min(0), hi=pts.max(0)))
        eps = float(8 * np.finfo(np.float32).eps * max(1., max(abs(w['wp']).max() for w in world)))
        worst = 0.
        overlaps = []
        for a in world:
            if a['kind'] != 'arm':
                continue
            for b in world:
                if b['kind'] == 'arm':
                    continue
                if np.any(a['hi'] < b['lo'] - eps) or np.any(b['hi'] < a['lo'] - eps):
                    continue
                r = intersection_radius(a['n'], a['off'], b['n'], b['off'])
                worst = max(worst, r)
                if r > eps:
                    overlaps.append(dict(first=a['body'], second=b['kind'], intersection_inradius_m=r))
        return dict(nonpenetration=not overlaps, max_intersection_inradius_m=worst, numerical_uncertainty_m=eps, overlap_pairs=overlaps)


def _abdomen_bounds():
    landmarks = json.loads(LANDMARKS.read_text())
    mesh = next(x for x in landmarks['mesh_landmarks'] if x['path'].endswith('/torso_link/torso_link'))
    corners = np.asarray(mesh['bbox_corners_in_torso'], float)
    return corners.min(0), corners.max(0)


def _shell_geometry():
    arm = json.loads(ARM_MAP.read_text())
    out = {}
    for side in ['left', 'right']:
        pts = np.asarray(next(m for m in arm['meshes'] if m['body'] == side + '_wrist_yaw_link')['points_local_m'], float)
        out[side] = dict(center_local=pts[ConvexHull(pts).vertices].mean(0), palmar_extent_m=float(-pts[:, 2].min()))
        if not out[side]['palmar_extent_m'] > 0.01:
            raise ValueError('released wrist shell must extend on its palmar (-Z) side')
    return out


def observe(trace, v):
    series = base_observe(trace, v)
    names = [Path(x).name for x in v['link_paths']]
    lo, hi = _abdomen_bounds()
    shells = _shell_geometry()
    combined = json.loads(COMBINED_MAP.read_text())
    pair = PairContact(combined)
    bilateral = HandMeshes(combined)
    arm_body = ArmBodyGuard()
    guard = HandBodyGuard()
    for raw, f in zip(trace, series):
        p = dict(zip(names, map(np.asarray, raw['link_positions_m'])))
        R = dict(zip(names, map(rotation, raw['link_quaternions_wxyz'])))
        width = f['shoulder_width_m']
        mcp = digit_geometry(raw, v)
        Rt = R['torso_link']
        for side in ['left', 'right']:
            h = f['hands'][side]
            fingers = {}
            for d in DIGITS:
                bend = float(np.degrees(mcp[side][d]['mcp_palmar_bend_rad']))
                ip = float(h['digits'][d]['curvature_deg'])
                reach = float(h['digits'][d]['reach_ratio'])
                total = bend + ip
                fingers[d] = dict(total_flexion_deg=total, interphalangeal_curvature_deg=ip, reach_ratio=reach,
                                  ok=bool(60. <= total <= 170. and ip <= 110. and reach >= .75))
            splay = [mcp[side][d]['proximal_radial_splay_rad'] for d in DIGITS]
            thumb = h['thumb_tip_palm_span']
            thumb_ok = bool(thumb[0] >= .5 and abs(thumb[2]) <= .5 and h['digits']['thumb']['curvature_deg'] <= 45.)
            together = float(max(splay) - min(splay))
            h['aile_fingers'] = fingers
            h['aile_splay_range_rad'] = together
            h['aile_thumb_open'] = thumb_ok
            h['aile_shape_ok'] = bool(all(x['ok'] for x in fingers.values()) and together <= .25 and thumb_ok)
            local = Rt.T @ (p[side + '_hand_C_MC'] - p['torso_link'])
            h['aile_palm_torso_m'] = local.tolist()
            h['aile_abdomen'] = bool(lo[2] <= local[2] <= lo[2] + .5 * (hi[2] - lo[2])
                                     and abs(local[1] - (lo[1] + hi[1]) / 2) <= .75 * width
                                     and hi[0] - .1 * width <= local[0] <= hi[0] + .75 * width)
        contact = pair.measure(raw, v, 'left_wrist_yaw_link', 'right_wrist_yaw_link')
        closest = dict(left=np.asarray(contact['first_point_world_m']), right=np.asarray(contact['second_point_world_m']))
        centers = {s: p[s + '_wrist_yaw_link'] + R[s + '_wrist_yaw_link'] @ shells[s]['center_local'] for s in ['left', 'right']}
        depth = {}
        facing = {}
        local_points = {}
        for side, other in [('left', 'right'), ('right', 'left')]:
            Rw = R[side + '_wrist_yaw_link']
            q = Rw.T @ (closest[side] - p[side + '_wrist_yaw_link'])
            local_points[side] = q.tolist()
            depth[side] = float(-q[2] / shells[side]['palmar_extent_m'])
            towards = centers[other] - centers[side]
            facing[side] = float((Rw @ np.array([0., 0., -1.])) @ (towards / np.linalg.norm(towards)))
        hands = bilateral.measure(raw, v)
        arms = arm_body.measure(raw, v)
        common = guard.measure(raw, v)
        f['aile'] = dict(
            shell_gap_m=float(contact['gap_m']), shell_gap_widths=float(contact['gap_m'] / width),
            shell_intersection_inradius_m=float(contact['signed_intersection_inradius_m']),
            shell_nonpenetration=bool(contact['nonpenetration']),
            shell_closest_local_m=local_points, palmar_depth_fraction=depth, palmar_facing_dot=facing,
            forearm_hull_nonpenetration=bool(hands['inter_hand_nonpenetration'] and arms['nonpenetration']),
            forearm_max_intersection_inradius_m=float(max(hands['max_intersection_inradius_m'], arms['max_intersection_inradius_m'])),
            forearm_overlap_pairs=hands['overlap_pairs'] + arms['overlap_pairs'],
            common_guard_nonpenetration=bool(common['nonpenetration']),
            common_guard_max_intersection_inradius_m=float(common['max_intersection_inradius_m']),
            common_guard_overlap_pairs=common['overlap_pairs'])
    return series


def check(series):
    if len(series) < 15:
        raise ValueError('insufficient measured frames')
    t = np.asarray([f['t'] for f in series], float)
    palms = {s: np.asarray([f['hands'][s]['palm_body'] for f in series], float) for s in ['left', 'right']}
    gap_w = np.asarray([f['aile']['shell_gap_widths'] for f in series], float)
    gap_m = np.asarray([f['aile']['shell_gap_m'] for f in series], float)
    depth = np.asarray([[f['aile']['palmar_depth_fraction'][s] for s in ['left', 'right']] for f in series], float)
    facing = np.asarray([[f['aile']['palmar_facing_dot'][s] for s in ['left', 'right']] for f in series], float)
    if (not all(np.isfinite(x).all() for x in [t, gap_w, gap_m, depth, facing, *palms.values()])
            or any(x.shape != (len(t), 3) for x in palms.values()) or np.any(gap_w < 0) or np.any(gap_m < 0)
            or not np.allclose(np.diff(t), 1 / 30, atol=1e-6)):
        raise ValueError('finite nonnegative dense 30fps measured geometry required')
    shape = np.asarray([all(f['hands'][s]['aile_shape_ok'] for s in ['left', 'right']) for f in series], bool)
    abdomen = np.asarray([all(f['hands'][s]['aile_abdomen'] for s in ['left', 'right']) for f in series], bool)
    shell_clear = np.asarray([f['aile']['shell_nonpenetration'] for f in series], bool)
    forearm_clear = np.asarray([f['aile']['forearm_hull_nonpenetration'] for f in series], bool)
    common_clear = np.asarray([f['aile']['common_guard_nonpenetration'] for f in series], bool)
    clear = shell_clear & forearm_clear & common_clear
    pose = shape & abdomen
    region = (depth >= .5).all(axis=1)
    faces = (facing >= .5).all(axis=1)
    contact = (gap_m <= .004) & shell_clear & region & faces
    separated = gap_w >= .2
    dt = np.diff(t)
    quiet = np.ones(len(t) - 1, bool)
    for x in palms.values():
        quiet &= np.linalg.norm(np.diff(x, axis=0), axis=1) / dt + VELOCITY_UNCERTAINTY <= READY_SPEED
    closing = -np.diff(gap_w) / dt
    window = None
    for i in range(len(t) - READY_FRAMES + 1):
        j = i + READY_FRAMES - 1
        if (pose[i:j + 1] & separated[i:j + 1] & clear[i:j + 1]).all() and quiet[i:j].all():
            window = i
            break
    ready = None if window is None else window + READY_FRAMES - 1
    terms = dict(separated_quiescent_bilateral_ready=ready is not None)
    metrics = dict(ready_s=None if ready is None else float(t[ready]))
    first = None
    onsets = releases = 0
    if ready is not None:
        hits = np.flatnonzero(contact[ready + 1:])
        first = int(hits[0] + ready + 1) if len(hits) else None
        inside = False
        for i in range(ready + 1, len(t)):
            if not inside and contact[i]:
                inside = True
                onsets += 1
            elif inside and gap_w[i] > .05:
                inside = False
                releases += 1
    onset = None
    if first is not None:
        active = np.flatnonzero(closing[ready:first] - VELOCITY_UNCERTAINTY > READY_SPEED)
        onset = int(active[0] + ready) if len(active) else None
        approach = gap_w[ready:first + 1]
        reopen = float(np.max(approach - np.minimum.accumulate(approach)))
        duration = None if onset is None else float(t[first] - t[onset])
        terms.update(
            measured_closing_approach=bool(np.any(closing[ready:first] - VELOCITY_UNCERTAINTY > ACTIVE_SPEED)),
            single_closing_approach_without_reopening=reopen <= .05,
            approach_duration_bounded=duration is not None and .25 <= duration <= 3.,
            contact_held_to_end=bool(contact[first:].all()))
        metrics.update(first_contact_s=float(t[first]), approach_onset_s=None if onset is None else float(t[onset]),
                       approach_duration_s=duration, approach_reopening_widths=reopen,
                       ready_shell_gap_widths=float(gap_w[ready]))
    else:
        terms.update(measured_closing_approach=False, single_closing_approach_without_reopening=False,
                     approach_duration_bounded=False, contact_held_to_end=False)
    tail = slice(len(t) - READY_FRAMES, len(t))
    start = ready if ready is not None else 0
    terms.update(
        single_inner_wrist_contact_episode=bool(ready is not None and onsets == 1 and releases == 0),
        bilateral_curved_flat_open_thumb_shape=bool(ready is not None and shape[start:].mean() >= .95 and shape[tail].all()),
        both_hands_abdomen_level=bool(ready is not None and abdomen[start:].mean() >= .95
                                      and (first is None or abdomen[first:].all()) and abdomen[tail].all()),
        wrist_shells_touch_at_end=bool((gap_m[tail] <= .004).all() and shell_clear[tail].all()),
        inner_wrist_palmar_contact_region=bool(region[tail].all()),
        palmar_sides_facing=bool(faces[tail].all()),
        final_contact_quiet_hold=bool(contact[tail].all() and pose[tail].all() and quiet[len(t) - READY_FRAMES:].all()),
        forearm_wrist_hull_nonpenetration=bool(shell_clear.all() and forearm_clear.all()),
        hand_head_torso_and_interhand_nonpenetration=bool(common_clear.all()))
    metrics.update(contact_onsets_after_ready=onsets, releases_after_ready=releases,
                   final_shell_gap_m=float(gap_m[-1]), final_palmar_depth_fraction=depth[-1].tolist(),
                   final_palmar_facing_dot=facing[-1].tolist(),
                   pose_fraction_after_ready=None if ready is None else float(pose[ready:].mean()),
                   min_shell_gap_m=float(gap_m.min()),
                   max_shell_intersection_inradius_m=float(max(f['aile']['shell_intersection_inradius_m'] for f in series)),
                   max_forearm_intersection_inradius_m=float(max(f['aile']['forearm_max_intersection_inradius_m'] for f in series)),
                   max_common_guard_intersection_inradius_m=float(max(f['aile']['common_guard_max_intersection_inradius_m'] for f in series)))
    terms = {k: bool(x) for k, x in terms.items()}
    return dict(version=VERSION, authored_task_success='PASS*' if all(terms.values()) else 'FAIL',
                general_linguistic_recognition='NOT_VALIDATED', source_persona_success='N/A',
                terms=terms, metrics=metrics, thresholds=THRESHOLDS)


def evaluate(run, out):
    run, out = Path(run), Path(out)
    v = json.loads((run / 'verification.json').read_text())
    if v['status'] != 'EXECUTED' or v['pose_updates_after_reset'] != 0:
        raise ValueError('physical execution failure')
    if v['mode'] == 'astra':
        row = next(r for r in json.loads((ROOT / 'motion_player/index.json').read_text())['samples'] if r['number'] == v['clip'])
        if row['dataset'] != 'autsl' or row['action'] != 'family':
            raise ValueError('wrong language/class')
    trace = json.loads((run / 'trace.json').read_text())
    series = observe(trace, v)
    r = check(series)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'timeseries.json').write_text(json.dumps(series, allow_nan=False))
    r.update(checker_sha256=sha(__file__), phase_module_sha256=sha(Path(__file__).with_name('signing_phases_v5.py')),
             trace_sha256=sha(run / 'trace.json'), verification_sha256=sha(run / 'verification.json'),
             timeseries_sha256=sha(out / 'timeseries.json'), landmarks_sha256=sha(LANDMARKS),
             collider_map_sha256={str(p.relative_to(ROOT)): sha(p) for p in [COMBINED_MAP, ARM_MAP, BODY_MAP]})
    (out / 'result.json').write_text(json.dumps(r, indent=2))
    return r


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    r = evaluate(a.run, a.out)
    print(r['authored_task_success'], json.dumps(r['terms']))

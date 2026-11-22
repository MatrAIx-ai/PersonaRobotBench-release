"""Measured YES checker for the G1 + Sharpa adapter; not an ASL recognizer or persona classifier.

Every signal comes from measured rigid-body poses, never from commanded joint
targets. The frozen task contract records each threshold and its provenance.
"""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from components_sign_humanoid_kinematics import PALM_SKIN, PALM_SKIN_M, hand_frame

FINGERS4 = ('index', 'middle', 'ring', 'pinky')


def _rotation(pose):
    return Rotation.from_quat(np.asarray(pose['quaternion_wxyz'], float)[[1, 2, 3, 0]])


def _angle(u, v):
    return float(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1., 1.)))


def _segment_distance(p, a, b):
    s = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0., 1.)
    return float(np.linalg.norm(p - (a + s * (b - a))))


def _outline_distance(point, outline):
    """Signed 2D distance to a convex outline: negative inside."""
    poly = np.asarray(outline, float)
    edges = np.roll(poly, -1, axis=0) - poly
    lengths = np.maximum(np.einsum('ij,ij->i', edges, edges), 1e-12)
    s = np.clip(np.einsum('ij,ij->i', point - poly, edges) / lengths, 0., 1.)
    distance = float(np.min(np.linalg.norm(point - (poly + s[:, None] * edges), axis=1)))
    cross = edges[:, 0] * (point[1] - poly[:, 1]) - edges[:, 1] * (point[0] - poly[:, 0])
    inside = bool(np.all(cross >= 0) or np.all(cross <= 0))
    return -distance if inside else distance


def body_clearance(points, occupancy):
    """Smallest signed distance from hand points to the torso/head outline (torso frame)."""
    slices = occupancy['slices']
    heights = np.array([s['z_m'] for s in slices])
    best = np.inf
    for p in points:
        near = np.flatnonzero(np.abs(heights - p[2]) <= .05)
        if not len(near):  # far above or below the outline: use the nearest slice
            near = [int(np.argmin(np.abs(heights - p[2])))]
        for i in near:
            d = _outline_distance(p[:2], slices[i]['outline_xy_m'])
            dz = abs(heights[i] - p[2])
            if dz <= occupancy['step_m'] / 2:
                best = min(best, d)
            else:
                best = min(best, float(np.hypot(max(d, 0.), dz)))
    return float(best)


_HULLS = {}
HAND_POINTS = {'thumb_tip': 'right_thumb_fingertip', 'index_tip': 'right_index_fingertip', 'middle_tip': 'right_middle_fingertip',
               'palm': PALM_SKIN}


def hull_arrays(spec):
    key = id(spec['body_hulls'])
    if key not in _HULLS:
        _HULLS[key] = [np.asarray(rows, float) for rows in spec['body_hulls']['hulls'].values()]
    return _HULLS[key]


def hull_distance(points, hulls):
    """Signed distance bound from torso-frame points to the union of convex hulls; negative inside."""
    p = np.c_[np.atleast_2d(points), np.ones(len(np.atleast_2d(points)))]
    return np.min([np.max(p @ eq.T, axis=1) for eq in hulls], axis=0)


def contact_measurements(pos, torso, origin, spec):
    """Hand-point geometry against the convex-hull body and its contact sites."""
    hulls = hull_arrays(spec)
    to_torso = lambda p: torso.inv().apply(np.asarray(p) - pos['torso_link'])
    hand = [n for n, path in spec['links'].items() if path.startswith(spec.get('hand_root', '/World/Hand/'))]
    points = {k: torso.inv().apply(pos[v] - origin) for k, v in HAND_POINTS.items()}
    sites = {}
    for name, site in spec['contact_sites'].items():
        s, n = np.asarray(site['point_body_m']), np.asarray(site['normal_body'])
        sites[name] = {}
        for k in ('thumb_tip', 'index_tip', 'palm'):
            d = points[k] - s
            sites[name][k] = {'normal_m': float(d @ n), 'lateral_m': float(np.linalg.norm(d - (d @ n) * n))}
    return {'hand_points_body_m': {k: v.tolist() for k, v in points.items()},
            'hand_hull_distance_min_m': float(hull_distance(np.array([to_torso(pos[n]) for n in hand]), hulls).min()),
            'hand_point_hull_distance_m': {k: float(hull_distance(to_torso(pos[v]), hulls)[0]) for k, v in HAND_POINTS.items()},
            'site_offsets': sites}


_MIRRORED = {}


def mirror_spec(spec):
    """The two-hand scene seen in a mirror across the body's sagittal plane.

    Left and right link names swap, and the torso-frame body hulls and collider outline are
    reflected across their lateral axis. measurements() of a mirror_frame() with this spec measures
    the left hand as the right hand of the mirror-image robot, so the right-hand bounds apply
    unchanged. Reflection keeps distances, so the left hand's body clearance and penetration are
    exact. Contact sites are recomputed on the reflected body, so a named site lies on the measured
    hand's own side (the body is symmetric to within 0.5 mm at the sites).
    """
    kept = _MIRRORED.get(id(spec))
    if kept is not None and kept[0] is spec:
        return kept[1]
    swap = lambda n: 'left_' + n[6:] if n.startswith('right_') else 'right_' + n[5:] if n.startswith('left_') else n
    from components_sign_humanoid_scene import OPTIONAL_SITES, contact_sites
    extra = tuple(n for n in spec['contact_sites'] if n in OPTIONAL_SITES)  # the sites a contract added to its scene, if any
    hulls = {**spec['body_hulls'], 'hulls': {k: [[a, -b, c, d] for a, b, c, d in rows] for k, rows in spec['body_hulls']['hulls'].items()}}
    mirrored = {**{k: v for k, v in spec.items() if k not in ('two_hands', 'hand_hulls')}, 'hand_root': '/World/LeftHand/',
                'links': {swap(n): p for n, p in spec['links'].items()}, 'body_hulls': hulls,
                'body_occupancy': {**spec['body_occupancy'], 'slices': [{**s, 'outline_xy_m': [[x, -y] for x, y in s['outline_xy_m']]}
                                                                        for s in spec['body_occupancy']['slices']]},
                'contact_sites': contact_sites(hulls, np.asarray(spec['body_frame_origin_torso_m']) * [1., -1., 1.], extra)}
    _MIRRORED[id(spec)] = (spec, mirrored)  # keeps spec alive, so its id is not reused
    return mirrored


def mirror_frame(frame, spec):
    """The frame reflected across the plane through the shoulder midpoint normal to the torso's lateral axis.

    Positions are reflected; an orientation R becomes M R D (M the reflection, D flipping the link's own
    lateral axis), the pose of the mirror-image link.
    """
    links, bodies = spec['links'], frame['bodies']
    torso = _rotation(bodies[links['torso_link']])
    origin = np.mean([bodies[links[f'{s}_shoulder_pitch_link']]['position'] for s in ('left', 'right')], axis=0)
    n = torso.apply([0., 1., 0.])
    m, d = np.eye(3) - 2 * np.outer(n, n), np.diag([1., -1., 1.])
    mirrored = {path: {'position': (origin + m @ (np.asarray(b['position'], float) - origin)).tolist(),
                       'quaternion_wxyz': Rotation.from_matrix(m @ _rotation(b).as_matrix() @ d).as_quat()[[3, 0, 1, 2]].tolist()}
                for path, b in bodies.items()}
    return {**frame, 'bodies': mirrored}


def hands_gap(frame, spec):
    """Smallest distance between a right-hand and a left-hand rigid-body origin (two-hand scenes).

    The articulation does not resolve self-contact, so two hands could pass through each other unseen.
    """
    bodies, paths = frame['bodies'], spec['links'].values()
    right = np.array([bodies[p]['position'] for p in paths if p.startswith('/World/Hand/')], float)
    left = np.array([bodies[p]['position'] for p in paths if p.startswith('/World/LeftHand/')], float)
    return float(np.min(np.linalg.norm(right[:, None] - left[None], axis=2)))


# Regions of one side (its hand and forearm) for hand-hand contact, by rigid-body name without the side prefix. A region is
# the union of its bodies' collider hulls (scene hand_hulls).
_FINGER_BODIES = tuple(f'{k}_{s}' for k in FINGERS4 for s in ('PP', 'MP', 'DP', 'elastomer'))
HAND_REGIONS = {
    'palm': ('hand_C_MC',),
    'fingers': _FINGER_BODIES,
    'little_side': ('pinky_MC', 'pinky_PP', 'pinky_MP', 'pinky_DP', 'pinky_elastomer'),
    'index_side': ('index_PP', 'index_MP', 'thumb_MC', 'thumb_PP'),
    'thumb': ('thumb_MC', 'thumb_PP', 'thumb_DP', 'thumb_elastomer'),
    'forearm': ('wrist_roll_link', 'wrist_pitch_link', 'wrist_yaw_link', 'elbow_link'),
}
# The wrist of each side, for one wrist laid on the other (TID AILE): the two G1 links next to the hand. Not a region of
# HAND_REGIONS, so hand_regions_m keeps its keys for every other two-hand contract; its distance is wrists_gap_m.
WRIST_BODIES = ('wrist_yaw_link', 'wrist_pitch_link')
_WRISTS = 'wrist|wrist'
# The right index and middle fingers against the left palm or fingers, for a sign that writes on the other palm with them
# (SECRETARY). Not a pair of HAND_REGIONS, whose region 'fingers' also holds the closed ring and little fingers, so
# hand_regions_m keeps its keys for every other two-hand contract; the distance is index_middle_gap_m.
WRITING_FINGER_BODIES = tuple(f'{k}_{s}' for k in ('index', 'middle') for s in ('PP', 'MP', 'DP', 'elastomer'))
_WRITING = 'index_middle|palm_fingers'


def world_hulls(frame, spec):
    """Per side, the hand and forearm hulls of spec['hand_hulls'] moved to their measured poses: (body, vertices, planes) lists."""
    sides = {'right': [], 'left': []}
    for body, hulls in spec['hand_hulls'].items():
        pose = frame['bodies'][spec['links'][body]]
        rotation, position = _rotation(pose).as_matrix(), np.asarray(pose['position'], float)
        for hull in hulls:
            planes = np.asarray(hull['equations'], float)
            normals = planes[:, :3] @ rotation.T
            sides['right' if body.startswith('right_') else 'left'].append(
                (body.split('_', 1)[1], np.asarray(hull['vertices'], float) @ rotation.T + position,
                 np.c_[normals, planes[:, 3] - normals @ position]))
    return sides


# Hand-hand distances are exact below this (hand_pair_distances); the two-hand checkers refuse a contact or proximity bound at or
# above it (_exact_bounds; contact_max_m is .012 and near_forearm_max_m .03 in every contract).
HULL_EXACT_WITHIN_M = .04


def hull_signed_distance(va, vb):
    """Exact signed distance between the convex hulls of two vertex sets: their distance, or minus the depth of interpenetration
    (the shortest translation that separates them). Both come from the convex hull D of the Minkowski difference va - vb: the
    hulls intersect exactly when D contains the origin; the depth is then the origin's distance to the nearest facet plane of D,
    and otherwise the distance is the origin's distance to D, on a facet visible from the origin or on an edge or vertex of D."""
    diff = (np.asarray(va, float)[:, None, :] - np.asarray(vb, float)[None, :, :]).reshape(-1, 3)
    hull = ConvexHull(diff)
    plane = hull.equations[:, 3]  # each facet plane (unit outward normal) at the origin: negative inside
    if plane.max() <= 0:
        return float(plane.max())
    visible = plane > 0
    a, b, c = (hull.points[hull.simplices[visible]][:, k] for k in range(3))
    q = -plane[visible, None] * hull.equations[visible, :3]  # the origin projected on each visible facet plane
    v0, v1, v2 = b - a, c - a, q - a
    d00, d01, d11, d20, d21 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1), (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    ok = den > 1e-18
    u = np.where(ok, (d11 * d20 - d01 * d21) / np.where(ok, den, 1.), -1.)
    w = np.where(ok, (d00 * d21 - d01 * d20) / np.where(ok, den, 1.), -1.)
    inside = (u >= 0) & (w >= 0) & (u + w <= 1)
    best = float(plane[visible][inside].min()) if inside.any() else np.inf
    edges = hull.simplices[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    p0, seg = hull.points[edges[:, 0]], hull.points[edges[:, 1]] - hull.points[edges[:, 0]]
    t = np.clip((-p0 * seg).sum(1) / np.maximum((seg * seg).sum(1), 1e-18), 0., 1.)
    return float(min(best, np.linalg.norm(p0 + t[:, None] * seg, axis=1).min()))


def _facet_gaps(vertex_hulls, plane_hulls):
    """[i, j]: the widest gap between hull i's vertices and one facet plane of hull j, a separating-axis lower bound of their
    signed distance."""
    planes = np.concatenate(plane_hulls)
    values = np.concatenate(vertex_hulls) @ planes[:, :3].T + planes[:, 3]
    rows = np.cumsum([0] + [len(v) for v in vertex_hulls[:-1]])
    cols = np.cumsum([0] + [len(p) for p in plane_hulls[:-1]])
    return np.maximum.reduceat(np.minimum.reduceat(values, rows, axis=0), cols, axis=1)


def _region_masks(right, left):
    """[right body, left body] masks of every pair of HAND_REGIONS present on both sides, keyed 'right region|left region'."""
    member = lambda names, region: np.array([n in HAND_REGIONS[region] for n in names])
    return {f'{a}|{b}': np.outer(member(right, a), member(left, b)) for a in HAND_REGIONS for b in HAND_REGIONS
            if member(right, a).any() and member(left, b).any()}


def hand_pair_distances(frame, spec, exact_within=HULL_EXACT_WITHIN_M, regions=False):
    """Signed distances between every right and every left hand or forearm hull at a frame (rows right, columns left;
    negative: interpenetration depth), the body names of the rows and columns (without the side prefix) and, with regions, the
    masks of the pairs of HAND_REGIONS (_region_masks), of the two wrists (WRIST_BODIES, under the key 'wrist|wrist') and of the
    right index and middle fingers against the left palm and fingers (WRITING_FINGER_BODIES, 'index_middle|palm_fingers').

    Every pair starts at a separating-axis lower bound: the widest gap between the two hulls' projections on a facet normal of
    either. Pairs are then computed exactly (hull_signed_distance) in increasing order of that bound, as long as one can still
    lower the smallest distance of all pairs, or of a pair of regions, below exact_within. So the overall and every regional
    minimum is exact whenever it lies below exact_within and otherwise a lower bound of at least exact_within; a single pair may
    keep its bound. Testing one hull's vertices against the other's planes, as before the Codex review of PR #50, missed hulls
    that cross edge to edge (two crossed links) and could overstate a small distance."""
    sides = world_hulls(frame, spec)
    right_v, right_p = [v for _, v, _ in sides['right']], [p for _, _, p in sides['right']]
    left_v, left_p = [v for _, v, _ in sides['left']], [p for _, _, p in sides['left']]
    right, left = [n for n, _, _ in sides['right']], [n for n, _, _ in sides['left']]
    d = np.maximum(_facet_gaps(right_v, left_p), _facet_gaps(left_v, right_p).T)
    masks = _region_masks(right, left) if regions else {}
    wrist = lambda names: np.array([n in WRIST_BODIES for n in names])
    if regions and wrist(right).any() and wrist(left).any():
        masks[_WRISTS] = np.outer(wrist(right), wrist(left))
    writing = np.array([n in WRITING_FINGER_BODIES for n in right])
    base = np.array([n in HAND_REGIONS['palm'] + HAND_REGIONS['fingers'] for n in left])
    if regions and writing.any() and base.any():
        masks[_WRITING] = np.outer(writing, base)
    groups = np.array([np.ones(d.shape, bool), *masks.values()])
    best = np.full(len(groups), np.inf)  # each group's smallest exact distance so far
    for flat in np.argsort(d, axis=None):
        i, j = np.unravel_index(flat, d.shape)
        if d[i, j] >= exact_within:
            break
        member = groups[:, i, j]
        if (d[i, j] < best[member]).any():
            d[i, j] = hull_signed_distance(right_v[i], left_v[j])
            best[member] = np.minimum(best[member], d[i, j])
    return d, right, left, masks


def hands_separation(frame, spec, exact_within=HULL_EXACT_WITHIN_M):
    """Smallest signed distance between the two sides' hand and forearm hulls (negative: interpenetration depth): exact
    whenever it lies below exact_within, otherwise a lower bound of at least exact_within (the controller asks only whether a
    path goes deeper than its limit, and computes only the pairs that might)."""
    return float(hand_pair_distances(frame, spec, exact_within)[0].min())


def deepest_hand_pair(frame, spec, exact_within=HULL_EXACT_WITHIN_M):
    """The smallest signed distance between the two sides' hand and forearm hulls (as hands_separation) and the right and left
    bodies it lies between (names without the side prefix): the finger-base knuckle hulls belong to no region of HAND_REGIONS, so
    the closest regions need not be the deepest pair."""
    d, right, left, _ = hand_pair_distances(frame, spec, exact_within)
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    return float(d[i, j]), right[i], left[j]


def hand_contact(frame, spec):
    """Signed distances between the two sides' hands and forearms (negative: interpenetration depth), from collider hulls.

    hands_separation_m is the smallest over every pair of bodies; hand_regions_m[right region|left region] the smallest
    between two regions of HAND_REGIONS; wrists_gap_m the smallest between the wrist bodies of the two sides (WRIST_BODIES);
    index_middle_gap_m the smallest between the right index and middle fingers and the left palm or fingers
    (WRITING_FINGER_BODIES). Exact below HULL_EXACT_WITHIN_M (hand_pair_distances); larger values are lower bounds.
    """
    d, _, _, masks = hand_pair_distances(frame, spec, regions=True)
    wrists, writing = masks.pop(_WRISTS, None), masks.pop(_WRITING, None)
    return {'hands_separation_m': float(d.min()), 'hand_regions_m': {k: float(d[m].min()) for k, m in masks.items()},
            **({'wrists_gap_m': float(d[wrists].min())} if wrists is not None else {}),
            **({'index_middle_gap_m': float(d[writing].min())} if writing is not None else {})}


def _exact_bounds(c, *keys):
    """Refuse a contract whose hand-region bound lies at or above HULL_EXACT_WITHIN_M, where hand distances are lower bounds."""
    for k in keys:
        if c[k] >= HULL_EXACT_WITHIN_M:
            raise ValueError(f'{k} {c[k]} m is not below HULL_EXACT_WITHIN_M ({HULL_EXACT_WITHIN_M} m), the range in which hand '
                             f'distances are exact')


def measurements(frame, spec):
    links = spec['links']
    bodies = frame['bodies']
    pos = {name: np.asarray(bodies[path]['position'], float) for name, path in links.items()}
    torso = _rotation(bodies[links['torso_link']])
    origin = np.mean([pos['left_shoulder_pitch_link'], pos['right_shoulder_pitch_link']], axis=0)
    hand = hand_frame(pos)
    pos[PALM_SKIN] = hand['center'] + PALM_SKIN_M * hand['palmar']
    axes = np.array([hand['metacarpal'], hand['thumb_side'], hand['palmar']])
    local = lambda name: axes @ (pos[name] - hand['center'])
    fingers = {}
    for key in FINGERS4:
        pp, mp, dp = pos[f'right_{key}_PP'], pos[f'right_{key}_MP'], pos[f'right_{key}_DP']
        fingers[key] = {'mcp_flexion_rad': _angle(hand['metacarpal'], mp - pp), 'pip_flexion_rad': _angle(mp - pp, dp - mp),
                        # Palmward bend only, so a spread (abducted) finger is not mistaken for a bent one.
                        'mcp_palmar_flexion_rad': float(np.arctan2((mp - pp) @ hand['palmar'], (mp - pp) @ hand['metacarpal']))}
    tip = local('right_thumb_fingertip')
    index_mp, middle_mp = local('right_index_MP'), local('right_middle_MP')
    thumb_contact = min(_segment_distance(tip, local(f'right_{k}_MP'), local(f'right_{k}_DP')) for k in ('index', 'middle'))
    forearm = pos['right_wrist_pitch_link'] - pos['right_elbow_link']
    forearm /= np.linalg.norm(forearm)
    torso_points = torso.inv().apply(np.array([p for n, p in pos.items()
                                              if n.startswith('right_') and links[n].startswith(spec.get('hand_root', '/World/Hand/'))])
                                     - pos['torso_link'])
    base = bodies[links['pelvis']]
    # Signed in-palm angle of each proximal phalanx toward the thumb side; a
    # spread hand fans out, so each finger lies thumbward of the next one.
    fan = {k: float(np.arctan2((pos[f'right_{k}_MP'] - pos[f'right_{k}_PP']) @ hand['thumb_side'],
                               (pos[f'right_{k}_MP'] - pos[f'right_{k}_PP']) @ hand['metacarpal'])) for k in FINGERS4}
    shape_extra = {'finger_spread_rad': {f'{a}_{b}': fan[a] - fan[b] for a, b in zip(FINGERS4, FINGERS4[1:])},
                   'thumb_extension_m': float(np.linalg.norm(pos['right_thumb_fingertip'] - pos['right_index_MCP_VL']))}
    contact = contact_measurements(pos, torso, origin, spec) if 'body_hulls' in spec else {}
    row = {
        **shape_extra, **contact,
        't': frame['t'],
        'palm_center_body_m': torso.inv().apply(hand['center'] - origin).tolist(),
        'palm_normal_body': torso.inv().apply(hand['palmar']).tolist(),
        'metacarpal_body': torso.inv().apply(hand['metacarpal']).tolist(),
        # The thumb side of the hand (index knuckle away from the ring knuckle); a fist rests on its little-finger edge when it is up.
        'thumb_side_body': torso.inv().apply(hand['thumb_side']).tolist(),
        # Proper rotation of (metacarpal, thumb side, back of hand); the palmar
        # axis is the negated third column.
        'hand_quaternion_xyzw': Rotation.from_matrix(np.column_stack([hand['metacarpal'], hand['thumb_side'], np.cross(hand['metacarpal'], hand['thumb_side'])])).as_quat().tolist(),
        'forearm_quaternion_xyzw': _rotation(bodies[links['right_elbow_link']]).as_quat().tolist(),
        'forearm_axis_world': forearm.tolist(),
        'fingers': fingers,
        'thumb': {'cross_m': float(tip[1] - index_mp[1]), 'front_m': float(tip[2] - (index_mp[2] + middle_mp[2]) / 2),
                  'contact_m': thumb_contact,
                  # thumb tip to index tip (link origins; F: the two tips close a ring); absent where the scene has no index tip
                  **({'index_tip_m': float(np.linalg.norm(pos['right_thumb_fingertip'] - pos['right_index_fingertip']))}
                     if 'right_index_fingertip' in pos else {})},
        'wrist_flexion_rad': float(np.arctan2(-forearm @ hand['palmar'], forearm @ hand['metacarpal'])),
        'wrist_deviation_rad': float(np.arctan2(-forearm @ hand['thumb_side'], forearm @ hand['metacarpal'])),
        'body_clearance_m': body_clearance(torso_points, spec['body_occupancy']),
        'base_anchor_error_m': float(np.linalg.norm(np.asarray(base['position'], float) - spec['base']['position_m'])),
        'joint_positions_rad': frame['joint_positions_rad'],
    }
    if spec.get('two_hands'):
        # Mirrored two-handed signs: the left hand as its mirror image, so the right-hand bounds apply to it unchanged.
        row['left'] = measurements(mirror_frame(frame, spec), mirror_spec(spec))
        row['hands_gap_m'] = hands_gap(frame, spec)
        # The left forearm in the body frame (COMPUTER variation 0 moves the right hand along it): elbow and wrist link origins.
        row['left_forearm_body_m'] = {k: torso.inv().apply(np.asarray(bodies[links[f'left_{n}']]['position'], float) - origin).tolist()
                                      for k, n in (('elbow', 'elbow_link'), ('wrist', 'wrist_yaw_link'))}
        # The wrist joints of both sides in the body frame (wrist_yaw_link origins; TID AILE lays one wrist on the other).
        row['wrists_body_m'] = {s: torso.inv().apply(np.asarray(bodies[links[f'{s}_wrist_yaw_link']]['position'], float) - origin).tolist()
                                for s in ('right', 'left')}
        if spec.get('hand_hulls'):
            row.update(hand_contact(frame, spec))
    return row


def handshape_s(row, c):
    fingers = all(f['mcp_flexion_rad'] >= c['finger_mcp_flexion_min_rad'] and f['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad']
                  for f in row['fingers'].values())
    thumb = row['thumb']
    return bool(fingers and thumb['front_m'] >= c['thumb_front_min_m'] and thumb['cross_m'] <= c['thumb_cross_max_m']
                and thumb['contact_m'] <= c['thumb_contact_max_m'])


def in_location(row, c):
    box = c['location_box_body_m']
    inside = all(lo <= v <= hi for v, (lo, hi) in zip(row['palm_center_body_m'], (box['x'], box['y'], box['z'])))
    return bool(inside and row['body_clearance_m'] >= c['no_contact_clearance_min_m'])


def detect_nods(rows, ready, c):
    """Wrist-flexion nods that start and return inside one continuous ready run.

    A nod is a measured flexion of at least nod_flexion_min_rad from a local
    minimum, followed by a return of at least nod_return_min_rad. Any row that
    is not ready resets detection, so order and continuity are enforced.
    """
    times = [r['t'] for r in rows]
    nods, start, low, high, bottom = [], None, None, None, None
    for i, row in enumerate(rows):
        value = row['wrist_flexion_rad']
        if not ready[i]:
            start = low = high = bottom = None
            continue
        if start is None or (high is None and value < low):
            start, low = i, value
        elif high is None and value - low >= c['nod_flexion_min_rad']:
            high, bottom = value, i
        elif high is not None and value > high:
            high, bottom = value, i
        elif high is not None and high - value >= c['nod_return_min_rad']:
            a, b = rows[start], rows[bottom]
            # Hand rotation relative to the forearm link, so upper-arm motion
            # during the nod is neither twist nor deviation.
            forearm_a, forearm_b = Rotation.from_quat(a['forearm_quaternion_xyzw']), Rotation.from_quat(b['forearm_quaternion_xyzw'])
            hand_a, hand_b = Rotation.from_quat(a['hand_quaternion_xyzw']), Rotation.from_quat(b['hand_quaternion_xyzw'])
            turn = ((forearm_b.inv() * hand_b) * (forearm_a.inv() * hand_a).inv()).as_rotvec()
            axis = forearm_a.inv().apply(a['forearm_axis_world'])
            palm = forearm_a.inv().apply(hand_a.apply([0., 0., 1.]))
            nods.append({'start_s': float(times[start]), 'bottom_s': float(times[bottom]), 'return_s': float(times[i]),
                         'flexion_rad': float(high - low), 'return_at_detection_rad': float(high - value),
                         'start_palm_normal_body': a['palm_normal_body'],
                         'twist_rad': float(abs(turn @ axis)), 'deviation_rad': float(abs(turn @ palm))})
            start, low, high, bottom = i, value, None, None
    for n in nods:
        n['palm_forward'] = bool(n['start_palm_normal_body'][0] >= c['palm_forward_min'])
        n['flexion_only'] = bool(n['twist_rad'] <= c['nod_twist_max_rad'] and n['deviation_rad'] <= c['nod_deviation_max_rad'])
    return nods


def score(rows, criteria, joint_limits):
    """Require an S hand held at the YES location while the wrist nods.

    Order: handshape, location and palm orientation must already hold where the
    nod starts and must keep holding through its flexion and return. Thresholds
    are frozen in the contract; none is learned from the scored episode.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times = np.array([r['t'] for r in rows], float)
    signal = np.array([r['wrist_flexion_rad'] for r in rows], float)
    centers = np.array([r['palm_center_body_m'] for r in rows], float)
    joints = np.array([r['joint_positions_rad'] for r in rows], float)
    numeric = [times, signal, centers, joints, np.array([r['body_clearance_m'] for r in rows], float),
               np.array([[f['mcp_flexion_rad'], f['pip_flexion_rad']] for r in rows for f in r['fingers'].values()], float)]
    finite = bool(all(np.isfinite(x).all() for x in numeric))
    monotonic = bool(np.all(np.diff(times) > 0))
    max_gap = float(np.max(np.diff(times)))
    if not finite or not monotonic or max_gap > c['max_sample_gap_s'] + 1e-8:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Nonfinite, nonmonotonic or discontinuous physical measurements',
                'finite': finite, 'monotonic': monotonic, 'max_sample_gap_s': max_gap}
    shape = [handshape_s(r, c) for r in rows]
    place = [in_location(r, c) for r in rows]
    nods = detect_nods(rows, [a and b for a, b in zip(shape, place)], c)
    valid = [n for n in nods if n['palm_forward'] and n['flexion_only']]

    window = c['final_hold_s']
    first = max(0, int(np.searchsorted(times, times[-1] - window, side='right') - 1))
    span = times[first:]
    speed = np.linalg.norm(np.diff(centers[first:], axis=0), axis=1) / np.diff(span) if len(span) > 1 else np.array([np.inf])
    quats = Rotation.from_quat([r['hand_quaternion_xyzw'] for r in rows[first:]])
    spin = (quats[1:] * quats[:-1].inv()).magnitude() / np.diff(span) if len(span) > 1 else np.array([np.inf])
    final_ok = bool(span[-1] - span[0] >= window - 1e-8 and speed.max() <= c['final_hold_speed_max_m_s']
                    and spin.max() <= c['final_hold_angular_speed_max_rad_s'])

    lo, hi = np.array(joint_limits, float).T
    tolerance = c['joint_limit_tolerance_rad']
    limit_ok = bool(np.all(joints >= lo - tolerance) and np.all(joints <= hi + tolerance))
    anchor = max(r['base_anchor_error_m'] for r in rows)
    clearance = min(r['body_clearance_m'] for r in rows)
    physical = {'finite_measurements': finite, 'monotonic_time': monotonic, 'welded_base': anchor <= c['base_anchor_max_error_m'],
                'joint_limits': limit_ok, 'no_body_interpenetration': clearance >= 0.}
    checks = {'s_hand_at_yes_location_wrist_nod': bool(valid), 'final_stable_hold': final_ok, **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_YES_HANDSHAPE_LOCATION_ORIENTATION_NOD_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'nods': nods, 'valid_nod_count': len(valid),
            'fraction_s_hand': float(np.mean(shape)), 'fraction_at_location': float(np.mean(place)),
            'max_base_anchor_error_m': float(anchor), 'min_body_clearance_m': float(clearance),
            'wrist_flexion_range_rad': [float(signal.min()), float(signal.max())], 'max_sample_gap_s': max_gap,
            'final_window_s': float(span[-1] - span[0]),
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers (head nod, facial expression)', 'Expert ASL recognition',
                           'Physical self-contact response (geometric clearance only)', 'Source-persona consistency']}


def handshape_5(row, c):
    fingers = all(f['mcp_palmar_flexion_rad'] <= c['finger_extension_max_rad'] and f['pip_flexion_rad'] <= c['finger_extension_max_rad']
                  for f in row['fingers'].values())
    # Total index-to-little fan: human 5 hands often keep middle and ring close.
    spread = sum(row['finger_spread_rad'].values()) >= c['finger_fan_min_rad']
    return bool(fingers and spread and row['thumb_extension_m'] >= c['thumb_extension_min_m'])


def score_contact(rows, criteria, joint_limits):
    """Require repeated contact of a named hand point with a named body site.

    Contact counts only while the contract's handshape (5 unless the contract names
    another) and the palm direction hold; the
    point must leave the surface by release_min_m between contacts, and the
    handshape must hold from the first contact to the last. Every signal comes
    from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times = np.array([r['t'] for r in rows], float)
    joints = np.array([r['joint_positions_rad'] for r in rows], float)
    site, point = c['contact_site'], c['contact_point']
    normal = np.array([r['site_offsets'][site][point]['normal_m'] for r in rows], float)
    lateral = np.array([r['site_offsets'][site][point]['lateral_m'] for r in rows], float)
    centers = np.array([r['palm_center_body_m'] for r in rows], float)
    finite = bool(all(np.isfinite(x).all() for x in (times, joints, normal, lateral, centers)))
    monotonic = bool(np.all(np.diff(times) > 0))
    max_gap = float(np.max(np.diff(times)))
    if not finite or not monotonic or max_gap > c['max_sample_gap_s'] + 1e-8:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Nonfinite, nonmonotonic or discontinuous physical measurements',
                'finite': finite, 'monotonic': monotonic, 'max_sample_gap_s': max_gap}
    shape = np.array([HANDSHAPES[c.get('handshape', '5')](r, c) for r in rows])
    palm = np.array([float(np.asarray(r['palm_normal_body']) @ np.asarray(c['palm_axis'])) >= c['palm_axis_min'] for r in rows])
    lo, hi = c['contact_normal_band_m']
    touching = shape & palm & (normal >= lo) & (normal <= hi) & (lateral <= c['contact_lateral_max_m'])
    events, start = [], None
    for i, on in enumerate([*touching, False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if times[i - 1] - times[start] >= c['contact_min_s']:
                events.append({'start_s': float(times[start]), 'end_s': float(times[i - 1]), 'start_index': start, 'end_index': i - 1,
                               'min_normal_m': float(normal[start:i].min()), 'max_lateral_m': float(lateral[start:i].max())})
            start = None
    separate = [events[0]] if events else []
    for e in events[1:]:
        between = slice(separate[-1]['end_index'] + 1, e['start_index'])
        if np.any(normal[between] >= c['release_min_m']):
            separate.append(e)
        else:
            separate[-1] = {**separate[-1], 'end_s': e['end_s'], 'end_index': e['end_index']}
    held = bool(separate) and bool(np.all(shape[separate[0]['start_index']:separate[-1]['end_index'] + 1]))
    window = c['final_hold_s']
    first = max(0, int(np.searchsorted(times, times[-1] - window, side='right') - 1))
    span = times[first:]
    speed = np.linalg.norm(np.diff(centers[first:], axis=0), axis=1) / np.diff(span) if len(span) > 1 else np.array([np.inf])
    quats = Rotation.from_quat([r['hand_quaternion_xyzw'] for r in rows[first:]])
    spin = (quats[1:] * quats[:-1].inv()).magnitude() / np.diff(span) if len(span) > 1 else np.array([np.inf])
    final_ok = bool(span[-1] - span[0] >= window - 1e-8 and speed.max() <= c['final_hold_speed_max_m_s']
                    and spin.max() <= c['final_hold_angular_speed_max_rad_s'])
    lo_q, hi_q = np.array(joint_limits, float).T
    tolerance = c['joint_limit_tolerance_rad']
    limit_ok = bool(np.all(joints >= lo_q - tolerance) and np.all(joints <= hi_q + tolerance))
    anchor = max(r['base_anchor_error_m'] for r in rows)
    depth = min(r['hand_hull_distance_min_m'] for r in rows)
    physical = {'finite_measurements': finite, 'monotonic_time': monotonic, 'welded_base': anchor <= c['base_anchor_max_error_m'],
                'joint_limits': limit_ok, 'no_deep_body_interpenetration': depth >= -c['penetration_max_m']}
    checks = {'repeated_site_contacts_with_handshape': len(separate) >= c['min_contacts'] and held,
              'final_stable_hold': final_ok, **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_PALM_SITE_CONTACT_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'contacts': separate, 'contact_count': len(separate),
            'fraction_handshape': float(shape.mean()), 'fraction_palm_direction': float(palm.mean()),
            'min_hand_hull_distance_m': float(depth), 'max_base_anchor_error_m': float(anchor), 'max_sample_gap_s': max_gap,
            'final_window_s': float(span[-1] - span[0]), 'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Physical self-contact force (geometric contact only)',
                           'Source-persona consistency']}


def handshape_a(row, c):
    """A hand: four fingers bent palmward at the knuckles and middle joints, the thumb
    on the thumb side of the index (not across the fingers as in S)."""
    fingers = all(f['mcp_palmar_flexion_rad'] >= c['finger_mcp_flexion_min_rad'] and f['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad']
                  for f in row['fingers'].values())
    return bool(fingers and row['thumb']['cross_m'] > c['thumb_cross_max_m'])


HANDSHAPES = {'5': handshape_5, 'A': handshape_a}


def handshape_g(row, c):
    """G hand (GRADUATE): the index straight (knuckle and middle joint at most finger_extension_max_rad), the middle, ring and
    little fingers bent palmward at the knuckles and middle joints (as for the A hand), and the thumb not across the fingers
    (thumb.cross_m above thumb_cross_max_m, as for the A hand). Whether the thumb runs along the index (G) or away from it (L) is
    not told apart."""
    f = row['fingers']
    index = f['index']['mcp_palmar_flexion_rad'] <= c['finger_extension_max_rad'] and f['index']['pip_flexion_rad'] <= c['finger_extension_max_rad']
    closed = all(f[k]['mcp_palmar_flexion_rad'] >= c['finger_mcp_flexion_min_rad'] and f[k]['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad']
                 for k in ('middle', 'ring', 'pinky'))
    return bool(index and closed and row['thumb']['cross_m'] > c['thumb_cross_max_m'])


HANDSHAPES['G'] = handshape_g


def _contact_events(on, times, min_s, normal, lateral):
    """Runs of frames that satisfy a contact condition for at least min_s."""
    events, start = [], None
    for i, flag in enumerate([*on, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if times[i - 1] - times[start] >= min_s:
                events.append({'start_s': float(times[start]), 'end_s': float(times[i - 1]), 'start_index': start, 'end_index': i - 1,
                               'min_normal_m': float(normal[start:i].min()), 'max_lateral_m': float(lateral[start:i].max())})
            start = None
    return events


def score_contact_sequence(rows, criteria, joint_limits):
    """Require one hand point to touch named body sites in a fixed order.

    Each step of ``criteria['sequence']`` names a site and the handshape that must
    hold while touching it (WOMAN: chin, then upper chest). A step counts only
    after the point has left the previous site by release_min_m. Every signal
    comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times = np.array([r['t'] for r in rows], float)
    joints = np.array([r['joint_positions_rad'] for r in rows], float)
    centers = np.array([r['palm_center_body_m'] for r in rows], float)
    point, steps = c['contact_point'], c['sequence']
    normal = {s['site']: np.array([r['site_offsets'][s['site']][point]['normal_m'] for r in rows], float) for s in steps}
    lateral = {s['site']: np.array([r['site_offsets'][s['site']][point]['lateral_m'] for r in rows], float) for s in steps}
    finite = bool(all(np.isfinite(x).all() for x in (times, joints, centers, *normal.values(), *lateral.values())))
    monotonic = bool(np.all(np.diff(times) > 0))
    max_gap = float(np.max(np.diff(times)))
    if not finite or not monotonic or max_gap > c['max_sample_gap_s'] + 1e-8:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Nonfinite, nonmonotonic or discontinuous physical measurements',
                'finite': finite, 'monotonic': monotonic, 'max_sample_gap_s': max_gap}
    palm = np.array([float(np.asarray(r['palm_normal_body']) @ np.asarray(c['palm_axis'])) >= c['palm_axis_min'] for r in rows])
    lo, hi = c['contact_normal_band_m']
    events, fractions = [], {}
    for s in steps:
        shape = np.array([HANDSHAPES[s['handshape']](r, c) for r in rows])
        fractions[s['handshape']] = float(shape.mean())
        on = shape & palm & (normal[s['site']] >= lo) & (normal[s['site']] <= hi) & (lateral[s['site']] <= c['contact_lateral_max_m'])
        events.append(_contact_events(on, times, c['contact_min_s'], normal[s['site']], lateral[s['site']]))
    def ordered(order):
        # Earliest ordered chain: an earlier step event leaves the widest window for the next one.
        chain, after = [], -1
        for n, k in enumerate(order):
            found = None
            for e in events[k]:
                if e['start_index'] <= after:
                    continue
                if n and not np.any(normal[steps[order[n - 1]]['site']][after + 1:e['start_index']] >= c['release_min_m']):
                    continue
                found = e
                break
            if found is None:
                return None
            chain.append({**found, 'site': steps[k]['site'], 'handshape': steps[k]['handshape']})
            after = found['end_index']
        return chain

    forward = list(range(len(steps)))
    # Some glosses occur in both orders within one released variation (DEAF: ear to chin or chin to ear).
    chain = ordered(forward) or (ordered(forward[::-1]) if c.get('sequence_any_order') else None)
    window = c['final_hold_s']
    first = max(0, int(np.searchsorted(times, times[-1] - window, side='right') - 1))
    span = times[first:]
    speed = np.linalg.norm(np.diff(centers[first:], axis=0), axis=1) / np.diff(span) if len(span) > 1 else np.array([np.inf])
    quats = Rotation.from_quat([r['hand_quaternion_xyzw'] for r in rows[first:]])
    spin = (quats[1:] * quats[:-1].inv()).magnitude() / np.diff(span) if len(span) > 1 else np.array([np.inf])
    final_ok = bool(span[-1] - span[0] >= window - 1e-8 and speed.max() <= c['final_hold_speed_max_m_s']
                    and spin.max() <= c['final_hold_angular_speed_max_rad_s'])
    lo_q, hi_q = np.array(joint_limits, float).T
    tolerance = c['joint_limit_tolerance_rad']
    limit_ok = bool(np.all(joints >= lo_q - tolerance) and np.all(joints <= hi_q + tolerance))
    anchor = max(r['base_anchor_error_m'] for r in rows)
    depth = min(r['hand_hull_distance_min_m'] for r in rows)
    physical = {'finite_measurements': finite, 'monotonic_time': monotonic, 'welded_base': anchor <= c['base_anchor_max_error_m'],
                'joint_limits': limit_ok, 'no_deep_body_interpenetration': depth >= -c['penetration_max_m']}
    checks = {'ordered_site_contacts_with_handshapes': chain is not None, 'final_stable_hold': final_ok, **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_SITE_CONTACT_SEQUENCE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'contacts': chain or [],
            'step_events': [{'site': s['site'], 'handshape': s['handshape'], 'events': e} for s, e in zip(steps, events)],
            'contact_count': len(chain or []), 'fraction_handshape': fractions, 'fraction_palm_direction': float(palm.mean()),
            'min_hand_hull_distance_m': float(depth), 'max_base_anchor_error_m': float(anchor), 'max_sample_gap_s': max_gap,
            'final_window_s': float(span[-1] - span[0]), 'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Physical self-contact force (geometric contact only)',
                           'Source-persona consistency']}


def handshape_1(row, c):
    """1 hand: the index extended (palmward and middle-joint bend at most the extension bound),
    middle, ring and little fingers closed at the knuckles and middle joints."""
    f = row['fingers']
    index = f['index']['mcp_palmar_flexion_rad'] <= c['index_extension_max_rad'] and f['index']['pip_flexion_rad'] <= c['index_extension_max_rad']
    closed = all(f[k]['mcp_palmar_flexion_rad'] >= c['finger_mcp_flexion_min_rad'] and f[k]['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad']
                 for k in ('middle', 'ring', 'pinky'))
    return bool(index and closed)


def score_index_stroke(rows, criteria, joint_limits):
    """Require the index fingertip to be drawn across a body band while on or near its surface (BLACK).

    A stroke is one continuous run of frames with the 1 handshape, the point within the
    surface band of the body hull and inside the height band, during which the point is
    first at least stroke_start_y_min_m on the non-dominant side and later at most
    stroke_end_y_max_m on the dominant side. Signals come from measured poses only.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times = np.array([r['t'] for r in rows], float)
    joints = np.array([r['joint_positions_rad'] for r in rows], float)
    centers = np.array([r['palm_center_body_m'] for r in rows], float)
    point = c['stroke_point']
    tip = np.array([r['hand_points_body_m'][point] for r in rows], float)
    gap = np.array([r['hand_point_hull_distance_m'][point] for r in rows], float)
    finite = bool(all(np.isfinite(x).all() for x in (times, joints, centers, tip, gap)))
    monotonic = bool(np.all(np.diff(times) > 0))
    max_gap = float(np.max(np.diff(times)))
    if not finite or not monotonic or max_gap > c['max_sample_gap_s'] + 1e-8:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Nonfinite, nonmonotonic or discontinuous physical measurements',
                'finite': finite, 'monotonic': monotonic, 'max_sample_gap_s': max_gap}
    shape = np.array([handshape_1(r, c) for r in rows])
    lo, hi = c['surface_band_m']
    z_lo, z_hi = c['stroke_height_m']
    on = shape & (gap >= lo) & (gap <= hi) & (tip[:, 2] >= z_lo) & (tip[:, 2] <= z_hi)
    strokes, start = [], None
    for i, flag in enumerate([*on, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            run = np.arange(start, i)
            begin = run[tip[run, 1] >= c['stroke_start_y_min_m']]
            if len(begin):
                finish = run[(run > begin[0]) & (tip[run, 1] <= c['stroke_end_y_max_m'])]
                if len(finish):
                    strokes.append({'start_s': float(times[begin[0]]), 'end_s': float(times[finish[0]]),
                                    'start_y_m': float(tip[begin[0], 1]), 'end_y_m': float(tip[finish[0], 1]),
                                    'max_surface_gap_m': float(gap[begin[0]:finish[0] + 1].max()),
                                    'min_surface_gap_m': float(gap[begin[0]:finish[0] + 1].min())})
            start = None
    window = c['final_hold_s']
    first = max(0, int(np.searchsorted(times, times[-1] - window, side='right') - 1))
    span = times[first:]
    speed = np.linalg.norm(np.diff(centers[first:], axis=0), axis=1) / np.diff(span) if len(span) > 1 else np.array([np.inf])
    quats = Rotation.from_quat([r['hand_quaternion_xyzw'] for r in rows[first:]])
    spin = (quats[1:] * quats[:-1].inv()).magnitude() / np.diff(span) if len(span) > 1 else np.array([np.inf])
    final_ok = bool(span[-1] - span[0] >= window - 1e-8 and speed.max() <= c['final_hold_speed_max_m_s']
                    and spin.max() <= c['final_hold_angular_speed_max_rad_s'])
    lo_q, hi_q = np.array(joint_limits, float).T
    tolerance = c['joint_limit_tolerance_rad']
    limit_ok = bool(np.all(joints >= lo_q - tolerance) and np.all(joints <= hi_q + tolerance))
    anchor = max(r['base_anchor_error_m'] for r in rows)
    depth = min(r['hand_hull_distance_min_m'] for r in rows)
    physical = {'finite_measurements': finite, 'monotonic_time': monotonic, 'welded_base': anchor <= c['base_anchor_max_error_m'],
                'joint_limits': limit_ok, 'no_deep_body_interpenetration': depth >= -c['penetration_max_m']}
    checks = {'stroke_across_site_with_handshape': bool(strokes), 'final_stable_hold': final_ok, **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_SURFACE_STROKE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'strokes': strokes, 'stroke_count': len(strokes),
            'fraction_handshape': float(shape.mean()), 'min_hand_hull_distance_m': float(depth), 'max_base_anchor_error_m': float(anchor),
            'max_sample_gap_s': max_gap, 'final_window_s': float(span[-1] - span[0]), 'full_asl_semantic_validation': 'N/A',
            'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Physical self-contact force (geometric contact only)',
                           'Ulnar rotation and the movement away from the head', 'Source-persona consistency']}


HANDSHAPES['1'] = handshape_1


def handshape_i(row, c):
    """I hand (THIN, variation 0; ASL-LEX i): the little finger extended (palmward and middle-joint bend at most
    finger_extension_max_rad), the index, middle and ring fingers closed at the knuckles and middle joints, and the thumb across
    them (thumb.cross_m at most thumb_cross_max_m, as for the S hand)."""
    f = row['fingers']
    little = f['pinky']['mcp_palmar_flexion_rad'] <= c['finger_extension_max_rad'] and f['pinky']['pip_flexion_rad'] <= c['finger_extension_max_rad']
    closed = all(f[k]['mcp_palmar_flexion_rad'] >= c['finger_mcp_flexion_min_rad'] and f[k]['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad']
                 for k in ('index', 'middle', 'ring'))
    return bool(little and closed and row['thumb']['cross_m'] <= c['thumb_cross_max_m'])


HANDSHAPES['I'] = handshape_i


def handshape_f(row, c):
    """F hand (FAMILY; ASL-LEX f): the middle, ring and little fingers straight (at most finger_extension_max_rad at the knuckle
    and middle joint), the index curved (knuckle at least index_curve_min_rad) with its tip on the thumb tip (thumb.index_tip_m
    at most thumb_index_tip_max_m): a ring of index and thumb."""
    f = row['fingers']
    straight = all(f[k]['mcp_palmar_flexion_rad'] <= c['finger_extension_max_rad'] and f[k]['pip_flexion_rad'] <= c['finger_extension_max_rad']
                   for k in ('middle', 'ring', 'pinky'))
    ring = f['index']['mcp_palmar_flexion_rad'] >= c['index_curve_min_rad'] and row['thumb'].get('index_tip_m', 1.) <= c['thumb_index_tip_max_m']
    return bool(straight and ring)


HANDSHAPES['F'] = handshape_f


def handshape_h(row, c):
    """H hand: index and middle extended side by side, ring and little closed at the knuckles and middle joints."""
    f = row['fingers']
    straight = all(f[k]['mcp_palmar_flexion_rad'] <= c['finger_extension_max_rad'] and f[k]['pip_flexion_rad'] <= c['finger_extension_max_rad']
                   for k in ('index', 'middle'))
    closed = all(f[k]['mcp_palmar_flexion_rad'] >= c['finger_mcp_flexion_min_rad'] and f[k]['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad']
                 for k in ('ring', 'pinky'))
    return bool(straight and closed and abs(row['finger_spread_rad']['index_middle']) <= c['finger_together_max_rad'])


HANDSHAPES['H'] = handshape_h


def _twist(rows, first, last):
    """Rotation of the hand about its own finger (metacarpal) axis since frame first: the twist part of a swing-twist split."""
    start = Rotation.from_quat(rows[first]['hand_quaternion_xyzw'])
    q = np.array([(start.inv() * Rotation.from_quat(r['hand_quaternion_xyzw'])).as_quat() for r in rows[first:last + 1]])
    return np.unwrap(2 * np.arctan2(q[:, 0], q[:, 3]))


def _finger_axis_twist(rows, first, last, dominance):
    """Cumulative turn of the hand about its own finger (metacarpal) axis from frame first, counting only steps whose
    turn about that axis is at least dominance times the change of finger direction in the same step: a forearm twist,
    not the arm carrying the hand to a new place and pointing direction."""
    R = Rotation.from_quat([r['hand_quaternion_xyzw'] for r in rows[first:last + 1]])
    if len(R) < 2:
        return np.zeros(len(R))
    step = (R[:-1].inv() * R[1:]).as_quat()  # each step in the hand frame at its start
    turn = (2 * np.arctan2(step[:, 0], step[:, 3]) + np.pi) % (2 * np.pi) - np.pi
    swing = (Rotation.from_quat(step) * Rotation.from_rotvec(np.outer(-turn, [1., 0., 0.]))).magnitude()
    return np.concatenate([[0.], np.cumsum(np.where(np.abs(turn) >= dominance * swing, turn, 0.))])


def _reversals(x, hysteresis):
    """Direction changes of a signal, each counted once it has moved hysteresis back from its last extreme."""
    count, direction, extreme = 0, 0, x[0]
    for v in x[1:]:
        if direction == 0:
            if abs(v - extreme) >= hysteresis:
                direction, extreme = (1 if v > extreme else -1), v
        elif (v - extreme) * direction > 0:
            extreme = v
        elif abs(v - extreme) >= hysteresis:
            count, direction, extreme = count + 1, -direction, v
    return count


def score_contact_motion(rows, criteria, joint_limits):
    """Require a hand point on one body site with a local movement made there (CANDY).

    forearm_twist (candy_1): within one contact (handshape held, point within the
    contact bands for at least contact_min_s) the hand turns about its finger axis
    over a span of twist_min_rad with twist_reversals_min reversals.
    finger_flexion_in_place (who): at least one contact, and within one run of at least
    flexion_run_min_s in which the hand stays still (the palm centre within hand_still_max_m
    of where it was at the first contact) while the other fingers stay closed, the flexion
    finger's bend (knuckle plus middle joint) spans flexion_span_min_rad and reverses at least
    flexion_reversals_min times. The hand, not the tip, must stay: the fold skill bends the
    knuckle too and carries the tip up to 12 cm from the site, returning it at each straightening.
    finger_flexion (candy_2): brushes_min brushes. A brush is a contact after which the
    selected fingers start to bend (one of them by bend_onset_rad more than at the
    contact) while the point is still within release_min_m of the surface, and every
    selected finger reaches flexion_min_rad within brush_window_s of the contact's end
    and before the next contact. Every signal comes from measured rigid-body poses;
    thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times = np.array([r['t'] for r in rows], float)
    joints = np.array([r['joint_positions_rad'] for r in rows], float)
    centers = np.array([r['palm_center_body_m'] for r in rows], float)
    site, point = c['contact_site'], c['contact_point']
    normal = np.array([r['site_offsets'][site][point]['normal_m'] for r in rows], float)
    lateral = np.array([r['site_offsets'][site][point]['lateral_m'] for r in rows], float)
    finite = bool(all(np.isfinite(x).all() for x in (times, joints, centers, normal, lateral)))
    monotonic = bool(np.all(np.diff(times) > 0))
    max_gap = float(np.max(np.diff(times)))
    if not finite or not monotonic or max_gap > c['max_sample_gap_s'] + 1e-8:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Nonfinite, nonmonotonic or discontinuous physical measurements',
                'finite': finite, 'monotonic': monotonic, 'max_sample_gap_s': max_gap}
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    lo, hi = c['contact_normal_band_m']
    on = shape & (normal >= lo) & (normal <= hi) & (lateral <= c['contact_lateral_max_m'])
    contacts = _contact_events(on, times, c['contact_min_s'], normal, lateral)
    moves = []
    if c['local_movement'] == 'forearm_twist':
        for e in contacts:
            angle = _twist(rows, e['start_index'], e['end_index'])
            span, turns = float(np.ptp(angle)), _reversals(angle, c['twist_reversal_min_rad'])
            moves.append({**e, 'twist_span_rad': span, 'twist_reversals': turns,
                          'met': span >= c['twist_min_rad'] and turns >= c['twist_reversals_min']})
        motion_ok = any(m['met'] for m in moves)
    elif c['local_movement'] == 'finger_flexion':
        mcp = np.array([[r['fingers'][f]['mcp_palmar_flexion_rad'] for f in c['flexion_fingers']] for r in rows])
        for k, e in enumerate(contacts):
            stop = contacts[k + 1]['start_index'] if k + 1 < len(contacts) else len(rows)
            frames = [i for i in range(e['start_index'], stop) if times[i] <= times[e['end_index']] + c['brush_window_s']]
            # The bend starts once a flexion finger has bent bend_onset_rad more than at the contact.
            onset = next((i for i in frames if np.any(mcp[i] - mcp[e['start_index']] >= c['bend_onset_rad'])), None)
            peak = mcp[frames].max(axis=0)
            on_surface = onset is not None and normal[onset] < c['release_min_m']
            moves.append({**e, 'bend_onset_s': None if onset is None else float(times[onset]),
                          'bend_onset_normal_m': None if onset is None else float(normal[onset]),
                          'max_flexion_rad': dict(zip(c['flexion_fingers'], peak.tolist())),
                          'met': bool(on_surface and np.all(peak >= c['flexion_min_rad']))})
        motion_ok = sum(m['met'] for m in moves) >= c['brushes_min']
    elif c['local_movement'] == 'finger_flexion_in_place':
        # The bending finger leaves the handshape, so the run needs only the other fingers closed and the point near the site.
        others = [k for k in ('index', 'middle', 'ring', 'pinky') if k != c['flexion_finger']]
        closed = np.array([all(r['fingers'][k]['mcp_palmar_flexion_rad'] >= c['finger_mcp_flexion_min_rad']
                               and r['fingers'][k]['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad'] for k in others) for r in rows])
        anchor = centers[contacts[0]['start_index']] if contacts else None
        still = (np.linalg.norm(centers - anchor, axis=1) <= c['hand_still_max_m']) if contacts else np.zeros(len(rows), bool)
        bend = np.array([r['fingers'][c['flexion_finger']]['mcp_palmar_flexion_rad'] + r['fingers'][c['flexion_finger']]['pip_flexion_rad']
                         for r in rows])
        for e in _contact_events(still & closed, times, c['flexion_run_min_s'], normal, lateral):
            series = bend[e['start_index']:e['end_index'] + 1]
            span, turns = float(np.ptp(series)), _reversals(series, c['flexion_reversal_min_rad'])
            moves.append({**e, 'flexion_span_rad': span, 'flexion_reversals': turns,
                          'met': span >= c['flexion_span_min_rad'] and turns >= c['flexion_reversals_min']})
        motion_ok = bool(contacts) and any(m['met'] for m in moves)
    else:
        raise ValueError(f"Unknown local movement {c['local_movement']}")
    window = c['final_hold_s']
    first = max(0, int(np.searchsorted(times, times[-1] - window, side='right') - 1))
    span = times[first:]
    speed = np.linalg.norm(np.diff(centers[first:], axis=0), axis=1) / np.diff(span) if len(span) > 1 else np.array([np.inf])
    quats = Rotation.from_quat([r['hand_quaternion_xyzw'] for r in rows[first:]])
    spin = (quats[1:] * quats[:-1].inv()).magnitude() / np.diff(span) if len(span) > 1 else np.array([np.inf])
    final_ok = bool(span[-1] - span[0] >= window - 1e-8 and speed.max() <= c['final_hold_speed_max_m_s']
                    and spin.max() <= c['final_hold_angular_speed_max_rad_s'])
    lo_q, hi_q = np.array(joint_limits, float).T
    tolerance = c['joint_limit_tolerance_rad']
    limit_ok = bool(np.all(joints >= lo_q - tolerance) and np.all(joints <= hi_q + tolerance))
    anchor = max(r['base_anchor_error_m'] for r in rows)
    depth = min(r['hand_hull_distance_min_m'] for r in rows)
    physical = {'finite_measurements': finite, 'monotonic_time': monotonic, 'welded_base': anchor <= c['base_anchor_max_error_m'],
                'joint_limits': limit_ok, 'no_deep_body_interpenetration': depth >= -c['penetration_max_m']}
    checks = {'site_contact_with_local_movement': motion_ok, 'final_stable_hold': final_ok, **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_SITE_CONTACT_LOCAL_MOVEMENT_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'contacts': moves, 'contact_count': len(contacts),
            'movement_count': sum(m['met'] for m in moves), 'fraction_handshape': float(shape.mean()),
            'min_hand_hull_distance_m': float(depth), 'max_base_anchor_error_m': float(anchor), 'max_sample_gap_s': max_gap,
            'final_window_s': float(span[-1] - span[0]), 'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Physical self-contact force (geometric contact only)',
                           'Source-persona consistency']}


def handshape_b(row, c):
    """B hand: all four fingers extended (palmward and middle-joint bend at most the extension
    bound) and held together (each neighbouring pair at most finger_together_max_rad apart)."""
    straight = all(f['mcp_palmar_flexion_rad'] <= c['finger_extension_max_rad'] and f['pip_flexion_rad'] <= c['finger_extension_max_rad']
                   for f in row['fingers'].values())
    return bool(straight and all(abs(v) <= c['finger_together_max_rad'] for v in row['finger_spread_rad'].values()))


HANDSHAPES['B'] = handshape_b


def handshape_c5(row, c):
    """Curved 5 (BOWLING): every finger bent at the knuckle and the middle joint by more than the extension bound and
    less than the closure bounds (curved, neither straight nor closed), the fingers spread and the thumb open."""
    curved = all(c['finger_extension_max_rad'] < f['mcp_palmar_flexion_rad'] < c['finger_mcp_flexion_min_rad']
                 and c['finger_extension_max_rad'] < f['pip_flexion_rad'] < c['finger_pip_flexion_min_rad'] for f in row['fingers'].values())
    return bool(curved and sum(row['finger_spread_rad'].values()) >= c['finger_fan_min_rad']
                and row['thumb_extension_m'] >= c['thumb_extension_min_m'])


HANDSHAPES['C5'] = handshape_c5


def score_swing(rows, criteria, joint_limits):
    """Require one forward and upward swing of the hand in neutral space, ending palm up (BOWLING).

    The swing runs between two frames at most swing_max_s apart. It starts beside the body (palm centre at most
    swing_start_x_max_m forward and at most swing_start_z_max_m high) and ends in front (at least swing_end_x_min_m
    forward, height inside swing_end_z_m), gains at least swing_forward_min_m forward and swing_up_min_m upward, holds
    the handshape throughout and ends with the palm up (palm normal z at least palm_up_min). The hand must still be in
    that end zone, palm up, at the final hold: a hand that passes through the zone and goes on to shoulder height fails,
    as both calibration examples stop in front. Every signal comes from measured rigid-body poses; thresholds are frozen
    in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times = np.array([r['t'] for r in rows], float)
    joints = np.array([r['joint_positions_rad'] for r in rows], float)
    centers = np.array([r['palm_center_body_m'] for r in rows], float)
    up = np.array([r['palm_normal_body'][2] for r in rows], float)
    finite = bool(all(np.isfinite(x).all() for x in (times, joints, centers, up)))
    monotonic = bool(np.all(np.diff(times) > 0))
    max_gap = float(np.max(np.diff(times)))
    if not finite or not monotonic or max_gap > c['max_sample_gap_s'] + 1e-8:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Nonfinite, nonmonotonic or discontinuous physical measurements',
                'finite': finite, 'monotonic': monotonic, 'max_sample_gap_s': max_gap}
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    x, z = centers[:, 0], centers[:, 2]
    lo, hi = c['swing_end_z_m']
    start = shape & (x <= c['swing_start_x_max_m']) & (z <= c['swing_start_z_max_m'])
    end = shape & (x >= c['swing_end_x_min_m']) & (z >= lo) & (z <= hi) & (up >= c['palm_up_min'])
    broken = np.flatnonzero(~shape)
    swing = None
    for i in np.flatnonzero(start):
        stop = broken[broken > i][0] if np.any(broken > i) else len(rows)  # the handshape must hold from start to end
        for j in range(i + 1, stop):
            if times[j] - times[i] > c['swing_max_s']:
                break
            if end[j] and x[j] - x[i] >= c['swing_forward_min_m'] and z[j] - z[i] >= c['swing_up_min_m']:
                swing = {'start_s': float(times[i]), 'end_s': float(times[j]), 'start_index': int(i), 'end_index': int(j),
                         'start_palm_center_body_m': centers[i].tolist(), 'end_palm_center_body_m': centers[j].tolist(),
                         'forward_m': float(x[j] - x[i]), 'up_m': float(z[j] - z[i]), 'end_palm_up': float(up[j])}
                break
        if swing:
            break
    window = c['final_hold_s']
    first = max(0, int(np.searchsorted(times, times[-1] - window, side='right') - 1))
    span = times[first:]
    speed = np.linalg.norm(np.diff(centers[first:], axis=0), axis=1) / np.diff(span) if len(span) > 1 else np.array([np.inf])
    quats = Rotation.from_quat([r['hand_quaternion_xyzw'] for r in rows[first:]])
    spin = (quats[1:] * quats[:-1].inv()).magnitude() / np.diff(span) if len(span) > 1 else np.array([np.inf])
    final_ok = bool(span[-1] - span[0] >= window - 1e-8 and speed.max() <= c['final_hold_speed_max_m_s']
                    and spin.max() <= c['final_hold_angular_speed_max_rad_s'])
    lo_q, hi_q = np.array(joint_limits, float).T
    tolerance = c['joint_limit_tolerance_rad']
    limit_ok = bool(np.all(joints >= lo_q - tolerance) and np.all(joints <= hi_q + tolerance))
    anchor = max(r['base_anchor_error_m'] for r in rows)
    depth = min(r['hand_hull_distance_min_m'] for r in rows)
    physical = {'finite_measurements': finite, 'monotonic_time': monotonic, 'welded_base': anchor <= c['base_anchor_max_error_m'],
                'joint_limits': limit_ok, 'no_deep_body_interpenetration': depth >= -c['penetration_max_m']}
    ends_in_front = bool(x[-1] >= c['swing_end_x_min_m'] and lo <= z[-1] <= hi and up[-1] >= c['palm_up_min'])
    checks = {'forward_upward_swing_with_handshape': swing is not None, 'ends_in_front_palm_up': ends_in_front,
              'final_stable_hold': final_ok, **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_NEUTRAL_SPACE_SWING_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'swing': swing,
            'fraction_handshape': float(shape.mean()), 'min_hand_hull_distance_m': float(depth), 'max_base_anchor_error_m': float(anchor),
            'max_sample_gap_s': max_gap, 'final_window_s': float(span[-1] - span[0]), 'full_asl_semantic_validation': 'N/A',
            'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Arc shape of the path (only its end points are scored)',
                           'Source-persona consistency']}


def score_neutral_twist(rows, criteria, joint_limits):
    """Require a forearm twist of the hand held in neutral space (FINISH, one-handed variation).

    Within one continuous run of frames with the handshape held and the palm centre inside
    location_box_body_m, clear of the body, the hand's rotation about its own finger axis must span
    twist_min_rad and reverse at least twist_reversals_min times. Only steps whose turn about the
    finger axis is at least twist_axis_dominance_min times their change of finger direction count
    (ASL-LEX codes no path movement: raising or carrying the hand turns it too, and that is not the
    twist). Every signal comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times = np.array([r['t'] for r in rows], float)
    joints = np.array([r['joint_positions_rad'] for r in rows], float)
    centers = np.array([r['palm_center_body_m'] for r in rows], float)
    finite = bool(all(np.isfinite(x).all() for x in (times, joints, centers)))
    monotonic = bool(np.all(np.diff(times) > 0))
    max_gap = float(np.max(np.diff(times)))
    if not finite or not monotonic or max_gap > c['max_sample_gap_s'] + 1e-8:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Nonfinite, nonmonotonic or discontinuous physical measurements',
                'finite': finite, 'monotonic': monotonic, 'max_sample_gap_s': max_gap}
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    placed = np.array([in_location(r, c) for r in rows])
    runs = _contact_events(shape & placed, times, c['twist_run_min_s'], np.zeros(len(rows)), np.zeros(len(rows)))
    moves = []
    for e in runs:
        angle = _finger_axis_twist(rows, e['start_index'], e['end_index'], c['twist_axis_dominance_min'])
        span, turns = float(np.ptp(angle)), _reversals(angle, c['twist_reversal_min_rad'])
        moves.append({'start_s': e['start_s'], 'end_s': e['end_s'], 'twist_span_rad': span, 'twist_reversals': turns,
                      'met': span >= c['twist_min_rad'] and turns >= c['twist_reversals_min']})
    window = c['final_hold_s']
    first = max(0, int(np.searchsorted(times, times[-1] - window, side='right') - 1))
    span = times[first:]
    speed = np.linalg.norm(np.diff(centers[first:], axis=0), axis=1) / np.diff(span) if len(span) > 1 else np.array([np.inf])
    quats = Rotation.from_quat([r['hand_quaternion_xyzw'] for r in rows[first:]])
    spin = (quats[1:] * quats[:-1].inv()).magnitude() / np.diff(span) if len(span) > 1 else np.array([np.inf])
    final_ok = bool(span[-1] - span[0] >= window - 1e-8 and speed.max() <= c['final_hold_speed_max_m_s']
                    and spin.max() <= c['final_hold_angular_speed_max_rad_s'])
    lo_q, hi_q = np.array(joint_limits, float).T
    tolerance = c['joint_limit_tolerance_rad']
    limit_ok = bool(np.all(joints >= lo_q - tolerance) and np.all(joints <= hi_q + tolerance))
    anchor = max(r['base_anchor_error_m'] for r in rows)
    depth = min(r['hand_hull_distance_min_m'] for r in rows)
    physical = {'finite_measurements': finite, 'monotonic_time': monotonic, 'welded_base': anchor <= c['base_anchor_max_error_m'],
                'joint_limits': limit_ok, 'no_deep_body_interpenetration': depth >= -c['penetration_max_m']}
    checks = {'twist_in_place_with_handshape': any(m['met'] for m in moves), 'final_stable_hold': final_ok, **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_LOCATION_TWIST_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'twists': moves,
            'fraction_handshape': float(shape.mean()), 'fraction_location': float(placed.mean()),
            'min_hand_hull_distance_m': float(depth), 'max_base_anchor_error_m': float(anchor), 'max_sample_gap_s': max_gap,
            'final_window_s': float(span[-1] - span[0]), 'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'The two-handed citation form (this variation is one-handed)',
                           'Source-persona consistency']}


HANDSHAPES['S'] = handshape_s


def _final_hold_start(times, c):
    """Include the sample at or immediately before the final hold boundary."""
    return max(0, int(np.searchsorted(times, times[-1] - c['final_hold_s'], side='right') - 1))


def _hold_ok(rows, times, c):
    """A stable final hold of one hand: final_hold_s with the palm centre and the hand orientation nearly still."""
    window = c['final_hold_s']
    first = _final_hold_start(times, c)
    span = times[first:]
    centers = np.array([r['palm_center_body_m'] for r in rows[first:]], float)
    speed = np.linalg.norm(np.diff(centers, axis=0), axis=1) / np.diff(span) if len(span) > 1 else np.array([np.inf])
    quats = Rotation.from_quat([r['hand_quaternion_xyzw'] for r in rows[first:]])
    spin = (quats[1:] * quats[:-1].inv()).magnitude() / np.diff(span) if len(span) > 1 else np.array([np.inf])
    return bool(span[-1] - span[0] >= window - 1e-8 and speed.max() <= c['final_hold_speed_max_m_s']
                and spin.max() <= c['final_hold_angular_speed_max_rad_s'])


def _two_hand_trace(rows, c, joint_limits):
    """Validity and physical checks shared by the two-hand checkers; the result carries NOT_EVALUABLE when it fails."""
    times = np.array([r['t'] for r in rows], float)
    joints = np.array([r['joint_positions_rad'] for r in rows], float)
    centers = np.array([[r['palm_center_body_m'], r['left']['palm_center_body_m']] for r in rows], float)
    finite = bool(all(np.isfinite(x).all() for x in (times, joints, centers)))
    monotonic = bool(np.all(np.diff(times) > 0))
    max_gap = float(np.max(np.diff(times)))
    if not finite or not monotonic or max_gap > c['max_sample_gap_s'] + 1e-8:
        return times, {'outcome': 'NOT_EVALUABLE', 'reason': 'Nonfinite, nonmonotonic or discontinuous physical measurements',
                       'finite': finite, 'monotonic': monotonic, 'max_sample_gap_s': max_gap}
    lo_q, hi_q = np.array(joint_limits, float).T
    tolerance = c['joint_limit_tolerance_rad']
    limit_ok = bool(np.all(joints >= lo_q - tolerance) and np.all(joints <= hi_q + tolerance))
    anchor = max(r['base_anchor_error_m'] for r in rows)
    depth = min(min(r['hand_hull_distance_min_m'], r['left']['hand_hull_distance_min_m']) for r in rows)
    gap = min(r['hands_gap_m'] for r in rows)
    physical = {'finite_measurements': finite, 'monotonic_time': monotonic, 'welded_base': anchor <= c['base_anchor_max_error_m'],
                'joint_limits': limit_ok, 'no_deep_body_interpenetration': depth >= -c['penetration_max_m'],
                'hands_apart': gap >= c['hands_gap_min_m']}
    final_ok = _hold_ok(rows, times, c) and _hold_ok([r['left'] for r in rows], times, c)
    return times, {'physical': physical, 'final_ok': final_ok, 'min_hand_hull_distance_m': float(depth), 'min_hands_gap_m': float(gap),
                   'max_base_anchor_error_m': float(anchor), 'max_sample_gap_s': max_gap}


def _lateral_travel(centers, dominance):
    """Cumulative sideways (y) travel of a palm centre, counting only steps whose sideways part is at least dominance
    times the rest of the step: an in-and-out movement, not the arm raising or carrying the hand into place."""
    step = np.diff(np.asarray(centers, float), axis=0)
    side, rest = step[:, 1], np.linalg.norm(step[:, [0, 2]], axis=1)
    return np.concatenate([[0.], np.cumsum(np.where(np.abs(side) >= dominance * rest, side, 0.))])


_TWO_HAND_UNVERIFIED = ['Nonmanual markers', 'Expert ASL recognition', 'Contact between the two hands (not simulated; only their distance is checked)',
                        'Source-persona consistency']


def score_two_hand_opening(rows, criteria, joint_limits):
    """Require both hands to open together from handshape_start into handshape_end in neutral space (MANY).

    The left hand is measured as its mirror image, so both hands use the same bounds and box. For
    each hand, an opening is a frame with handshape_start inside location_box_body_m (clear of the
    body) followed within opening_max_s by a frame with handshape_end, the hand staying inside the
    box in between. At least openings_min right-hand openings must each have a left-hand opening
    completing within sync_max_s of it, and the episode must end with both hands still in
    handshape_end inside the box throughout final_hold_s (hands that open and close again fail, as the
    examples hold the open hands). Every signal comes from measured rigid-body poses; thresholds
    are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _two_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    hands = {'right': rows, 'left': [r['left'] for r in rows]}
    openings, placed_fraction = {}, {}
    for side, hand in hands.items():
        start = [HANDSHAPES[c['handshape_start']](r, c) for r in hand]
        end = [HANDSHAPES[c['handshape_end']](r, c) for r in hand]
        placed = [in_location(r, c) for r in hand]
        found, last = [], None
        for k in range(len(hand)):
            if not placed[k]:
                last = None
            elif start[k]:
                last = k
            elif end[k] and last is not None:
                if times[k] - times[last] <= c['opening_max_s']:
                    found.append({'closed_s': float(times[last]), 'open_s': float(times[k]), 'duration_s': float(times[k] - times[last])})
                last = None
        openings[side], placed_fraction[side] = found, float(np.mean(placed))
    paired = [o for o in openings['right'] if any(abs(o['open_s'] - p['open_s']) <= c['sync_max_s'] for p in openings['left'])]
    final_rows = rows[_final_hold_start(times, c):]
    ends_open = bool(all(HANDSHAPES[c['handshape_end']](hand, c) and in_location(hand, c)
                         for row in final_rows for hand in (row, row['left'])))
    physical = base['physical']
    checks = {'both_hands_open_together': len(paired) >= c['openings_min'], 'ends_open_in_place': ends_open,
              'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_HANDSHAPE_CHANGE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'openings': openings, 'paired_openings': len(paired),
            'fraction_location': placed_fraction, **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_gap_m',
                                                                          'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A', 'unverified': _TWO_HAND_UNVERIFIED}


def _one_hand_moves(centers, times, speed_max):
    """Per sample: exactly one of the two palms moves faster than speed_max while the other stands still."""
    speed = {side: np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(np.diff(times), 1e-9)] for side, p in centers.items()}
    return (speed['right'] > speed_max) != (speed['left'] > speed_max)


def score_two_hand_shake(rows, criteria, joint_limits):
    """Require both hands, palms up, to move in and out together in neutral space (WHAT, variation 1).

    The left hand is measured as its mirror image, so for both hands the lateral palm-centre
    coordinate y grows toward the body's midline. For each hand, within one run of at least
    shake_run_min_s with the handshape held, the palm up (palm normal z at least palm_up_min) and
    the palm centre inside location_box_body_m (clear of the body), the sideways travel must span
    shake_amplitude_min_m and reverse at least shake_reversals_min times (a reversal counts after
    shake_reversal_min_m of return). Only steps whose sideways part is at least
    shake_lateral_dominance_min times the rest of the step count, so carrying the hand into place
    is not a shake. Both hands must meet it within one run in which both are ready, counting only samples in which the two palms
    move or stand still together (speed above or at most final_hold_speed_max_m_s): one hand shaking while the other waits does
    not count (an overlap of the two hands' ready runs alone let them shake one after the other; found in the Codex review of
    PR #50 on the COMPUTER circles). The episode must end with both hands still palms up inside the box with the handshape
    throughout final_hold_s (the examples hold the hands there). Every signal comes from measured rigid-body poses; thresholds
    are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _two_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    hands = {'right': rows, 'left': [r['left'] for r in rows]}
    centers = {side: np.array([r['palm_center_body_m'] for r in hand], float) for side, hand in hands.items()}
    ready = {side: np.array([HANDSHAPES[c['handshape']](r, c) and r['palm_normal_body'][2] >= c['palm_up_min'] and in_location(r, c)
                             for r in hand]) for side, hand in hands.items()}
    solo = _one_hand_moves(centers, times, c['final_hold_speed_max_m_s'])
    shakes = {'right': [], 'left': []}
    for e in _contact_events(ready['right'] & ready['left'], times, c['shake_run_min_s'], np.zeros(len(rows)), np.zeros(len(rows))):
        keep = [k for k in range(e['start_index'], e['end_index'] + 1) if k == e['start_index'] or not solo[k]]
        for side in hands:
            y = _lateral_travel(centers[side][keep], c['shake_lateral_dominance_min'])
            span, turns = float(np.ptp(y)), _reversals(y, c['shake_reversal_min_m'])
            shakes[side].append({'start_s': e['start_s'], 'end_s': e['end_s'], 'lateral_span_m': span, 'reversals': turns,
                                 'met': span >= c['shake_amplitude_min_m'] and turns >= c['shake_reversals_min']})
    together = any(a['met'] and b['met'] for a, b in zip(shakes['right'], shakes['left']))
    final_rows = rows[_final_hold_start(times, c):]
    ends_up = bool(all(HANDSHAPES[c['handshape']](hand, c) and hand['palm_normal_body'][2] >= c['palm_up_min'] and in_location(hand, c)
                       for row in final_rows for hand in (row, row['left'])))
    physical = base['physical']
    checks = {'both_hands_shake_palms_up': together, 'ends_palms_up_in_place': ends_up, 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_PALM_UP_SHAKE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'shakes': shakes,
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_gap_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A', 'unverified': _TWO_HAND_UNVERIFIED}


def handshape_c(row, c):
    """C hand: the four fingers curved together (knuckle and middle joint each between the extension bound and the closure
    bounds, neighbouring fingers at most finger_together_max_rad apart) and the thumb open."""
    curved = all(c['finger_extension_max_rad'] < f['mcp_palmar_flexion_rad'] < c['finger_mcp_flexion_min_rad']
                 and c['finger_extension_max_rad'] < f['pip_flexion_rad'] < c['finger_pip_flexion_min_rad'] for f in row['fingers'].values())
    together = all(abs(v) <= c['finger_together_max_rad'] for v in row['finger_spread_rad'].values())
    return bool(curved and together and row['thumb_extension_m'] >= c['thumb_extension_min_m'])


HANDSHAPES['C'] = handshape_c


def _loops(points, radius_min):
    """Signed loops of a closed-enough planar path: its shoelace area over the area of the reference circle of radius_min."""
    p = np.asarray(points, float) - np.mean(points, axis=0)
    area = .5 * float(np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]))
    return area / (np.pi * radius_min ** 2)


def _first_still(centers, times, start, end, speed_max, still_s):
    """Index at which the palm first stands still (speed at most speed_max for still_s) within rows start..end, else None.

    COMPUTER version 1 counted the loops from the first frame inside the box, while the placement was still travelling,
    and the approach path added area (a still hand measured 0.55 reference loops, a line 0.99, a half loop 1.23).
    """
    since = None
    for i in range(start + 1, end + 1):
        if np.linalg.norm(centers[i] - centers[i - 1]) / (times[i] - times[i - 1]) <= speed_max:
            since = i - 1 if since is None else since
            if times[i] - times[since] >= still_s - 1e-8:
                return since
        else:
            since = None
    return None


def score_circle(rows, criteria, joint_limits):
    """Require a hand held in a location box to trace small circles there (COMPUTER, one-handed variation).

    Within one continuous run of frames with the handshape held, the palm centre inside location_box_body_m
    and at least no_contact_clearance_min_m clear of the body, the palm centre's path projected on
    circle_plane ('yz': the body's frontal plane) must enclose at least circles_min loops, measured as its
    signed shoelace area over the area of a circle of circle_radius_min_m (back-and-forth lines enclose
    nothing), and the episode must end with the hand still in the box with the handshape. With circle_start_still_s in
    the criteria (version 2) the loops are counted from the first standstill of the run. Every signal
    comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times = np.array([r['t'] for r in rows], float)
    joints = np.array([r['joint_positions_rad'] for r in rows], float)
    centers = np.array([r['palm_center_body_m'] for r in rows], float)
    finite = bool(all(np.isfinite(x).all() for x in (times, joints, centers)))
    monotonic = bool(np.all(np.diff(times) > 0))
    max_gap = float(np.max(np.diff(times)))
    if not finite or not monotonic or max_gap > c['max_sample_gap_s'] + 1e-8:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Nonfinite, nonmonotonic or discontinuous physical measurements',
                'finite': finite, 'monotonic': monotonic, 'max_sample_gap_s': max_gap}
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    placed = np.array([in_location(r, c) for r in rows])
    axes = {'yz': [1, 2], 'xz': [0, 2], 'xy': [0, 1]}[c['circle_plane']]
    moves = []
    for e in _contact_events(shape & placed, times, c['circle_run_min_s'], np.zeros(len(rows)), np.zeros(len(rows))):
        start, end = e['start_index'], e['end_index']
        if 'circle_start_still_s' in c:  # version 2: count from the first standstill, so the approach into the box adds no area
            start = _first_still(centers, times, start, end, c['circle_start_speed_max_m_s'], c['circle_start_still_s'])
        loops = _loops(centers[start:end + 1][:, axes], c['circle_radius_min_m']) if start is not None else 0.
        moves.append({'start_s': e['start_s'], 'end_s': e['end_s'], 'counted_from_s': None if start is None else float(times[start]),
                      'loops': float(loops), 'met': abs(loops) >= c['circles_min']})
    last = rows[-1]
    ends_in_place = bool(HANDSHAPES[c['handshape']](last, c) and in_location(last, c))
    lo_q, hi_q = np.array(joint_limits, float).T
    tolerance = c['joint_limit_tolerance_rad']
    limit_ok = bool(np.all(joints >= lo_q - tolerance) and np.all(joints <= hi_q + tolerance))
    anchor = max(r['base_anchor_error_m'] for r in rows)
    depth = min(r['hand_hull_distance_min_m'] for r in rows)
    physical = {'finite_measurements': finite, 'monotonic_time': monotonic, 'welded_base': anchor <= c['base_anchor_max_error_m'],
                'joint_limits': limit_ok, 'no_deep_body_interpenetration': depth >= -c['penetration_max_m']}
    checks = {'circles_in_place_with_handshape': any(m['met'] for m in moves), 'ends_in_place': ends_in_place,
              'final_stable_hold': _hold_ok(rows, times, c), **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_LOCATION_CIRCLE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'circles': moves,
            'fraction_handshape': float(shape.mean()), 'fraction_location': float(placed.mean()),
            'min_hand_hull_distance_m': float(depth), 'max_base_anchor_error_m': float(anchor), 'max_sample_gap_s': max_gap,
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'The two-handed citation form (this variation is one-handed)',
                           'Source-persona consistency']}


def _one_hand_trace(rows, c, joint_limits):
    """Validity and physical checks shared by the one-hand checkers added for B04 (BEFORE, THIN); NOT_EVALUABLE when invalid."""
    times = np.array([r['t'] for r in rows], float)
    joints = np.array([r['joint_positions_rad'] for r in rows], float)
    centers = np.array([r['palm_center_body_m'] for r in rows], float)
    finite = bool(all(np.isfinite(x).all() for x in (times, joints, centers)))
    monotonic = bool(np.all(np.diff(times) > 0))
    max_gap = float(np.max(np.diff(times)))
    if not finite or not monotonic or max_gap > c['max_sample_gap_s'] + 1e-8:
        return times, centers, {'outcome': 'NOT_EVALUABLE', 'reason': 'Nonfinite, nonmonotonic or discontinuous physical measurements',
                                'finite': finite, 'monotonic': monotonic, 'max_sample_gap_s': max_gap}
    lo_q, hi_q = np.array(joint_limits, float).T
    tolerance = c['joint_limit_tolerance_rad']
    anchor = max(r['base_anchor_error_m'] for r in rows)
    depth = min(r['hand_hull_distance_min_m'] for r in rows)
    physical = {'finite_measurements': finite, 'monotonic_time': monotonic, 'welded_base': anchor <= c['base_anchor_max_error_m'],
                'joint_limits': bool(np.all(joints >= lo_q - tolerance) and np.all(joints <= hi_q + tolerance)),
                'no_deep_body_interpenetration': depth >= -c['penetration_max_m']}
    return times, centers, {'physical': physical, 'final_ok': _hold_ok(rows, times, c), 'min_hand_hull_distance_m': float(depth),
                            'max_base_anchor_error_m': float(anchor), 'max_sample_gap_s': max_gap}


def _speeds(centers, times):
    """Palm-centre speed at each sample, from the previous sample (the first sample has none: infinite)."""
    return np.r_[np.inf, np.linalg.norm(np.diff(centers, axis=0), axis=1) / np.diff(times)]


def handshape_10(row, c):
    """10 hand: the A fist (four fingers closed, the thumb beside the fist rather than across the fingers) with the thumb
    extended away from it, its tip at least thumb_extension_min_m from the index knuckle."""
    return bool(handshape_a(row, c) and row['thumb_extension_m'] >= c['thumb_extension_min_m'])


HANDSHAPES['10'] = handshape_10


def score_location_hold(rows, criteria, joint_limits):
    """Require a handshape held still at a body-relative place, palm toward the body and the thumb up (BEFORE, variation 0).

    A hold is a run of at least hold_min_s in which the handshape holds, the palm centre lies inside location_box_body_m with
    hand.body_clearance_m at most near_body_max_m (at the body, not in front of it), the palm normal's body x is at most
    -palm_back_min (palm toward the body), the thumb tip lies at least thumb_up_min_m above the palm centre, and the palm centre
    moves at most hold_speed_max_m_s. Every signal comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, centers, base = _one_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    box = c['location_box_body_m']
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    placed = np.array([all(lo <= v <= hi for v, (lo, hi) in zip(r['palm_center_body_m'], (box['x'], box['y'], box['z'])))
                       and r['body_clearance_m'] <= c['near_body_max_m'] for r in rows])
    palm = np.array([r['palm_normal_body'][0] <= -c['palm_back_min'] for r in rows])
    thumb = np.array([r['hand_points_body_m']['thumb_tip'][2] - r['palm_center_body_m'][2] >= c['thumb_up_min_m'] for r in rows])
    still = _speeds(centers, times) <= c['hold_speed_max_m_s']
    holds = _contact_events(shape & placed & palm & thumb & still, times, c['hold_min_s'], np.zeros(len(rows)), np.zeros(len(rows)))
    physical = base['physical']
    checks = {'handshape_held_at_location': bool(holds), 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_LOCATION_HOLD_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()),
            'holds': [{k: e[k] for k in ('start_s', 'end_s')} for e in holds],
            'fraction_handshape': float(shape.mean()), 'fraction_location': float(placed.mean()), 'fraction_palm_back': float(palm.mean()),
            'fraction_thumb_up': float(thumb.mean()), 'fraction_all_but_still': float((shape & placed & palm & thumb).mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Body contact at the shoulder (seen in one of the two examples only)',
                           'The backward direction of the thumb (not measurable from the frontal source views)', 'Source-persona consistency']}


def score_face_stroke(rows, criteria, joint_limits):
    """Require a touch at a face site, then one downward stroke of the hand (THIN, variation 1). The four examples of this form
    use four different handshapes and touch with different hand parts, so neither is scored.

    A contact counts while, for one of contact_points, contact.site_offsets_m[contact_site][point].normal_m is inside
    contact_normal_band_m and its lateral_m is at most contact_lateral_max_m, for at least contact_min_s. A stroke follows a
    contact when, within stroke_max_s after the contact's last frame, the palm centre lies at least stroke_drop_min_m below its
    height at that frame and at or below stroke_end_z_max_m, having moved sideways (body y) at most 1/stroke_lateral_dominance_min
    of the drop; the forward component is not scored (a frontal source view does not show it). Every signal comes from measured
    rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, centers, base = _one_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    site, (lo, hi) = c['contact_site'], c['contact_normal_band_m']
    contacts = []
    for point in c['contact_points']:
        normal = np.array([r['site_offsets'][site][point]['normal_m'] for r in rows], float)
        lateral = np.array([r['site_offsets'][site][point]['lateral_m'] for r in rows], float)
        on = (normal >= lo) & (normal <= hi) & (lateral <= c['contact_lateral_max_m'])
        contacts += [{**e, 'point': point} for e in _contact_events(on, times, c['contact_min_s'], normal, lateral)]
    strokes = []
    for e in sorted(contacts, key=lambda e: e['end_index']):
        i0 = e['end_index']
        for j in range(i0 + 1, len(rows)):
            if times[j] - times[i0] > c['stroke_max_s'] + 1e-9:
                break
            drop = centers[i0][2] - centers[j][2]
            side = abs(centers[j][1] - centers[i0][1])
            if drop >= c['stroke_drop_min_m'] and centers[j][2] <= c['stroke_end_z_max_m'] and drop >= c['stroke_lateral_dominance_min'] * side:
                strokes.append({'contact_point': e['point'], 'contact_end_s': float(times[i0]), 'reached_s': float(times[j]),
                                'drop_m': float(drop), 'sideways_m': float(side), 'end_z_m': float(centers[j][2])})
                break
    physical = base['physical']
    checks = {'face_contact_then_downward_stroke': bool(strokes), 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_FACE_CONTACT_DOWNWARD_STROKE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()),
            'contacts': [{k: e[k] for k in ('point', 'start_s', 'end_s', 'min_normal_m', 'max_lateral_m')} for e in contacts],
            'face_strokes': strokes, **{k: base[k] for k in ('min_hand_hull_distance_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'The handshape (four different handshapes in the four examples)',
                           'Which hand part touches the face', 'The forward component of the stroke (not visible in frontal source views)',
                           'Source-persona consistency']}


def _real_left(row):
    """The left hand's palm centre and palm normal in the body frame (its measurements are mirror images: y negated back)."""
    flip = np.array([1., -1., 1.])
    return np.asarray(row['left']['palm_center_body_m'], float) * flip, np.asarray(row['left']['palm_normal_body'], float) * flip


def _hands_trace(rows, c, joint_limits):
    """Validity and physical checks of the two-hand contact checkers: both hands clear of the body and of each other within the
    penetration bounds, a stable end of both hands; NOT_EVALUABLE when the trace is invalid."""
    times, base = _two_hand_trace([{**r, 'hands_gap_m': np.inf} for r in rows], {**c, 'hands_gap_min_m': -np.inf}, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return times, base
    separation = min(r['hands_separation_m'] for r in rows)
    physical = {k: v for k, v in base['physical'].items() if k != 'hands_apart'}
    physical['hands_not_interpenetrating'] = separation >= -c['hands_penetration_max_m']
    return times, {**base, 'physical': physical, 'min_hands_separation_m': float(separation)}


def _rests_on_base(rows, times, c):
    """Frames at which the right palm centre moves at most rest_speed_max_m_s relative to the left one (all frames when the
    contract has no such bound). A hand resting on the other moves with it (in HELP 344 both hands sink together); touching and
    leaving at once does not rest: on the robot it stays in the contact band about 0.3 s anyway (HELP version 2 controls)."""
    if 'rest_speed_max_m_s' not in c:
        return np.ones(len(rows), bool)
    relative = np.array([np.asarray(r['palm_center_body_m'], float) - _real_left(r)[0] for r in rows])
    return _speeds(relative, times) <= c['rest_speed_max_m_s']


def score_two_hand_rest(rows, criteria, joint_limits):
    """Require the right hand to come down onto the left palm and rest there (HELP, variation 0).

    A rest is a run of at least contact_hold_min_s in which the right hand holds handshape, the left hand holds
    handshape_base with its palm up (real palm normal z at least palm_up_min) and its palm centre inside base_box_body_m, and the
    right region contact_region lies within contact_max_m of the left palm (hand_regions_m[contact_region|palm], never deeper
    than hands_penetration_max_m) with the right palm centre at least above_min_m above the left one. It must be a landing: within
    landing_window_s before the rest begins, the right palm centre was at least landing_drop_min_m higher than where the rest
    begins. Every signal comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    _exact_bounds(c, 'contact_max_m')
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _hands_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    box = c['base_box_body_m']
    left = [_real_left(r) for r in rows]
    right_shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    base_shape = np.array([HANDSHAPES[c['handshape_base']](r['left'], c) for r in rows])
    base_ok = np.array([n[2] >= c['palm_up_min'] and all(lo <= v <= hi for v, (lo, hi) in zip(p, (box['x'], box['y'], box['z'])))
                        for p, n in left])
    # Version 2 also requires the fist upright, thumb side up, resting on its little-finger edge (absent in version 1).
    touching = np.array([-c['hands_penetration_max_m'] <= r['hand_regions_m'][f"{c['contact_region']}|palm"] <= c['contact_max_m']
                         and r['palm_center_body_m'][2] - p[2] >= c['above_min_m']
                         and ('thumb_side_up_min' not in c or r['thumb_side_body'][2] >= c['thumb_side_up_min']) for r, (p, _) in zip(rows, left)])
    ready = right_shape & base_shape & base_ok & touching & _rests_on_base(rows, times, c)
    rests = []
    for e in _contact_events(ready, times, c['contact_hold_min_s'], np.zeros(len(rows)), np.zeros(len(rows))):
        i0 = e['start_index']
        before = [i for i in range(i0) if times[i0] - times[i] <= c['landing_window_s'] + 1e-9]
        drop = max((rows[i]['palm_center_body_m'][2] for i in before), default=-np.inf) - rows[i0]['palm_center_body_m'][2]
        rests.append({'start_s': e['start_s'], 'end_s': e['end_s'], 'landing_drop_m': float(drop), 'landing': bool(drop >= c['landing_drop_min_m'])})
    physical = base['physical']
    checks = {'right_hand_lands_and_rests_on_left_palm': any(r['landing'] for r in rests), 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_REST_ON_PALM_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'rests': rests,
            'fraction_right_handshape': float(right_shape.mean()), 'fraction_base_handshape': float(base_shape.mean()),
            'fraction_base_palm_up_in_box': float(base_ok.mean()), 'fraction_touching': float(touching.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_separation_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Contact force between the hands (geometric contact only)',
                           'The motion of the base hand (it bobs in one example and rises in the other)', 'Source-persona consistency']}



def score_two_hand_high_rest(rows, criteria, joint_limits):
    """Require the right hand to come down from at least shoulder height onto the left palm and rest there (GRADUATE, variation
    0): score_two_hand_rest (the handshapes, the base, the landing and the rest, upright and still on the palm), and a high
    approach: within high_approach_window_s before a landing rest begins, the right palm centre was at least at
    high_approach_z_min_m in the body frame (0: the shoulder line), in any orientation (the examples turn the hand on the way
    down). The height is absolute, not above the left palm: before the base is placed the left hand rests low at the side."""
    c = criteria
    s = score_two_hand_rest(rows, c, joint_limits)
    if s.get('outcome') == 'NOT_EVALUABLE':
        return s
    times = np.array([r['t'] for r in rows], float)
    z = np.array([r['palm_center_body_m'][2] for r in rows], float)
    for r in s['rests']:
        window = (times >= r['start_s'] - c['high_approach_window_s'] - 1e-9) & (times <= r['start_s'])
        r['highest_before_m'] = float(z[window].max()) if window.any() else None
        r['high_approach'] = bool(window.any() and z[window].max() >= c['high_approach_z_min_m'])
    checks = {'right_hand_comes_down_from_high_and_rests_on_left_palm': any(r['landing'] and r['high_approach'] for r in s['rests']),
              **s['checks']}
    return {**s, 'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_HIGH_REST_ON_PALM_CONTRACT',
            'checks': checks,
            'unverified': [u for u in s['unverified'] if not u.startswith('The motion of the base hand')]
                          + ['The circular movement before the landing (a loop in one example, an arc in the others)',
                             'The G thumb\'s direction (G against L)', 'The base hand\'s motion']}


def handshape_open(row, c):
    """Open spread hand of the 5 family (COMPUTER variation 1: 5 in one example, open-8 in the other): index, ring and little
    finger straight (knuckle and middle joint at most finger_extension_max_rad), the middle finger free, the fingers fanned
    (index-to-little spread at least finger_fan_min_rad) and the thumb open (thumb_extension_m at least thumb_extension_min_m)."""
    f = row['fingers']
    straight = all(f[k]['mcp_palmar_flexion_rad'] <= c['finger_extension_max_rad'] and f[k]['pip_flexion_rad'] <= c['finger_extension_max_rad']
                   for k in ('index', 'ring', 'pinky'))
    return bool(straight and sum(row['finger_spread_rad'].values()) >= c['finger_fan_min_rad'] and row['thumb_extension_m'] >= c['thumb_extension_min_m'])


HANDSHAPES['open'] = handshape_open


def score_two_hand_circle(rows, criteria, joint_limits):
    """Require both hands, held up and palm forward in front of their own shoulders, to trace loops at the same time (COMPUTER,
    variation 1).

    For each hand (the left measured as its mirror image, so both use the same box), within one run of at least circle_run_min_s
    with the handshape, the palm forward (palm normal x at least palm_forward_min), the fingers up (metacarpal z at least
    fingers_up_min) and the palm centre inside location_box_body_m clear of the body, the palm path projected on circle_plane
    encloses at least circles_min loops of a circle of circle_radius_min_m, counted from the run's first standstill (as COMPUTER
    variation 2). Both hands must meet it within one run in which both are ready, counted from the later of their first
    standstills and only over samples in which the two palms move or stand still together (speed above or at most
    circle_start_speed_max_m_s): one hand circling while the other waits does not count (Codex review of PR #50; an overlap of
    the two hands' ready runs alone let them circle one after the other). Mirror-image and same-direction loops both count (the
    two examples differ). Every signal comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _two_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    axes = {'yz': [1, 2], 'xz': [0, 2], 'xy': [0, 1]}[c['circle_plane']]
    hands = {'right': rows, 'left': [r['left'] for r in rows]}
    centers = {side: np.array([r['palm_center_body_m'] for r in hand], float) for side, hand in hands.items()}
    ready = {side: np.array([HANDSHAPES[c['handshape']](r, c) and r['palm_normal_body'][0] >= c['palm_forward_min']
                             and r['metacarpal_body'][2] >= c['fingers_up_min'] and in_location(r, c) for r in hand])
             for side, hand in hands.items()}
    solo = _one_hand_moves(centers, times, c['circle_start_speed_max_m_s'])
    circles = {'right': [], 'left': []}
    for e in _contact_events(ready['right'] & ready['left'], times, c['circle_run_min_s'], np.zeros(len(rows)), np.zeros(len(rows))):
        starts = [_first_still(centers[side], times, e['start_index'], e['end_index'], c['circle_start_speed_max_m_s'],
                               c['circle_start_still_s']) for side in hands]
        start = None if None in starts else max(starts)
        keep = [] if start is None else [k for k in range(start, e['end_index'] + 1) if k == start or not solo[k]]
        for side in hands:
            loops = _loops(centers[side][keep][:, axes], c['circle_radius_min_m']) if len(keep) > 2 else 0.
            circles[side].append({'start_s': e['start_s'], 'end_s': e['end_s'], 'counted_from_s': None if start is None else float(times[start]),
                                  'loops': float(loops), 'met': abs(loops) >= c['circles_min']})
    together = any(a['met'] and b['met'] for a, b in zip(circles['right'], circles['left']))
    physical = base['physical']
    checks = {'both_hands_circle_together': together, 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_CIRCLES_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'two_hand_circles': circles,
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_gap_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Mirror-image versus same-direction circling (the examples differ)',
                           'The middle finger (bent in one example, straight in the other)', 'Source-persona consistency']}



def score_two_hand_orbit_land(rows, criteria, joint_limits):
    """Require the right fist to pass under the left fist and then land on its top and rest there (YEAR, variation 0).

    A landing is a run of at least contact_hold_min_s in which both hands hold handshape and the right region contact_region lies
    within contact_max_m of the left region base_region (hand_regions_m[contact_region|base_region], never deeper than
    hands_penetration_max_m) with the right palm centre at least above_min_m above the left one and the right fist upright, its
    thumb side up (thumb_side_body z at least thumb_side_up_min), so that it rests on its little-finger edge. It must follow a loop
    past the left fist: within orbit_window_s before the landing begins, the right palm centre was first at least above_min_m above
    the left one and then at least below_min_m below it while within lateral_max_m of it sideways, having itself come down by at
    least above_min_m + below_min_m in between (a hand coming up from rest to land does not loop, nor does the left hand rising
    past a still right hand). The left hand may move (it does in all three examples). Every signal comes from measured rigid-body
    poses; thresholds are frozen in the contract.
    """
    c = criteria
    _exact_bounds(c, 'contact_max_m')
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _hands_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    left = [_real_left(r)[0] for r in rows]
    right = np.array([r['palm_center_body_m'] for r in rows], float)
    shapes = np.array([HANDSHAPES[c['handshape']](r, c) and HANDSHAPES[c['handshape']](r['left'], c) for r in rows])
    touching = np.array([-c['hands_penetration_max_m'] <= r['hand_regions_m'][f"{c['contact_region']}|{c['base_region']}"] <= c['contact_max_m']
                         and p[2] - l[2] >= c['above_min_m'] and r['thumb_side_body'][2] >= c['thumb_side_up_min']
                         for r, p, l in zip(rows, right, left)])
    under = np.array([l[2] - p[2] >= c['below_min_m'] and abs(p[1] - l[1]) <= c['lateral_max_m'] for p, l in zip(right, left)])
    over = np.array([p[2] - l[2] >= c['above_min_m'] for p, l in zip(right, left)])
    landings = []
    for e in _contact_events(shapes & touching, times, c['contact_hold_min_s'], np.zeros(len(rows)), np.zeros(len(rows))):
        i0 = e['start_index']
        window = [i for i in range(i0) if times[i0] - times[i] <= c['orbit_window_s'] + 1e-9]
        # Below the left fist after being above it, the right fist itself having come down past it (the left hand rising past a
        # still right hand is no loop): the highest earlier frame above the left fist is the one the descent is measured from.
        highest, below = None, []
        for i in window:
            if under[i] and highest is not None and right[highest][2] - right[i][2] >= c['above_min_m'] + c['below_min_m']:
                below.append(i)
            if over[i] and (highest is None or right[i][2] > right[highest][2]):
                highest = i
        landings.append({'start_s': e['start_s'], 'end_s': e['end_s'], 'passed_under': bool(below),
                         'under_s': float(times[below[-1]]) if below else None})
    physical = base['physical']
    checks = {'right_fist_passes_under_then_lands_on_left_fist': any(x['passed_under'] for x in landings),
              'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_ORBIT_AND_LANDING_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'landings': landings,
            'fraction_handshapes': float(shapes.mean()), 'fraction_touching': float(touching.mean()), 'fraction_under': float(under.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_separation_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Contact force between the hands (geometric contact only)',
                           'The full circle around the left fist (only the pass under it and the landing on top are scored)',
                           'The left hand\'s counter-movement', 'Source-persona consistency']}


def score_two_hand_depart(rows, criteria, joint_limits):
    """Require the right fingers to touch the left fingers and the right hand then to move away from the still left hand
    (BEFORE, variation 1).

    A contact is a run of at least contact_min_s with both hands holding handshape, both palms toward the body (palm normal x at
    most -palm_back_min; not scored when the contract has no palm_back_min) and hand_regions_m[contact_region|base_region] within contact_max_m (never deeper than
    hands_penetration_max_m). A departure follows it when, within depart_window_s after the contact's last frame, the right palm
    centre reaches depart_min_m from where it was at that frame while the left palm centre has stayed within base_still_max_m of
    its own position there, and moved at most base_follow_ratio_max times as far as the right one (a base, not a hand that
    follows). With depart_direction_body and depart_direction_min (THIN, variation 0; absent for BEFORE), the right palm centre's
    displacement at that frame must also point along depart_direction_body (body frame) with a cosine of at least
    depart_direction_min. Every signal comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    _exact_bounds(c, 'contact_max_m')
    direction = (np.asarray(c['depart_direction_body'], float) / np.linalg.norm(c['depart_direction_body'])
                 if 'depart_direction_body' in c else None)
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _hands_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    right = np.array([r['palm_center_body_m'] for r in rows], float)
    left = np.array([_real_left(r)[0] for r in rows], float)
    shapes = np.array([HANDSHAPES[c['handshape']](r, c) and HANDSHAPES[c['handshape']](r['left'], c) for r in rows])
    # Both palms toward the body when the contract sets palm_back_min (BEFORE); THIN leaves the palms unscored.
    palms = np.array([r['palm_normal_body'][0] <= -c['palm_back_min'] and r['left']['palm_normal_body'][0] <= -c['palm_back_min']
                      if 'palm_back_min' in c else True for r in rows])
    touching = np.array([-c['hands_penetration_max_m'] <= r['hand_regions_m'][f"{c['contact_region']}|{c['base_region']}"] <= c['contact_max_m']
                         for r in rows])
    departures = []
    for e in _contact_events(shapes & palms & touching, times, c['contact_min_s'], np.zeros(len(rows)), np.zeros(len(rows))):
        i0, reached = e['end_index'], None
        for j in range(i0 + 1, len(rows)):
            drift, away = np.linalg.norm(left[j] - left[i0]), np.linalg.norm(right[j] - right[i0])
            if times[j] - times[i0] > c['depart_window_s'] + 1e-9 or drift > c['base_still_max_m']:
                break
            if away >= c['depart_min_m']:
                along = True if direction is None else float((right[j] - right[i0]) @ direction) >= c['depart_direction_min'] * away
                reached = j if drift <= c['base_follow_ratio_max'] * away and along else None
                break
        departures.append({'contact_start_s': e['start_s'], 'contact_end_s': e['end_s'],
                           'departed_s': None if reached is None else float(times[reached])})
    physical = base['physical']
    checks = {'fingers_touch_then_right_hand_departs': any(d['departed_s'] is not None for d in departures),
              'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_CONTACT_AND_DEPARTURE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'departures': departures,
            'fraction_handshapes': float(shapes.mean()), 'fraction_palms_back': float(palms.mean()), 'fraction_touching': float(touching.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_separation_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': (['Nonmanual markers', 'Expert ASL recognition', 'Contact force between the hands (geometric contact only)',
                            'Which finger surfaces touch (fingertips in one example, the back of the right fingers on the palm side of the '
                            'left fingers in the other)', 'The direction of the departure (up in one example, sideways in the other)',
                            'Source-persona consistency'] if direction is None else
                           ['Nonmanual markers', 'Expert ASL recognition', 'Contact force between the hands (geometric contact only)',
                            'Which parts of the little fingers touch (the tips in both examples)',
                            'Where the hands are (both examples hold the left hand at the nose; ASL-LEX codes neutral space)',
                            'Source-persona consistency'])}


def _along_forearm(row):
    """The right palm centre relative to the left forearm (elbow and wrist link origins, body frame): distance along it from the
    wrist toward the elbow, the forearm length, the height of the palm centre above the forearm axis there, and the unit vector
    from the wrist toward the elbow."""
    elbow, wrist = (np.asarray(row['left_forearm_body_m'][k], float) for k in ('elbow', 'wrist'))
    length = float(np.linalg.norm(elbow - wrist))
    toward_elbow = (elbow - wrist) / length
    offset = np.asarray(row['palm_center_body_m'], float) - wrist
    along = float(offset @ toward_elbow)
    return along, length, float((offset - along * toward_elbow)[2]), toward_elbow


# The right hand's regions (its forearm excluded) whose distance to the left forearm counts.
RIGHT_HAND_REGIONS = ('palm', 'fingers', 'little_side', 'index_side', 'thumb')


def score_two_hand_forearm_pass(rows, criteria, joint_limits):
    """Require the right hand to move along the top of the left forearm, held across the body, from the wrist toward the elbow
    (COMPUTER, variation 0).

    The base: the left forearm (elbow to wrist) points across the body, toward the right, at least forearm_across_min of its
    direction (body y at most -forearm_across_min), within forearm_level_max of level (|z| at most), with the wrist at or beyond
    the midline (y at most wrist_y_max_m) and the middle of the forearm at a height inside forearm_height_m. The right hand holds
    handshape and is over the forearm when a right hand region lies within near_forearm_max_m of the left forearm (collider
    hulls), its palm centre between above_axis_min_m and above_axis_max_m above the forearm axis and between the wrist and the
    elbow (with forearm_margin_m beyond either end). A pass: over the forearm within start_fraction_max of its length from the
    wrist, and later, within pass_window_s, over it again at least pass_fraction_min of its length further toward the elbow,
    the right palm centre itself having moved that far along the forearm (a forearm sliding under a still hand is no pass).
    Contact is not required (it is not established in two of the three examples). Every signal comes from measured rigid-body
    poses; thresholds are frozen in the contract.
    """
    c = criteria
    _exact_bounds(c, 'near_forearm_max_m')
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _hands_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    lo, hi = c['forearm_height_m']
    trace = []
    for r in rows:
        along, length, height, toward_elbow = _along_forearm(r)
        elbow, wrist = (np.asarray(r['left_forearm_body_m'][k], float) for k in ('elbow', 'wrist'))
        across = (toward_elbow[1] >= c['forearm_across_min'] and abs(toward_elbow[2]) <= c['forearm_level_max']
                  and wrist[1] <= c['wrist_y_max_m'] and lo <= (elbow[2] + wrist[2]) / 2 <= hi)
        near = min(r['hand_regions_m'][f'{k}|forearm'] for k in RIGHT_HAND_REGIONS) <= c['near_forearm_max_m']
        over = bool(across and near and HANDSHAPES[c['handshape']](r, c) and c['above_axis_min_m'] <= height <= c['above_axis_max_m']
                    and -c['forearm_margin_m'] <= along <= length + c['forearm_margin_m'])
        trace.append((over, along, length, toward_elbow, bool(across)))
    palms = np.array([r['palm_center_body_m'] for r in rows], float)
    passes = []
    for i, (over, along, length, toward_elbow, _) in enumerate(trace):
        if not over or along > c['start_fraction_max'] * length:
            continue
        for j in range(i + 1, len(rows)):
            if times[j] - times[i] > c['pass_window_s'] + 1e-9:
                break
            reach = c['pass_fraction_min'] * length
            if trace[j][0] and trace[j][1] - along >= reach and (palms[j] - palms[i]) @ toward_elbow >= reach:
                passes.append({'start_s': float(times[i]), 'reached_s': float(times[j]), 'from_fraction': along / length,
                               'to_fraction': trace[j][1] / length, 'own_travel_m': float((palms[j] - palms[i]) @ toward_elbow),
                               'forearm_length_m': length})
                break
        if passes:
            break
    physical = base['physical']
    checks = {'hand_moves_along_forearm_toward_elbow': bool(passes), 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_FOREARM_PASS_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'passes': passes,
            'fraction_forearm_across': float(np.mean([t[4] for t in trace])), 'fraction_over_forearm': float(np.mean([t[0] for t in trace])),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_separation_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Contact with the forearm (not established in two of the three examples)',
                           'A forearm fully across the body (the examples hold it at about 90 degrees; the G1 reaches about 50)',
                           'The path between the two ends (loops in two examples, an arc in the third) and the number of passes',
                           'The base handshape (a loose fist in two examples, a flat hand in the third)', 'Source-persona consistency']}


def handshape_index_middle(row, c):
    """Index and middle fingers extended (knuckle and middle joint each at most finger_extension_max_rad), the other fingers and
    the thumb free: what the open-B hands of WALK 352 and 354 and the 3 hands of 353 share."""
    return all(row['fingers'][f][k] <= c['finger_extension_max_rad'] for f in ('index', 'middle')
               for k in ('mcp_palmar_flexion_rad', 'pip_flexion_rad'))


HANDSHAPES['index_middle'] = handshape_index_middle


def _forearm_across(row, c):
    """The left forearm held level across the body as a base (score_two_hand_forearm_pass's base, the same bounds)."""
    _, _, _, toward_elbow = _along_forearm(row)
    elbow, wrist = (np.asarray(row['left_forearm_body_m'][k], float) for k in ('elbow', 'wrist'))
    lo, hi = c['forearm_height_m']
    return bool(toward_elbow[1] >= c['forearm_across_min'] and abs(toward_elbow[2]) <= c['forearm_level_max']
                and wrist[1] <= c['wrist_y_max_m'] and lo <= (elbow[2] + wrist[2]) / 2 <= hi)


def score_two_hand_forearm_rest(rows, criteria, joint_limits):
    """Require the right hand to come down onto the top of the left forearm, held across the body, and rest there (TABLE,
    variation 0).

    The base: as in score_two_hand_forearm_pass, the left forearm (elbow to wrist) points across the body, toward the right, at
    least forearm_across_min of its direction (body y at most -forearm_across_min), within forearm_level_max of level, with the
    wrist at or beyond the midline (y at most wrist_y_max_m) and the middle of the forearm at a height inside forearm_height_m.
    On the forearm: with the base in place, the right hand holds handshape with its palm down (palm normal z at most
    -palm_down_min), one of contact_regions lies within contact_max_m of the left forearm (hand_regions_m["<region>|forearm"],
    never deeper than hands_penetration_max_m), and the right palm centre lies at least above_axis_min_m above the forearm axis
    and, along it, from along_min_fraction of its length from the wrist to forearm_margin_m beyond the elbow (on the forearm,
    not on the wrist or the hand). A rest: a run of at least contact_hold_min_s on the forearm in which the right palm centre
    moves at most rest_speed_max_m_s relative to the middle of the forearm. It must be a landing: within landing_window_s
    before the rest begins, the right palm centre was at least landing_drop_min_m higher than where the rest begins. At least
    rests_min rests. Every signal comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    _exact_bounds(c, 'contact_max_m')
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _hands_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    across = np.array([_forearm_across(r, c) for r in rows])
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    palm_down = np.array([r['palm_normal_body'][2] <= -c['palm_down_min'] for r in rows])
    placed = []
    for r in rows:
        along, length, height, _ = _along_forearm(r)
        touch = min(r['hand_regions_m'][f'{k}|forearm'] for k in c['contact_regions'])
        placed.append(bool(-c['hands_penetration_max_m'] <= touch <= c['contact_max_m'] and height >= c['above_axis_min_m']
                           and c['along_min_fraction'] * length <= along <= length + c['forearm_margin_m']))
    placed = np.array(placed)
    middle = np.array([(np.asarray(r['left_forearm_body_m']['elbow'], float) + np.asarray(r['left_forearm_body_m']['wrist'], float)) / 2
                       for r in rows])
    relative = np.array([r['palm_center_body_m'] for r in rows], float) - middle
    still = _speeds(relative, times) <= c['rest_speed_max_m_s']
    ready = across & shape & palm_down & placed & still
    rests = []
    for e in _contact_events(ready, times, c['contact_hold_min_s'], np.zeros(len(rows)), np.zeros(len(rows))):
        i0 = e['start_index']
        before = [i for i in range(i0) if times[i0] - times[i] <= c['landing_window_s'] + 1e-9]
        drop = max((rows[i]['palm_center_body_m'][2] for i in before), default=-np.inf) - rows[i0]['palm_center_body_m'][2]
        rests.append({'start_s': e['start_s'], 'end_s': e['end_s'], 'landing_drop_m': float(drop), 'landing': bool(drop >= c['landing_drop_min_m'])})
    physical = base['physical']
    checks = {'right_hand_lands_and_rests_on_left_forearm': sum(r['landing'] for r in rests) >= c['rests_min'],
              'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_REST_ON_FOREARM_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'rests': rests,
            'fraction_forearm_across': float(across.mean()), 'fraction_right_handshape': float(shape.mean()),
            'fraction_palm_down': float(palm_down.mean()), 'fraction_on_forearm': float(placed.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_separation_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Contact force between the arms (geometric contact only)',
                           'The right forearm lying on the left one (the examples rest the forearm as well as the hand; the hand alone is scored)',
                           'A forearm fully across the body (the examples hold it at about 90 degrees; the G1 reaches about 50)',
                           'The number of taps (two in one example, one in the other)', 'The left handshape (flat in both examples)',
                           'Source-persona consistency']}


def score_two_hand_alternate(rows, criteria, joint_limits):
    """Require the two hands to change in turn between a flat state and a turned-in state, one in each, swapping at least
    swaps_min times in a row (WALK, variation 0).

    Flat: the palm down (palm normal body z at most -flat_min). Turned in: the palm toward the body (palm normal body x at most
    -turned_min), by flexing at the wrist (354) or by bringing the forearm across the chest (352, 353). Both hands hold handshape
    inside the mirrored location_box_body_m (the left hand as its mirror image). A phase is a run of at least state_min_s with
    the right hand flat and the left turned in, or the reverse; a swap is a phase followed by the opposite one within
    swap_gap_max_s (phases of the same kind closer than that count as one). Contact is not scored (none in the examples). Every
    signal comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _two_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    box = c['location_box_body_m']
    ready = lambda h: (HANDSHAPES[c['handshape']](h, c)
                       and all(lo <= v <= hi for v, (lo, hi) in zip(h['palm_center_body_m'], (box['x'], box['y'], box['z']))))
    flat = lambda h: h['palm_normal_body'][2] <= -c['flat_min']
    turned = lambda h: h['palm_normal_body'][0] <= -c['turned_min']
    phase = np.array([0 if not (ready(r) and ready(r['left'])) else 1 if flat(r) and turned(r['left'])
                      else -1 if turned(r) and flat(r['left']) else 0 for r in rows])
    zeros = np.zeros(len(rows))
    runs = sorted((e['start_s'], e['end_s'], side) for side in (1, -1)
                  for e in _contact_events(phase == side, times, c['state_min_s'], zeros, zeros))
    swaps, chain, best = [], 0, 0
    for k in range(1, len(runs)):
        start, end, side = runs[k]
        last_start, last_end, last_side = runs[k - 1]
        near = start - last_end <= c['swap_gap_max_s'] + 1e-9
        if side == last_side and near:
            runs[k] = (last_start, end, side)  # one phase, briefly interrupted
            continue
        chain = chain + 1 if side != last_side and near else 0
        best = max(best, chain)
        if chain:
            swaps.append({'from_s': last_end, 'to_s': start, 'right_hand_now': 'flat' if side == 1 else 'turned_in'})
    physical = base['physical']
    checks = {'hands_alternate_flat_and_turned_in': best >= c['swaps_min'], 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_ALTERNATION_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'swaps_in_a_row': best, 'swaps': swaps,
            'fraction_in_phase_pattern': float(np.mean(phase != 0)),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_gap_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'How each hand changes state (a wrist flap in one example, '
                           'a forearm swing toward the front in the other two)', 'The ring and little fingers (extended in the B hands of '
                           'two examples, bent in the 3 hands of the third)', 'Source-persona consistency']}


def score_two_hand_palm_stroke(rows, criteria, joint_limits):
    """Require the right index to brush down across the still left palm (WHAT, variation 0).

    A stroke is a continuous run, at least contact_min_s long, of frames in which the right hand holds handshape (the 1 hand), the
    left hand holds handshape_base (the B hand) with its palm toward the right (its palm normal y in the body frame at most
    -base_palm_side_min), and the right contact_region lies within contact_max_m of one of the left base_regions
    (hand_regions_m["<contact_region>|<region>"], never deeper than hands_penetration_max_m). Within the run the right palm centre
    must reach stroke_min_m from where it was at the run's first frame, its displacement along stroke_direction_body with a cosine
    of at least stroke_direction_min, while the left palm centre stays within base_still_max_m of its own place there (the index
    moves along the palm; a palm that slides under a still index does not count). Every signal comes from measured rigid-body
    poses; thresholds are frozen in the contract.
    """
    c = criteria
    _exact_bounds(c, 'contact_max_m')
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _hands_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    right = np.array([r['palm_center_body_m'] for r in rows], float)
    left = np.array([_real_left(r)[0] for r in rows], float)
    direction = np.asarray(c['stroke_direction_body'], float) / np.linalg.norm(c['stroke_direction_body'])
    shapes = np.array([HANDSHAPES[c['handshape']](r, c) and HANDSHAPES[c['handshape_base']](r['left'], c) for r in rows])
    side = np.array([_real_left(r)[1][1] <= -c['base_palm_side_min'] for r in rows])
    gaps = np.array([min(r['hand_regions_m'][f"{c['contact_region']}|{g}"] for g in c['base_regions']) for r in rows])
    touching = (gaps <= c['contact_max_m']) & (gaps >= -c['hands_penetration_max_m'])
    strokes = []
    for e in _contact_events(shapes & side & touching, times, c['contact_min_s'], gaps, gaps):
        i0, best = e['start_index'], None
        for j in range(i0 + 1, e['end_index'] + 1):
            moved = right[j] - right[i0]
            away = float(np.linalg.norm(moved))
            if np.linalg.norm(left[j] - left[i0]) > c['base_still_max_m']:
                break
            if away >= c['stroke_min_m'] and float(moved @ direction) >= c['stroke_direction_min'] * away:
                best = j
                break
        strokes.append({'contact_start_s': e['start_s'], 'contact_end_s': e['end_s'], 'closest_m': e['min_normal_m'],
                        'stroked_s': None if best is None else float(times[best])})
    physical = base['physical']
    checks = {'index_brushes_down_the_left_palm': any(s['stroked_s'] is not None for s in strokes),
              'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_PALM_STROKE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'palm_strokes': strokes,
            'fraction_handshapes': float(shapes.mean()), 'fraction_base_palm_side': float(side.mean()), 'fraction_touching': float(touching.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_separation_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Contact force between the hands (geometric contact only)',
                           'Where the stroke starts (on the fingers in the example; on the robot the palm, which stands out from the '
                           'fingers)', 'Source-persona consistency']}


def score_two_hand_arc_meet(rows, criteria, joint_limits):
    """Require two F hands to start together, index sides touching with the palms forward, part, and meet again with the
    little-finger sides touching and the palms toward the body (FAMILY, variation 0).

    A start is a run of at least contact_min_s with both hands holding handshape, both palm normals x at least palm_forward_min and
    hand_regions_m["index_side|index_side"] within contact_max_m (never deeper than hands_penetration_max_m). After it the palm
    centres must part to at least apart_min_m, each hand at least out_min_m from the midline (both hands open the arc), and then
    an end follows: a run of at least end_hold_s with both hands holding handshape, both palm normals x at most -palm_back_min and
    hand_regions_m["little_side|little_side"] within the same band. Every signal comes from measured rigid-body poses; thresholds
    are frozen in the contract.
    """
    c = criteria
    _exact_bounds(c, 'contact_max_m')
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _hands_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    right = np.array([r['palm_center_body_m'] for r in rows], float)
    left = np.array([_real_left(r)[0] for r in rows], float)
    shapes = np.array([HANDSHAPES[c['handshape']](r, c) and HANDSHAPES[c['handshape']](r['left'], c) for r in rows])
    band = lambda key: np.array([-c['hands_penetration_max_m'] <= r['hand_regions_m'][key] <= c['contact_max_m'] for r in rows])
    forward = np.array([r['palm_normal_body'][0] >= c['palm_forward_min'] and _real_left(r)[1][0] >= c['palm_forward_min'] for r in rows])
    back = np.array([r['palm_normal_body'][0] <= -c['palm_back_min'] and _real_left(r)[1][0] <= -c['palm_back_min'] for r in rows])
    apart = (np.linalg.norm(right - left, axis=1) >= c['apart_min_m']) & (right[:, 1] <= -c['out_min_m']) & (left[:, 1] >= c['out_min_m'])
    starts = _contact_events(shapes & forward & band('index_side|index_side'), times, c['contact_min_s'], np.zeros(len(rows)), np.zeros(len(rows)))
    ends = _contact_events(shapes & back & band('little_side|little_side'), times, c['end_hold_s'], np.zeros(len(rows)), np.zeros(len(rows)))
    sequence = None
    for s in starts:
        parted = next((i for i in range(s['end_index'] + 1, len(rows)) if apart[i]), None)
        meet = None if parted is None else next((e for e in ends if e['start_index'] > parted), None)
        if meet is not None:
            sequence = {'start_s': s['start_s'], 'parted_s': float(times[parted]), 'met_s': meet['start_s'], 'held_until_s': meet['end_s']}
            break
    physical = base['physical']
    checks = {'index_sides_touch_then_part_then_little_sides_touch': sequence is not None, 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_ARC_MEET_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'sequence': sequence,
            'start_contacts': [{k: e[k] for k in ('start_s', 'end_s')} for e in starts], 'end_contacts': [{k: e[k] for k in ('start_s', 'end_s')} for e in ends],
            'fraction_handshapes': float(shapes.mean()), 'max_palm_separation_m': float(np.linalg.norm(right - left, axis=1).max()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_separation_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Contact force between the hands (geometric contact only)',
                           'The shape of the path between the contacts (out, up and round in the example)', 'Source-persona consistency']}


def score_site_turn_away(rows, criteria, joint_limits):
    """Require a handshape held at a body site with the palm toward the face, then turned away and carried off (HOT).

    A visit is a run of at least near_min_s in which the handshape holds, near_point lies in front of near_site (its
    site_offsets normal_m at most near_normal_max_m and lateral_m at most near_lateral_max_m) and the palm normal dotted
    with palm_axis is at least palm_axis_min (the palm toward the face). A visit counts when, at most turn_away_max_s after
    it ends, near_point is at least away_min_m from the site point with the palm normal dotted with palm_axis at most
    away_palm_axis_max (the palm turned away), the handshape held from the visit to that moment. Contact with the site is
    neither required nor excluded (ASL-LEX codes none for HOT); the hand may not sink into the body. Every signal comes
    from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, centers, base = _one_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    offsets = [r['site_offsets'][c['near_site']][c['near_point']] for r in rows]
    normal, lateral = np.array([o['normal_m'] for o in offsets]), np.array([o['lateral_m'] for o in offsets])
    toward = np.array([float(np.dot(r['palm_normal_body'], c['palm_axis'])) for r in rows])
    near = (normal <= c['near_normal_max_m']) & (lateral <= c['near_lateral_max_m'])
    facing = toward >= c['palm_axis_min']
    visits = _contact_events(shape & near & facing, times, c['near_min_s'], normal, lateral)
    away = (np.hypot(normal, lateral) >= c['away_min_m']) & (toward <= c['away_palm_axis_max'])
    moves = []
    for e in visits:
        later = np.flatnonzero(away[e['end_index'] + 1:])
        first = e['end_index'] + 1 + int(later[0]) if len(later) else None
        held = None if first is None else bool(shape[e['end_index']:first + 1].all())
        moves.append({'at_site_start_s': e['start_s'], 'at_site_end_s': e['end_s'], 'min_normal_m': e['min_normal_m'],
                      'max_lateral_m': e['max_lateral_m'], 'turned_away_s': None if first is None else float(times[first]),
                      'handshape_held_until_turned_away': held,
                      'met': bool(first is not None and held and times[first] - e['end_s'] <= c['turn_away_max_s'])})
    physical = base['physical']
    checks = {'handshape_at_site_palm_toward_face': bool(visits), 'turned_away_and_carried_off': any(m['met'] for m in moves),
              'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_AT_SITE_THEN_TURNED_AWAY_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'visits': moves,
            'fraction_handshape': float(shape.mean()), 'fraction_near_site': float(near.mean()),
            'fraction_palm_toward_face': float(facing.mean()), 'fraction_turned_away': float(away.mean()),
            'min_site_distance_m': float(np.hypot(normal, lateral).min()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'The speed of the turn (the citation form flicks away)',
                           'Whether the fingertips touch the lips (neither required nor excluded)', 'Source-persona consistency']}


def score_handshape_face_stroke(rows, criteria, joint_limits):
    """Require a touch at a face site with a scored handshape, then one downward stroke of the hand in that handshape
    (THANKSGIVING: the index of a G hand at the chin, then down to the chest).

    The geometry of score_face_stroke with the handshape scored. A contact counts while, for one of contact_points,
    contact.site_offsets_m[contact_site][point].normal_m is inside contact_normal_band_m and its lateral_m is at most
    contact_lateral_max_m, with the handshape, for at least contact_min_s. A stroke follows a contact when, within stroke_max_s
    after the contact's last frame, the palm centre lies at least stroke_drop_min_m below its height at that frame and at or
    below stroke_end_z_max_m, having moved sideways (body y) at most 1/stroke_lateral_dominance_min of the drop, the handshape
    held from the contact to that frame. Every signal comes from measured rigid-body poses; thresholds are frozen in the
    contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, centers, base = _one_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    site, (lo, hi) = c['contact_site'], c['contact_normal_band_m']
    contacts = []
    for point in c['contact_points']:
        normal = np.array([r['site_offsets'][site][point]['normal_m'] for r in rows], float)
        lateral = np.array([r['site_offsets'][site][point]['lateral_m'] for r in rows], float)
        on = (normal >= lo) & (normal <= hi) & (lateral <= c['contact_lateral_max_m']) & shape
        contacts += [{**e, 'point': point} for e in _contact_events(on, times, c['contact_min_s'], normal, lateral)]
    strokes = []
    for e in sorted(contacts, key=lambda e: e['end_index']):
        i0 = e['end_index']
        for j in range(i0 + 1, len(rows)):
            if times[j] - times[i0] > c['stroke_max_s'] + 1e-9 or not shape[j]:
                break  # too late, or the handshape was given up before the stroke was complete
            drop = centers[i0][2] - centers[j][2]
            side = abs(centers[j][1] - centers[i0][1])
            if drop >= c['stroke_drop_min_m'] and centers[j][2] <= c['stroke_end_z_max_m'] and drop >= c['stroke_lateral_dominance_min'] * side:
                strokes.append({'contact_point': e['point'], 'contact_end_s': float(times[i0]), 'reached_s': float(times[j]),
                                'drop_m': float(drop), 'sideways_m': float(side), 'end_z_m': float(centers[j][2])})
                break
    physical = base['physical']
    checks = {'face_contact_in_handshape': bool(contacts), 'downward_stroke_in_handshape': bool(strokes),
              'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_FACE_CONTACT_DOWNWARD_STROKE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()),
            'contacts': [{k: e[k] for k in ('point', 'start_s', 'end_s', 'min_normal_m', 'max_lateral_m')} for e in contacts],
            'face_strokes': strokes, 'fraction_handshape': float(shape.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'Whether the thumb lies along the index (G) or away from it (L)',
                           'Which part of the index finger touches the face', 'The direction the fingers point at the end',
                           'The forward component of the stroke (not visible in frontal source views)', 'Source-persona consistency']}


def score_site_squeeze(rows, criteria, joint_limits):
    """Require a fist held against a face site with its thumb side toward the face, closing more than once (ORANGE).

    A visit is a run of at least near_min_s in which near_point lies in front of near_site (its site_offsets normal_m at
    most near_normal_max_m and lateral_m at most near_lateral_max_m), the thumb side of the hand points toward the face
    (hand.thumb_side_body dotted with thumb_axis at least thumb_axis_min) and the hand touches the head
    (hand_hull_distance_min_m at most contact_max_m). Within one visit the four fingers must be closed (each bent palmward
    at least finger_mcp_flexion_min_rad at the knuckle and finger_pip_flexion_min_rad at the middle joint) at least
    min_closures times, each for at least closed_min_s, and between two closures all four must open (knuckle and middle
    joint at most finger_open_max_rad) for at least open_min_s. The thumb is not scored. Every signal comes from measured
    rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, centers, base = _one_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    closed = np.array([all(f['mcp_palmar_flexion_rad'] >= c['finger_mcp_flexion_min_rad'] and f['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad']
                           for f in r['fingers'].values()) for r in rows])
    opened = np.array([all(f['mcp_palmar_flexion_rad'] <= c['finger_open_max_rad'] and f['pip_flexion_rad'] <= c['finger_open_max_rad']
                           for f in r['fingers'].values()) for r in rows])
    offsets = [r['site_offsets'][c['near_site']][c['near_point']] for r in rows]
    normal, lateral = np.array([o['normal_m'] for o in offsets]), np.array([o['lateral_m'] for o in offsets])
    near = (normal <= c['near_normal_max_m']) & (lateral <= c['near_lateral_max_m'])
    sideways = np.array([float(np.dot(r['thumb_side_body'], c['thumb_axis'])) >= c['thumb_axis_min'] for r in rows])
    touching = np.array([r['hand_hull_distance_min_m'] <= c['contact_max_m'] for r in rows])
    zeros = np.zeros(len(rows))
    visits = []
    for e in _contact_events(near & sideways & touching, times, c['near_min_s'], normal, lateral):
        inside = np.zeros(len(rows), bool)
        inside[e['start_index']:e['end_index'] + 1] = True
        events = sorted([('closed', x) for x in _contact_events(closed & inside, times, c['closed_min_s'], zeros, zeros)]
                        + [('opened', x) for x in _contact_events(opened & inside, times, c['open_min_s'], zeros, zeros)],
                        key=lambda item: item[1]['start_index'])
        closures, ready = [], True  # a closure counts once the fingers have opened since the one before
        for kind, x in events:
            if kind == 'opened':
                ready = True
            elif ready:
                closures.append({'start_s': x['start_s'], 'end_s': x['end_s']})
                ready = False
        visits.append({'start_s': e['start_s'], 'end_s': e['end_s'], 'min_normal_m': e['min_normal_m'], 'max_lateral_m': e['max_lateral_m'],
                       'closures': closures, 'met': len(closures) >= c['min_closures']})
    physical = base['physical']
    checks = {'fist_side_against_site': bool(visits), 'closed_more_than_once_there': any(v['met'] for v in visits),
              'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_FIST_AT_SITE_REPEATED_CLOSING_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'visits': visits,
            'fraction_closed': float(closed.mean()), 'fraction_opened': float(opened.mean()), 'fraction_near_site': float(near.mean()),
            'fraction_thumb_side_toward_face': float(sideways.mean()), 'fraction_touching': float(touching.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': ['Nonmanual markers', 'Expert ASL recognition', 'The thumb (an open thumb would enter the head at this pose; not scored)',
                           'Contact force (geometric contact with the head collider only)', 'Whether the fist meets the lips or the chin',
                           'Source-persona consistency']}


_SIGN_UNVERIFIED = ['Nonmanual markers', 'Expert sign-language recognition', 'Source-persona consistency']


def handshape_flat(row, c):
    """Open flat hand (the 'acik' hand of the TID dictionary entries scored here): the four fingers straight (palmward and
    middle-joint bend at most finger_extension_max_rad). Neither the spread of the fingers nor the thumb is scored: the
    entries name an open hand, and the independent examples hold the fingers together in some signs and apart in others."""
    return bool(all(f['mcp_palmar_flexion_rad'] <= c['finger_extension_max_rad'] and f['pip_flexion_rad'] <= c['finger_extension_max_rad']
                    for f in row['fingers'].values()))


HANDSHAPES['flat'] = handshape_flat


def handshape_unclosed(row, c):
    """Open hand that may be loosely curved (TID AGIR: the dictionary names open fingers, the independent examples hold them
    apart and curved as if under a load): no finger closed, each one's palmward knuckle bend below finger_mcp_flexion_min_rad
    and its middle-joint bend below finger_pip_flexion_min_rad (the bounds a fist must reach)."""
    return bool(all(f['mcp_palmar_flexion_rad'] < c['finger_mcp_flexion_min_rad'] and f['pip_flexion_rad'] < c['finger_pip_flexion_min_rad']
                    for f in row['fingers'].values()))


HANDSHAPES['unclosed'] = handshape_unclosed


def score_lateral_shake(rows, criteria, joint_limits):
    """Require one hand, palm up, to move from side to side in front of the body (TID ACIKMAK, 'hungry').

    The one-hand form of score_two_hand_shake. Within one run of at least shake_run_min_s with the handshape held, the palm
    up (palm normal z at least palm_up_min) and the palm centre inside location_box_body_m (clear of the body), the sideways
    travel must span shake_amplitude_min_m and reverse at least shake_reversals_min times (a reversal counts after
    shake_reversal_min_m of return). Only steps whose sideways part is at least shake_lateral_dominance_min times the rest of
    the step count, so carrying the hand into place is not a stroke. The episode must end with the hand still palm up inside
    the box with the handshape throughout final_hold_s. Every signal comes from measured rigid-body poses; thresholds are
    frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, centers, base = _one_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    up = np.array([r['palm_normal_body'][2] >= c['palm_up_min'] for r in rows])
    placed = np.array([in_location(r, c) for r in rows])
    ready, nothing = shape & up & placed, np.zeros(len(rows))
    shakes = []
    for e in _contact_events(ready, times, c['shake_run_min_s'], nothing, nothing):
        y = _lateral_travel(centers[e['start_index']:e['end_index'] + 1], c['shake_lateral_dominance_min'])
        span, turns = float(np.ptp(y)), _reversals(y, c['shake_reversal_min_m'])
        shakes.append({'start_s': e['start_s'], 'end_s': e['end_s'], 'lateral_span_m': span, 'reversals': turns,
                       'met': span >= c['shake_amplitude_min_m'] and turns >= c['shake_reversals_min']})
    physical = base['physical']
    checks = {'side_to_side_palm_up': any(s['met'] for s in shakes), 'ends_palm_up_in_place': bool(ready[_final_hold_start(times, c):].all()),
              'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_ONE_HAND_PALM_UP_SIDE_TO_SIDE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'shakes': shakes,
            'fraction_handshape': float(shape.mean()), 'fraction_palm_up': float(up.mean()), 'fraction_location': float(placed.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': [*_SIGN_UNVERIFIED[:2], 'The direction of the fingers (the dictionary names none)',
                           'The number of strokes beyond the first reversal', _SIGN_UNVERIFIED[2]]}


def score_palm_offer(rows, criteria, joint_limits):
    """Require an open hand laid with its palm on a body site, then carried forward with the palm turned up
    (TID AFIYET OLSUN, 'enjoy your meal').

    A contact is a run of at least contact_min_s in which the handshape holds, contact_point lies on contact_site (its
    site_offsets normal_m inside contact_normal_band_m and lateral_m at most contact_lateral_max_m) and the palm normal dotted
    with palm_axis is at least palm_axis_min (the palm toward the body). A contact counts when, at most offer_max_s after it
    ends, the hand is offered: the palm up (palm normal z at least palm_up_min) with contact_point at least
    offer_forward_min_m out from the site along its outward normal and at most offer_lateral_max_m to its side, the handshape
    held from the contact to that moment. The episode must end offered, with the handshape, throughout final_hold_s. Every
    signal comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, centers, base = _one_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    offsets = [r['site_offsets'][c['contact_site']][c['contact_point']] for r in rows]
    normal, lateral = np.array([o['normal_m'] for o in offsets]), np.array([o['lateral_m'] for o in offsets])
    toward = np.array([float(np.dot(r['palm_normal_body'], c['palm_axis'])) for r in rows])
    up = np.array([r['palm_normal_body'][2] for r in rows], float)
    (lo, hi), facing = c['contact_normal_band_m'], toward >= c['palm_axis_min']
    on_site = (normal >= lo) & (normal <= hi) & (lateral <= c['contact_lateral_max_m'])
    visits = _contact_events(shape & on_site & facing, times, c['contact_min_s'], normal, lateral)
    offered = shape & (up >= c['palm_up_min']) & (normal >= c['offer_forward_min_m']) & (lateral <= c['offer_lateral_max_m'])
    moves = []
    for e in visits:
        later = np.flatnonzero(offered[e['end_index'] + 1:])
        first = e['end_index'] + 1 + int(later[0]) if len(later) else None
        held = None if first is None else bool(shape[e['end_index']:first + 1].all())
        moves.append({'contact_end_s': e['end_s'], 'offered_s': None if first is None else float(times[first]),
                      'offered_normal_m': None if first is None else float(normal[first]),
                      'handshape_held_until_offered': held,
                      'met': bool(first is not None and held and times[first] - e['end_s'] <= c['offer_max_s'])})
    physical = base['physical']
    checks = {'palm_on_site': bool(visits), 'carried_forward_palm_up': any(m['met'] for m in moves),
              'ends_offered_palm_up': bool(offered[_final_hold_start(times, c):].all()), 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_PALM_ON_SITE_THEN_OFFERED_PALM_UP_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()),
            'contacts': [{k: e[k] for k in ('start_s', 'end_s', 'min_normal_m', 'max_lateral_m')} for e in visits], 'offers': moves,
            'fraction_handshape': float(shape.mean()), 'fraction_on_site': float(on_site.mean()),
            'fraction_palm_toward_body': float(facing.mean()), 'fraction_offered': float(offered.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': [*_SIGN_UNVERIFIED[:2], 'The circle over the stomach of the dictionary entry (the examples lay the palm on the chest)',
                           'Contact force (geometric contact with the body collider only)', _SIGN_UNVERIFIED[2]]}


def score_two_hand_lower(rows, criteria, joint_limits):
    """Require both hands, palms up or toward the body, to be lowered together from shoulder height and to end palms up
    (TID AGIR, 'heavy').

    The left hand is measured as its mirror image. A hand carries with the handshape, the palm normal dotted with
    palm_carry_axis at least palm_carry_min (palm up, toward the body or between the two) and the palm centre inside
    location_box_body_m (clear of the body). A start is a run of at least start_min_s in which both hands carry with their palm
    centres at or above start_z_min_m. A start counts when, at most lower_max_s after it ends, both palms are up (palm normal
    z at least palm_up_min) with their centres at or below end_z_max_m and at least lower_drop_min_m below their own highest
    point of the start; in between both hands carry at every sample, their heights never more than together_max_m apart
    (one hand lowered before the other does not count), and each palm centre's sideways and forward change from that highest
    point is at most 1 / lower_vertical_dominance_min of its drop. The episode must end with both hands carrying, palms up, at or below
    end_z_max_m throughout final_hold_s. Every signal comes from measured rigid-body poses; thresholds are frozen in the
    contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _two_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    hands = {'right': rows, 'left': [r['left'] for r in rows]}
    centers = {side: np.array([r['palm_center_body_m'] for r in hand], float) for side, hand in hands.items()}
    carrying = np.all([[HANDSHAPES[c['handshape']](r, c) and float(np.dot(r['palm_normal_body'], c['palm_carry_axis'])) >= c['palm_carry_min']
                        and in_location(r, c) for r in hand] for hand in hands.values()], axis=0)
    up = np.all([[r['palm_normal_body'][2] >= c['palm_up_min'] for r in hand] for hand in hands.values()], axis=0)
    z = {side: p[:, 2] for side, p in centers.items()}
    high = carrying & (z['right'] >= c['start_z_min_m']) & (z['left'] >= c['start_z_min_m'])
    low = carrying & up & (z['right'] <= c['end_z_max_m']) & (z['left'] <= c['end_z_max_m'])
    apart = np.abs(z['right'] - z['left'])
    nothing = np.zeros(len(rows))
    lowerings = []
    for e in _contact_events(high, times, c['start_min_s'], nothing, nothing):
        i, found = e['end_index'], None
        top = {side: e['start_index'] + int(np.argmax(z[side][e['start_index']:i + 1])) for side in hands}  # each hand's highest sample
        for j in range(i + 1, len(rows)):
            if times[j] - times[i] > c['lower_max_s'] or not carrying[j] or apart[j] > c['together_max_m']:
                break
            drops = {side: float(z[side][top[side]] - z[side][j]) for side in hands}
            drift = {side: float(np.linalg.norm(centers[side][j, :2] - centers[side][top[side], :2])) for side in hands}
            if low[j] and all(drops[s] >= c['lower_drop_min_m'] and drift[s] * c['lower_vertical_dominance_min'] <= drops[s] for s in hands):
                found = {'reached_s': float(times[j]), 'drop_m': drops, 'sideways_forward_m': drift,
                         'max_height_difference_m': float(apart[i:j + 1].max())}
                break
        lowerings.append({'start_s': e['start_s'], 'start_end_s': e['end_s'], **(found or {}), 'met': found is not None})
    physical = base['physical']
    checks = {'both_hands_open_at_shoulder_height': bool(lowerings), 'lowered_together_to_palms_up': any(m['met'] for m in lowerings),
              'ends_low_palms_up': bool(low[_final_hold_start(times, c):].all()), 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_OPEN_HANDS_LOWERING_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'lowerings': lowerings,
            'fraction_carrying': float(carrying.mean()), 'fraction_palms_up': float(up.mean()), 'fraction_high': float(high.mean()),
            'fraction_low': float(low.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_gap_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': [*_SIGN_UNVERIFIED[:2], 'The effort of carrying a weight (speed profile, facial expression)',
                           'Contact between the two hands (not simulated; only their distance is checked)', _SIGN_UNVERIFIED[2]]}


def score_site_carry(rows, criteria, joint_limits):
    """Require a hand point laid on a body site with the handshape and the thumb up, then carried away from the site with
    both kept (TID ABI, 'older brother': the thumb of a fist at the chin, then away).

    A contact is a run of at least contact_min_s in which the handshape holds, contact_point lies on contact_site (its
    site_offsets normal_m inside contact_normal_band_m and lateral_m at most contact_lateral_max_m) and the thumb is up (the
    thumb tip at least thumb_up_min_m above the palm centre). A contact counts when, at most carry_max_s after it ends, the
    hand is carried: contact_point at least carry_min_m from the site point, the thumb up, the palm centre at most
    carry_rise_max_m above its height at the end of the contact (carried away, not raised), the handshape held from the
    contact to that moment. The episode must end carried like that after its last contact, with the handshape, throughout
    final_hold_s. Every signal comes from measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, centers, base = _one_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    offsets = [r['site_offsets'][c['contact_site']][c['contact_point']] for r in rows]
    normal, lateral = np.array([o['normal_m'] for o in offsets]), np.array([o['lateral_m'] for o in offsets])
    thumb_up = np.array([r['hand_points_body_m']['thumb_tip'][2] - r['palm_center_body_m'][2] >= c['thumb_up_min_m'] for r in rows])
    lo, hi = c['contact_normal_band_m']
    on_site = (normal >= lo) & (normal <= hi) & (lateral <= c['contact_lateral_max_m'])
    visits = _contact_events(shape & on_site & thumb_up, times, c['contact_min_s'], normal, lateral)
    far, height = np.hypot(normal, lateral) >= c['carry_min_m'], centers[:, 2]
    moves, carried = [], np.zeros(len(rows), bool)
    for e in visits:
        carried = shape & far & thumb_up & (height <= height[e['end_index']] + c['carry_rise_max_m'])
        later = np.flatnonzero(carried[e['end_index'] + 1:])
        first = e['end_index'] + 1 + int(later[0]) if len(later) else None
        held = None if first is None else bool(shape[e['end_index']:first + 1].all())
        moves.append({'contact_end_s': e['end_s'], 'carried_s': None if first is None else float(times[first]),
                      'carried_distance_m': None if first is None else float(np.hypot(normal[first], lateral[first])),
                      'handshape_held_until_carried': held,
                      'met': bool(first is not None and held and times[first] - e['end_s'] <= c['carry_max_s'])})
    physical = base['physical']
    # carried is that of the last contact here: the end must lie away from the site, no higher than that contact left it.
    checks = {'point_on_site_thumb_up': bool(visits), 'carried_away_thumb_up': any(m['met'] for m in moves),
              'ends_carried': bool(visits) and bool(carried[_final_hold_start(times, c):].all()), 'final_stable_hold': base['final_ok'],
              **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_POINT_ON_SITE_THEN_CARRIED_AWAY_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()),
            'contacts': [{k: e[k] for k in ('start_s', 'end_s', 'min_normal_m', 'max_lateral_m')} for e in visits], 'carries': moves,
            'fraction_handshape': float(shape.mean()), 'fraction_on_site': float(on_site.mean()), 'fraction_thumb_up': float(thumb_up.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': [*_SIGN_UNVERIFIED[:2], 'The direction of the carry beyond its distance and height (the dictionary: down and forward; '
                           'the examples: forward and to the dominant side)', 'Contact force (geometric contact with the head collider only)',
                           _SIGN_UNVERIFIED[2]]}


def handshape_index_led(row, c):
    """Index-led hand (TID AGLAMAK: the dictionary names the index and the middle finger, the independent examples use the
    index alone): the index straight (palmward and middle-joint bend at most finger_extension_max_rad), the ring and little
    fingers closed (at least the flexion minimums). The middle finger and the thumb are not scored."""
    f = row['fingers']
    straight = f['index']['mcp_palmar_flexion_rad'] <= c['finger_extension_max_rad'] and f['index']['pip_flexion_rad'] <= c['finger_extension_max_rad']
    return bool(straight and all(f[k]['mcp_palmar_flexion_rad'] >= c['finger_mcp_flexion_min_rad']
                                 and f[k]['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad'] for k in ('ring', 'pinky')))


HANDSHAPES['index_led'] = handshape_index_led


def score_point_stroke_down(rows, criteria, joint_limits):
    """Require a hand point laid on a face site in a scored handshape, then lowered from it (TID AGLAMAK, 'cry': the index tip
    at the eye, then down the cheek).

    A contact is a run of at least contact_min_s in which the handshape holds and contact_point lies on contact_site (its
    site_offsets normal_m inside contact_normal_band_m and lateral_m at most contact_lateral_max_m). A stroke follows a contact
    when, within stroke_max_s after the contact's last frame, contact_point lies at least stroke_drop_min_m below its highest
    position during the contact, having moved sideways (body y) from there by at most 1 / stroke_lateral_dominance_min of the
    drop, the handshape held from the contact to that frame. The drop is measured on the point itself, from where it lay: the
    site's zone is as wide as a short stroke is long. Every signal comes from measured rigid-body poses; thresholds are frozen
    in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, centers, base = _one_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    offsets = [r['site_offsets'][c['contact_site']][c['contact_point']] for r in rows]
    normal, lateral = np.array([o['normal_m'] for o in offsets]), np.array([o['lateral_m'] for o in offsets])
    tip = np.array([r['hand_points_body_m'][c['contact_point']] for r in rows], float)
    lo, hi = c['contact_normal_band_m']
    on_site = (normal >= lo) & (normal <= hi) & (lateral <= c['contact_lateral_max_m'])
    contacts = _contact_events(shape & on_site, times, c['contact_min_s'], normal, lateral)
    strokes = []
    for e in contacts:
        top = e['start_index'] + int(np.argmax(tip[e['start_index']:e['end_index'] + 1, 2]))
        for j in range(e['end_index'] + 1, len(rows)):
            if times[j] - times[e['end_index']] > c['stroke_max_s'] + 1e-9 or not shape[j]:
                break  # too late, or the handshape was given up before the stroke was complete
            drop, side = tip[top][2] - tip[j][2], abs(tip[j][1] - tip[top][1])
            if drop >= c['stroke_drop_min_m'] and drop >= c['stroke_lateral_dominance_min'] * side:
                strokes.append({'contact_end_s': e['end_s'], 'reached_s': float(times[j]), 'drop_m': float(drop), 'sideways_m': float(side)})
                break
    physical = base['physical']
    checks = {'point_on_site_in_handshape': bool(contacts), 'lowered_in_handshape': bool(strokes), 'final_stable_hold': base['final_ok'],
              **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_POINT_ON_FACE_SITE_THEN_LOWERED_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()),
            'contacts': [{k: e[k] for k in ('start_s', 'end_s', 'min_normal_m', 'max_lateral_m')} for e in contacts], 'drops': strokes,
            'fraction_handshape': float(shape.mean()), 'fraction_on_site': float(on_site.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': [*_SIGN_UNVERIFIED[:2], 'Whether the point stays on the cheek on its way down (the dictionary: lowered; the '
                           'examples: down the cheek)', 'The second eye and the middle finger of the dictionary entry',
                           'Contact force (geometric contact with the head collider only)', _SIGN_UNVERIFIED[2]]}


def score_two_hand_wrist_cross(rows, criteria, joint_limits):
    """Require the inner sides of the two wrists laid together, the hands crossed, and held so (TID AILE, 'family').

    Together: both hands hold handshape (the left one as its mirror image); the wrist bodies of the two sides lie within
    contact_max_m of each other (wrists_gap_m, never deeper than hands_penetration_max_m) with the two wrist joints at most
    wrist_joint_distance_max_m apart (wrists_body_m: the wrists meet, not the forearms behind them); the inner side of each
    wrist faces the other one (along the line from the left wrist joint to the right one, the real left palm normal at least
    inner_side_min and the right palm normal at most -inner_side_min: for one wrist lying on the other, the lower palm up and
    the upper palm down); the hands cross (the directions of the two metacarpals at least cross_min_rad apart); and the left
    wrist joint lies inside location_box_body_m. A hold: a run of at least contact_hold_min_s together in which the right
    wrist joint moves at most rest_speed_max_m_s relative to the left one. At least holds_min holds. Which wrist lies on the
    other, and which way the fingers point, are not scored. Every signal comes from measured rigid-body poses; thresholds are
    frozen in the contract.
    """
    c = criteria
    _exact_bounds(c, 'contact_max_m')
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _hands_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    flip = np.array([1., -1., 1.])  # a left-hand measurement is a mirror image: y negated back
    shape = np.array([HANDSHAPES[c['handshape']](r, c) and HANDSHAPES[c['handshape']](r['left'], c) for r in rows])
    right, left = (np.array([r['wrists_body_m'][s] for r in rows], float) for s in ('right', 'left'))
    apart = np.linalg.norm(right - left, axis=1)
    line = (right - left) / np.maximum(apart, 1e-9)[:, None]
    gap = np.array([r['wrists_gap_m'] for r in rows], float)
    touching = (gap >= -c['hands_penetration_max_m']) & (gap <= c['contact_max_m']) & (apart <= c['wrist_joint_distance_max_m'])
    facing = np.array([float(np.asarray(r['left']['palm_normal_body'], float) * flip @ d) >= c['inner_side_min']
                       and float(np.asarray(r['palm_normal_body'], float) @ d) <= -c['inner_side_min'] for r, d in zip(rows, line)])
    angle = np.array([_angle(np.asarray(r['metacarpal_body'], float), np.asarray(r['left']['metacarpal_body'], float) * flip) for r in rows])
    crossed = angle >= c['cross_min_rad']
    box = c['location_box_body_m']
    placed = np.array([all(box[k][0] <= v <= box[k][1] for k, v in zip('xyz', p)) for p in left])
    still = _speeds(right - left, times) <= c['rest_speed_max_m_s']
    ready = shape & touching & facing & crossed & placed & still
    holds = [{'start_s': e['start_s'], 'end_s': e['end_s'], 'min_wrists_gap_m': float(gap[e['start_index']:e['end_index'] + 1].min()),
              'max_wrist_joint_distance_m': float(apart[e['start_index']:e['end_index'] + 1].max()),
              'min_cross_rad': float(angle[e['start_index']:e['end_index'] + 1].min())}
             for e in _contact_events(ready, times, c['contact_hold_min_s'], np.zeros(len(rows)), np.zeros(len(rows)))]
    physical = base['physical']
    checks = {'inner_wrists_together_hands_crossed': len(holds) >= c['holds_min'], 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_INNER_WRISTS_TOGETHER_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'holds': holds,
            'fraction_handshape': float(shape.mean()), 'fraction_wrists_touching': float(touching.mean()),
            'fraction_inner_sides_facing': float(facing.mean()), 'fraction_crossed': float(crossed.mean()),
            'fraction_in_place': float(placed.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_separation_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': [*_SIGN_UNVERIFIED[:2], 'Which wrist lies on the other and which way the fingers point (the examples hold the '
                           'crossed forearms upright in front of the chest; the G1 crosses its hands level in front of the abdomen)',
                           'Contact force between the wrists (geometric contact only)', _SIGN_UNVERIFIED[2]]}


def _true_runs(mask):
    """(start, end) index pairs of the runs of True in a boolean array, end exclusive."""
    edges = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def book_openings(times, closed, opened, ok, c):
    """The openings of BOOK (score_two_hand_book), as (closed start, closed end, open start, open end) index pairs, ends
    exclusive: a closed run of at least closed_hold_min_s, then an open run of at least open_hold_min_s beginning at most
    open_within_s after it, every frame between them ok; each from a closed run that begins after the previous opening.
    The calibration applies the same rule to the example's retarget."""
    held = lambda mask, seconds: [(a, b) for a, b in _true_runs(mask) if times[b - 1] - times[a] >= seconds - 1e-9]
    closed_runs, open_runs = held(closed, c['closed_hold_min_s']), held(opened, c['open_hold_min_s'])
    found, last = [], -1
    for a, b in closed_runs:
        if a <= last:
            continue
        run = next(((u, w) for u, w in open_runs if u >= b and times[u] - times[b - 1] <= c['open_within_s']), None)
        if run is None or not np.asarray(ok[b:run[0]], bool).all():
            continue
        found.append((a, b, *run))
        last = run[1] - 1
    return found


def score_two_hand_book(rows, criteria, joint_limits):
    """Require BOOK: two B hands opening like a book about their little-finger edges, repeated (WLASL variation 0; ASL-LEX
    A_01_027: open B hands, symmetrical, a curved movement, repeated, with contact).

    Each hand's opening is the angle of its palm normal from facing the other hand toward up: atan2(z, y) of
    hand.palm_normal_body, and the same of the left hand's mirror image (left_hand_mirrored, in which the other hand also lies
    toward +y). Closed: both palm normals within closed_max_rad of +y in three dimensions, including downward and forward
    departures. Open: both openings at least open_min_rad. Throughout, both hands hold the
    B hand, the little-finger edges stay together (hand_regions_m["little_side|little_side"] within contact_max_m, never deeper
    than hands_penetration_max_m) and both palm centres lie in location_box_body_m. An opening: a closed run of at least
    closed_hold_min_s, then an open run of at least open_hold_min_s (0: a single measured frame) beginning at most open_within_s
    after the closed run ends, every frame between them with the handshape, the edges together and in the box. Openings are
    counted in order, each from a closed run that begins after the previous opening; at least openings_min. Which way the
    fingers point is not scored.
    """
    c = criteria
    _exact_bounds(c, 'contact_max_m')
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _hands_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    opening = lambda n: float(np.arctan2(n[2], n[1]))
    right = np.array([opening(r['palm_normal_body']) for r in rows])
    left = np.array([opening(r['left']['palm_normal_body']) for r in rows])
    # The frozen closed bound is an unsigned angular distance from facing the other hand. A signed atan2 alone also
    # admits palms pointing arbitrarily far down, and its yz projection cannot detect a palm pointing forward.
    right_closed_angle = np.arccos(np.clip([r['palm_normal_body'][1] for r in rows], -1., 1.))
    left_closed_angle = np.arccos(np.clip([r['left']['palm_normal_body'][1] for r in rows], -1., 1.))
    shape = np.array([handshape_b(r, c) and handshape_b(r['left'], c) for r in rows])
    gap = np.array([r['hand_regions_m']['little_side|little_side'] for r in rows], float)
    together = (gap >= -c['hands_penetration_max_m']) & (gap <= c['contact_max_m'])
    box = c['location_box_body_m']
    inside = lambda p: all(box[k][0] <= v <= box[k][1] for k, v in zip('xyz', p))
    placed = np.array([inside(r['palm_center_body_m']) and inside(r['left']['palm_center_body_m']) for r in rows])
    ok = shape & together & placed
    closed = ok & (right_closed_angle <= c['closed_max_rad']) & (left_closed_angle <= c['closed_max_rad'])
    opened = ok & (right >= c['open_min_rad']) & (left >= c['open_min_rad'])
    # How far the book closed in a closed run (the less closed hand, at the most closed frame) and how far it opened in the
    # open run (the less open hand, at the most open frame).
    openings = [{'closed_start_s': float(times[a]), 'open_start_s': float(times[u]), 'open_end_s': float(times[w - 1]),
                 'closed_opening_rad': float(np.maximum(right_closed_angle[a:b], left_closed_angle[a:b]).min()),
                 'open_opening_rad': float(np.minimum(right[u:w], left[u:w]).max()),
                 'max_little_side_gap_m': float(gap[a:w].max())}
                for a, b, u, w in book_openings(times, closed, opened, ok, c)]
    physical = base['physical']
    checks = {'book_opens_repeatedly': len(openings) >= c['openings_min'], 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_TWO_HAND_BOOK_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'openings': openings,
            'fraction_handshape': float(shape.mean()), 'fraction_edges_together': float(together.mean()),
            'fraction_in_place': float(placed.mean()), 'fraction_closed': float(closed.mean()), 'fraction_open': float(opened.mean()),
            'max_opening_rad': float(min(right.max(), left.max())), 'min_opening_rad': float(max(right.min(), left.min())),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_separation_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': [*_SIGN_UNVERIFIED[:2], 'Palm-to-palm contact when closed (the thumb bases keep the robot palms apart: '
                           'closed means each palm within closed_max_rad of facing the other)',
                           'Where the book is held and which way the fingers point (the example holds it up in front of the lower '
                           'chest, fingers up; the G1 opens it level at the waist, fingers forward)', _SIGN_UNVERIFIED[2]]}


def handshape_index_middle_selected(row, c):
    """Index and middle fingers selected, the others closed (ASL-LEX selected fingers 'im' with the ring and little fingers
    closed: the K held at the cheek and the H laid on the palm in SECRETARY): the index straight (knuckle and middle joint at
    most finger_extension_max_rad), the middle finger straight at its middle joint (its knuckle is free: forward in K and P,
    straight in H), the ring and little fingers closed (knuckle at least finger_mcp_flexion_min_rad, middle joint at least
    finger_pip_flexion_min_rad). The thumb and the spread of the two fingers are not scored."""
    f = row['fingers']
    return bool(f['index']['mcp_palmar_flexion_rad'] <= c['finger_extension_max_rad'] and f['index']['pip_flexion_rad'] <= c['finger_extension_max_rad']
                and f['middle']['pip_flexion_rad'] <= c['finger_extension_max_rad']
                and all(f[k]['mcp_palmar_flexion_rad'] >= c['finger_mcp_flexion_min_rad'] and f[k]['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad']
                        for k in ('ring', 'pinky')))


HANDSHAPES['index_middle_selected'] = handshape_index_middle_selected


def score_two_hand_site_palm_stroke(rows, criteria, joint_limits):
    """Require a fingertip of the right hand on a body site, then its index and middle fingers on the left palm, drawn along it
    toward the left fingertips (SECRETARY: a pencil taken from beside the face, then writing on the palm).

    A site contact is a run of at least site_contact_min_s in which the right hand holds handshape and contact_point lies on
    contact_site (its site_offsets normal_m inside contact_normal_band_m and lateral_m at most contact_lateral_max_m). A palm
    contact (the landing) is a run of at least contact_min_s in which the right hand holds handshape, the left hand holds
    handshape_base with its palm up (its palm normal z at least base_palm_up_min) and the right index or middle finger lies
    within contact_max_m of the left palm or fingers (index_middle_gap_m, never deeper than hands_penetration_max_m). From the
    first frame of a landing the stroke runs on for as long as the handshapes and the palm hold and the two fingers stay
    within stroke_gap_max_m of the left palm or fingers (the Sharpa fingers lie lower than the palm, and a moving arm rides a
    little off its path; a hand lifted away ends the stroke). It counts when, within that run, the right index fingertip has
    moved at least stroke_min_m along the palm: its displacement since the landing began, less that of the left palm centre,
    at least stroke_min_m long and along the left hand's fingers (the direction of the left metacarpals at that frame, toward
    the fingertips) with a cosine of at least stroke_direction_min; while the left palm centre stays within base_still_max_m
    of its own place there and has moved less than the fingertip (the fingers move along the palm; a palm drawn under still
    fingers, or a hand carried along with the fingers, does not count). The stroke counts when its landing begins after a
    site contact has ended and at most transfer_max_s after it. Every signal comes from measured rigid-body poses;
    thresholds are frozen in the contract.
    """
    c = criteria
    _exact_bounds(c, 'contact_max_m', 'stroke_gap_max_m')
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, base = _hands_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    flip = np.array([1., -1., 1.])  # a left-hand measurement is a mirror image: y negated back
    right_shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    left_shape = np.array([HANDSHAPES[c['handshape_base']](r['left'], c) for r in rows])
    palm_up = np.array([_real_left(r)[1][2] >= c['base_palm_up_min'] for r in rows])
    offsets = [r['site_offsets'][c['contact_site']][c['contact_point']] for r in rows]
    normal, lateral = np.array([o['normal_m'] for o in offsets]), np.array([o['lateral_m'] for o in offsets])
    lo, hi = c['contact_normal_band_m']
    on_site = (normal >= lo) & (normal <= hi) & (lateral <= c['contact_lateral_max_m'])
    visits = _contact_events(right_shape & on_site, times, c['site_contact_min_s'], normal, lateral)
    gaps = np.array([r['index_middle_gap_m'] for r in rows], float)
    touching = (gaps <= c['contact_max_m']) & (gaps >= -c['hands_penetration_max_m'])
    held = right_shape & left_shape & palm_up
    near = held & (gaps <= c['stroke_gap_max_m']) & (gaps >= -c['hands_penetration_max_m'])
    tip = np.array([r['hand_points_body_m']['index_tip'] for r in rows], float)
    left = np.array([_real_left(r)[0] for r in rows], float)
    strokes = []
    for e in _contact_events(held & touching, times, c['contact_min_s'], gaps, gaps):
        i0, best = e['start_index'], None
        along = np.asarray(rows[i0]['left']['metacarpal_body'], float) * flip
        along = along / np.linalg.norm(along)
        last = i0
        while last + 1 < len(rows) and near[last + 1]:  # the stroke runs on while the fingers stay over the hand
            last += 1
        for j in range(i0 + 1, last + 1):
            own, carried = tip[j] - tip[i0], left[j] - left[i0]
            if np.linalg.norm(carried) > c['base_still_max_m']:
                break
            moved = own - carried  # along the palm
            away = float(np.linalg.norm(moved))
            if (away >= c['stroke_min_m'] and float(moved @ along) >= c['stroke_direction_min'] * away
                    and np.linalg.norm(carried) < np.linalg.norm(own)):
                best = j
                break
        before = [v['end_s'] for v in visits if v['end_s'] < e['start_s']]
        transfer = None if not before else float(e['start_s'] - max(before))
        # The farthest the fingertip gets along the left fingers during the stroke run (the hand may come back before it lifts).
        travel = ((tip[i0:last + 1] - tip[i0]) - (left[i0:last + 1] - left[i0])) @ along
        strokes.append({'contact_start_s': e['start_s'], 'contact_end_s': e['end_s'], 'closest_m': e['min_normal_m'],
                        'stroke_end_s': float(times[last]), 'max_gap_in_stroke_m': float(gaps[i0:last + 1].max()),
                        'stroked_s': None if best is None else float(times[best]),
                        'max_gap_until_stroked_m': None if best is None else float(gaps[i0:best + 1].max()),
                        'max_travel_along_base_fingers_m': float(travel.max()),
                        'after_site_contact_s': transfer,
                        'met': bool(best is not None and transfer is not None and transfer <= c['transfer_max_s'])})
    physical = base['physical']
    checks = {'fingertip_on_site_in_handshape': bool(visits),
              'fingers_stroke_along_the_base_palm': any(s['stroked_s'] is not None for s in strokes),
              'site_contact_then_palm_stroke': any(s['met'] for s in strokes),
              'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_FINGERTIP_ON_SITE_THEN_PALM_STROKE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()),
            'contacts': [{k: e[k] for k in ('start_s', 'end_s', 'min_normal_m', 'max_lateral_m')} for e in visits], 'palm_strokes': strokes,
            'fraction_handshape': float(right_shape.mean()), 'fraction_base_handshape_palm_up': float((left_shape & palm_up).mean()),
            'fraction_on_site': float(on_site.mean()), 'fraction_on_palm': float(touching.mean()), 'fraction_over_the_hand': float(near.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'min_hands_separation_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': [*_SIGN_UNVERIFIED[:2], 'Which way the base hand points and where it is held', 'Where on the palm the stroke '
                           'starts and whether it runs off past the fingertips', 'Contact force (geometric contact with the head '
                           'collider and between the hands only)', _SIGN_UNVERIFIED[2]]}


def score_neutral_stroke_down(rows, criteria, joint_limits):
    """Require a hand in a handshape, held in front of the body's midline, to be drawn straight down and to end lowered
    (THIN, a one-handed form of variation 1: an I hand drawn down the front of the body).

    The hand is ready with the handshape and its palm centre within midline_max_m of the body's midline (|y| in the body
    frame). A stroke lies within one run of ready samples at least start_min_s long: from the run's highest sample the palm
    centre comes down at least stroke_drop_min_m, its sideways and forward change from that sample at most
    1 / stroke_vertical_dominance_min of the drop. The episode must end ready, in the run of such a stroke and at least
    stroke_drop_min_m below its highest sample, throughout final_hold_s (a hand that comes back up does not count). Where the
    stroke starts and ends, the direction of the palm and contact with the body are not scored. Every signal comes from
    measured rigid-body poses; thresholds are frozen in the contract.
    """
    c = criteria
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times, centers, base = _one_hand_trace(rows, c, joint_limits)
    if base.get('outcome') == 'NOT_EVALUABLE':
        return base
    shape = np.array([HANDSHAPES[c['handshape']](r, c) for r in rows])
    on_midline = np.abs(centers[:, 1]) <= c['midline_max_m']
    ready = shape & on_midline
    z, nothing, index = centers[:, 2], np.zeros(len(rows)), np.arange(len(rows))
    strokes, lowered = [], np.zeros(len(rows), bool)
    for e in _contact_events(ready, times, c['start_min_s'], nothing, nothing):
        first, last = e['start_index'], e['end_index']
        top = first + int(np.argmax(z[first:last + 1]))
        found = None
        for j in range(top + 1, last + 1):
            drop = float(z[top] - z[j])
            drift = float(np.linalg.norm(centers[j, :2] - centers[top, :2]))
            if drop >= c['stroke_drop_min_m'] and drift * c['stroke_vertical_dominance_min'] <= drop:
                found = {'top_s': float(times[top]), 'reached_s': float(times[j]), 'drop_m': drop, 'sideways_forward_m': drift}
                break
        if found:
            lowered |= (index >= first) & (index <= last) & (z <= z[top] - c['stroke_drop_min_m'])
        strokes.append({'start_s': e['start_s'], 'end_s': e['end_s'], **(found or {}),
                        'lowest_below_top_m': float(z[top] - z[top:last + 1].min()), 'met': found is not None})
    physical = base['physical']
    checks = {'handshape_held_on_the_midline': bool(strokes), 'drawn_straight_down': any(s['met'] for s in strokes),
              'ends_lowered': bool(lowered[_final_hold_start(times, c):].all()), 'final_stable_hold': base['final_ok'], **physical}
    return {'outcome': 'PASS' if all(checks.values()) else 'FAIL', 'scope': 'SCOPED_HANDSHAPE_DRAWN_DOWN_THE_MIDLINE_CONTRACT',
            'checks': checks, 'physical_checks_pass': all(physical.values()), 'down_strokes': strokes,
            'fraction_handshape': float(shape.mean()), 'fraction_on_midline': float(on_midline.mean()),
            **{k: base[k] for k in ('min_hand_hull_distance_m', 'max_base_anchor_error_m', 'max_sample_gap_s')},
            'full_asl_semantic_validation': 'N/A', 'source_persona_success': 'N/A',
            'unverified': [*_SIGN_UNVERIFIED[:2], 'Where the stroke starts and ends (the examples: from the nose to the collar; from the '
                           'chin; the query, read in round 2, from the collar to the waist)', 'The direction of the palm',
                           'Contact with the body', _SIGN_UNVERIFIED[2]]}

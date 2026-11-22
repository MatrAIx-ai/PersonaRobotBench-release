"""G1 torso and right arm with the declared wrist-mounted right Sharpa Wave hand (and, for mirrored
two-handed signs, the left arm with the left Sharpa Wave hand).

Authored scene for the scoped WLASL YES adapter. The pelvis is welded to the
world, so balance and stepping are outside scope. PhysX joint-position drives
actuate the right arm (7 joints) and the 22 finger joints; every other G1 joint
holds its initial target. The hand is attached by the repository's fixed
G1-wrist mount, which is identical in every packaged signing replay. Nothing
here reads a source trajectory, pose, timing or camera.
"""
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'examples/real_human/signing_humanoid_cohort38/shared/assets'
G1_ASSET = ASSETS / '00_g1_29dof_rev_1_0.usda'
HAND_ASSET = ASSETS / '25_right_sharpa_wave.usda'
LEFT_HAND_ASSET = ASSETS / '08_left_sharpa_wave.usda'
LIMITS_LAYER = '01_mujoco.usda'  # sibling of the G1 entry layer
# right_wrist_yaw_link -> right_hand_C_MC. The same transform appears in every
# packaged non-query signing sample; tests/test_sign_humanoid.py rechecks it.
MOUNT_POSITION_M = (.0415, -.003, 0.)
MOUNT_QUATERNION_XYZW = (0., .70710678, 0., .70710678)
ARM_JOINTS = tuple(f'right_{n}_joint' for n in (
    'shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw'))
# left_wrist_yaw_link -> left_hand_C_MC: the mirror image of the right mount (lateral offset negated), as in the packaged
# two-handed signing samples. A left arm joint set to sign x the right arm joint mirrors the left hand pose across the
# body's sagittal plane; finger joints mirror with the same values. tests/test_sign_humanoid.py rechecks both.
LEFT_MOUNT_POSITION_M = (.0415, .003, 0.)
LEFT_ARM_JOINTS = tuple(j.replace('right_', 'left_', 1) for j in ARM_JOINTS)
MIRROR_SIGNS = {'shoulder_pitch': 1., 'shoulder_roll': -1., 'shoulder_yaw': -1., 'elbow': 1., 'wrist_roll': -1., 'wrist_pitch': 1.,
                'wrist_yaw': -1.}
FINGER_KEYS = {'thumb': 'thumb', 'index': 'index', 'middle': 'middle', 'ring': 'ring', 'little': 'pinky'}
# USD angular drive gains are per degree. Arm gains track a mounted hand under
# gravity; torque limits come from the G1 asset's own actuator ranges.
ARM_GAINS = {'shoulder': (20., 1.), 'elbow': (20., 1.), 'wrist_roll': (6., .1), 'wrist_pitch': (4., .06), 'wrist_yaw': (4., .06)}
HOLD_GAINS = (40., 2.)
FINGER_GAINS = (12., 1., 2.)  # stiffness, damping, max torque; as components_hands.py
PHYSICS_HZ = 240


def actuator_limits(path=G1_ASSET.parent / LIMITS_LAYER):
    """Joint name -> documented G1 actuator torque limit (N m)."""
    from pxr import Usd
    stage = Usd.Stage.Open(str(path))
    # The layer authors overs only, so traverse undefined prims as well.
    return {p.GetName(): float(p.GetAttribute('mjc:actuatorfrcrange:max').Get()) for p in stage.TraverseAll()
            if p.GetAttribute('mjc:actuatorfrcrange:max') and p.GetAttribute('mjc:actuatorfrcrange:max').Get() is not None}


def mount_matrix(position=MOUNT_POSITION_M):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(MOUNT_QUATERNION_XYZW).as_matrix()
    m[:3, 3] = position
    return m


def world(cache, stage, path):
    return np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T


def body_occupancy(stage, torso_path, step=.01):
    """Torso and head collider outline in torso-frame height slices.

    The articulation does not resolve self-contact, so the checker measures
    hand clearance from these measured collider outlines instead.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.XformCache()
    inverse = np.linalg.inv(world(cache, stage, torso_path))
    points = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(torso_path), Usd.TraverseInstanceProxies()):
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if str(owner.GetPath()) != torso_path or not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
        matrix = inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        points.append(vertices @ matrix[:3, :3].T + matrix[:3, 3])
    points = np.concatenate(points)
    slices = []
    for z in np.arange(points[:, 2].min() + step / 2, points[:, 2].max(), step):
        band = points[np.abs(points[:, 2] - z) <= step / 2, :2]
        if len(band) >= 3:
            outline = band[ConvexHull(band).vertices].round(5)
            keep = np.any(outline != np.roll(outline, 1, axis=0), axis=1)  # rounding can merge vertices
            if keep.sum() >= 3:
                slices.append({'z_m': float(z), 'outline_xy_m': outline[keep].tolist()})
    return {'frame': 'torso_link', 'step_m': step, 'slices': slices,
            'scope': 'Torso and head collider meshes of torso_link; arms, pelvis and legs are not included.'}


# Contact sites as (lateral y, height above the shoulder line) in the body
# frame; each is the first convex-hull surface point on a forward ray. The head
# hull also spans the neck and the open face window, so a site counts only where
# the visible mesh lies within MAX_VISUAL_GAP_M behind the hull: the chin is the
# lower rim of the face ring (visible from about 0.085 to 0.098 m), and the
# mouth and nose currently have no visible surface close behind them.
CONTACT_SITES = {'chin': (0., .09), 'mouth': (0., .11), 'nose': (0., .14), 'forehead': (0., .20),
                 'cheek_right': (-.035, .12), 'chest': (0., -.10),
                 # Stroke ends across the forehead band (BLACK): the hull lies within 2 mm of the visible mesh there.
                 'forehead_left': (.04, .19), 'temple_right': (-.05, .19),
                 # Side of the head at cheekbone height, facing the dominant side (DEAF): 8 mm from the visible mesh.
                 'ear_right': (-.06, .15)}
MAX_VISUAL_GAP_M = .01
# Sites a contract may add to its own scene by name (scene.extra_sites); every other scene, and so every other contract's
# request, keeps exactly the sites above. eye_right lies in the open face window, 3 cm to the dominant side of the nose
# line at eye height: it is on the visible body only together with the face visor.
OPTIONAL_SITES = {'eye_right': (-.03, .16)}


def body_hulls(stage, torso_path):
    """Convex hulls of the torso_link collider meshes, in the torso_link frame.

    The colliders use PhysX's convexHull approximation, so these hulls are the
    collision shapes. Each facet row is (nx, ny, nz, d) with n.p + d <= 0 inside.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.XformCache()
    inverse = np.linalg.inv(world(cache, stage, torso_path))
    hulls = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(torso_path), Usd.TraverseInstanceProxies()):
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if str(owner.GetPath()) != torso_path or not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
        matrix = inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        hulls[prim.GetName()] = ConvexHull(vertices @ matrix[:3, :3].T + matrix[:3, 3]).equations.round(6).tolist()
    return {'frame': 'torso_link', 'hulls': hulls, 'scope': 'Torso, logo and head collider hulls; arms, pelvis and legs are not included.'}


# Rigid bodies whose colliders bound the hands and forearms for hand-hand contact (two-handed signs): every Sharpa link
# of both hands, and the G1 wrist and elbow links that carry them. Each collider hull keeps at most HAND_HULL_VERTICES
# vertices (farthest-point sample of its hull), so a hull here lies inside the collider by a fraction of a millimetre.
CONTACT_BODY_PARTS = ('wrist_roll_link', 'wrist_pitch_link', 'wrist_yaw_link', 'elbow_link')
HAND_HULL_VERTICES = 48


def _farthest_points(points, k):
    """Deterministic farthest-point sample of k points, starting from the point farthest from the centroid."""
    if len(points) <= k:
        return points
    chosen = [int(np.argmax(np.linalg.norm(points - points.mean(0), axis=1)))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(k - 1):
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return points[chosen]


def hand_hulls(stage, links):
    """Convex hulls of the hand and forearm colliders of both sides, each in its rigid body's frame: {body: [hull, ...]},
    a hull being {'vertices': [...], 'equations': [[nx, ny, nz, d], ...]} with n.p + d <= 0 inside.

    The articulation does not resolve self-contact, so contact and interpenetration of the two hands are measured
    geometrically from these hulls (two-handed signs with hand contact).
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.XformCache()
    paths = {path: name for name, path in links.items()
             if path.startswith(('/World/Hand/', '/World/LeftHand/')) or name.endswith(CONTACT_BODY_PARTS)}
    hulls = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if not owner or str(owner.GetPath()) not in paths:
            continue
        matrix = np.linalg.inv(world(cache, stage, str(owner.GetPath()))) @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float) @ matrix[:3, :3].T + matrix[:3, 3]
        kept = _farthest_points(vertices[ConvexHull(vertices).vertices], HAND_HULL_VERTICES)
        hull = ConvexHull(kept)
        hulls.setdefault(paths[str(owner.GetPath())], []).append({'vertices': kept[hull.vertices].round(6).tolist(),
                                                                  'equations': hull.equations.round(6).tolist()})
    return hulls


def surface_point(hulls, shoulder_mid_torso, y, height):
    """First convex-hull surface point on a forward ray at (lateral y, height above the shoulder line).

    Returns the body-frame point, its outward normal and the collider, or None when the ray misses.
    """
    origin = np.array([.5, y, shoulder_mid_torso[2] + height])
    direction = np.array([-1., 0., 0.])
    best = None
    for collider, rows in hulls['hulls'].items():
        eq = np.asarray(rows)
        n, c = eq[:, :3], eq[:, 3]
        along, start = n @ direction, n @ origin + c
        enter, leave = -start[along < 0] / along[along < 0], -start[along > 0] / along[along > 0]
        t0, t1 = enter.max(), leave.min()
        if t0 <= t1 and (best is None or t0 < best[0]):
            best = (t0, collider, n[np.flatnonzero(along < 0)[np.argmax(enter)]])
    if best is None:
        return None
    return origin + best[0] * direction - shoulder_mid_torso, best[2], best[1]


def contact_sites(hulls, shoulder_mid_torso, extra=()):
    """Surface point and outward normal of each contact site (and of the OPTIONAL_SITES named in extra), in the body frame."""
    sites = {}
    for name, (y, height) in {**CONTACT_SITES, **{n: OPTIONAL_SITES[n] for n in extra}}.items():
        point, normal, collider = surface_point(hulls, shoulder_mid_torso, y, height)
        sites[name] = {'point_body_m': point.round(5).tolist(), 'normal_body': normal.round(5).tolist(), 'collider': collider,
                       'lateral_height_m': [y, height]}
    return sites


def _visual_triangles(stage, torso_path, shoulder_mid_torso):
    """The torso_link visual meshes as triangles in the body frame: first corner and the two edge vectors of each."""
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.XformCache()
    inverse = np.linalg.inv(world(cache, stage, torso_path))
    triangles = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(torso_path), Usd.TraverseInstanceProxies()):
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if str(owner.GetPath()) != torso_path or not prim.IsA(UsdGeom.Mesh) or prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        mesh = UsdGeom.Mesh(prim)
        matrix = inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        vertices = np.asarray(mesh.GetPointsAttr().Get(), float) @ matrix[:3, :3].T + matrix[:3, 3] - shoulder_mid_torso
        counts, index = np.asarray(mesh.GetFaceVertexCountsAttr().Get()), np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        first = np.r_[0, np.cumsum(counts)[:-1]]
        for k in range(1, counts.max() - 1):  # fan-triangulate polygons
            face = counts > k + 1
            triangles.append(vertices[np.c_[index[first[face]], index[first[face] + k], index[first[face] + k + 1]]])
    a, b, c = np.concatenate(triangles).transpose(1, 0, 2)
    return a, b - a, c - a


def _visual_gap(triangles, origin, direction):
    """Distance from origin along direction to the nearest of the triangles, or None when the ray meets none."""
    a, e1, e2 = triangles
    # Moller-Trumbore ray/triangle test against every triangle at once.
    h = np.cross(direction, e2)
    det = np.einsum('ij,ij->i', e1, h)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1 / np.where(ok, det, 1.), 0.)
    s = origin - a
    u = inv * np.einsum('ij,ij->i', s, h)
    q = np.cross(s, e1)
    v = inv * (q @ direction)
    t = inv * np.einsum('ij,ij->i', e2, q)
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= -1e-3)  # rounding of the site point
    return float(t[hit].min()) if hit.any() else None


def visual_gaps(stage, torso_path, sites, shoulder_mid_torso):
    """Add each site's distance, inward along its normal, to the torso_link visual meshes (None: no visible surface)."""
    triangles = _visual_triangles(stage, torso_path, shoulder_mid_torso)
    for site in sites.values():
        gap = _visual_gap(triangles, np.asarray(site['point_body_m']), -np.asarray(site['normal_body']))
        site['visual_gap_m'] = None if gap is None else round(gap, 5)
    return sites


# Face visor: opt-in per contract, visual only. The released G1 visual mesh leaves the face window open: behind the head
# collider's front facet there is no visible surface at the mouth, and the nearest one at the nose is 58 mm deep, so
# neither site could count as on the visible body. The visor is an authored plate recess_m behind that facet over the
# window: the grid nodes where the released visible mesh is absent or more than open_gap_m behind the hull and that
# connect to the mouth site (the ring around the window is nearer than that all the way round), plus every grid cell
# touching such a node, so the plate's edge runs under the ring. It carries no collider: contact and penetration are
# still measured against the unchanged head collider hull, as at every other head site.
FACE_VISOR = {'version': 'face_visor_v1', 'recess_m': .008, 'open_gap_m': .0155, 'cell_m': .0025,
              'grid_lateral_m': (-.06, .06), 'grid_height_m': (.085, .2),
              'window_lateral_m': (-.05, .05), 'window_height_m': (.095, .19),
              'seed_site': 'mouth', 'collider': 'head_link', 'display_colour': (.05, .05, .06)}


def add_face_visor(stage, torso_path, hulls, shoulder_mid_torso):
    """Add the face visor mesh under torso_link and return its record; refuses when the window is not closed as measured."""
    from pxr import Gf, UsdGeom
    v = FACE_VISOR
    cell = v['cell_m']
    ys, hs = (lo + cell * np.arange(round((hi - lo) / cell) + 1) for lo, hi in (v['grid_lateral_m'], v['grid_height_m']))
    a, e1, e2 = _visual_triangles(stage, torso_path, shoulder_mid_torso)
    corners = np.stack([a, a + e1, a + e2])
    # Only triangles around the head can lie behind the window; the rest of the torso meshes are skipped.
    low, high = corners.min(0), corners.max(0)
    near = ((high[:, 1] >= v['grid_lateral_m'][0] - .05) & (low[:, 1] <= v['grid_lateral_m'][1] + .05)
            & (high[:, 2] >= v['grid_height_m'][0] - .05) & (low[:, 2] <= v['grid_height_m'][1] + .05))
    triangles = (a[near], e1[near], e2[near])
    points = np.full((len(hs), len(ys), 3), np.nan)
    normals = np.full((len(hs), len(ys), 3), np.nan)
    is_open = np.zeros((len(hs), len(ys)), bool)
    for i, h in enumerate(hs):
        for j, y in enumerate(ys):
            hit = surface_point(hulls, shoulder_mid_torso, float(y), float(h))
            if hit is None or hit[2] != v['collider']:
                continue
            points[i, j], normals[i, j] = hit[0], hit[1]
            gap = _visual_gap(triangles, hit[0], -hit[1])
            is_open[i, j] = gap is None or gap > v['open_gap_m']
    y0, h0 = CONTACT_SITES[v['seed_site']]
    seed = (int(np.argmin(np.abs(hs - h0))), int(np.argmin(np.abs(ys - y0))))
    if not is_open[seed]:
        raise ValueError(f"Face visor: the released mesh already has a visible surface behind the {v['seed_site']} site")
    window = np.zeros_like(is_open)
    window[seed] = True
    stack = [seed]
    while stack:  # four-neighbour flood fill from the seed
        i, j = stack.pop()
        for k, m in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= k < len(hs) and 0 <= m < len(ys) and is_open[k, m] and not window[k, m]:
                window[k, m] = True
                stack.append((k, m))
    rows, cols = np.nonzero(window)
    lateral, height = (float(ys[cols].min()), float(ys[cols].max())), (float(hs[rows].min()), float(hs[rows].max()))
    if (lateral[0] < v['window_lateral_m'][0] or lateral[1] > v['window_lateral_m'][1]
            or height[0] < v['window_height_m'][0] or height[1] > v['window_height_m'][1]):
        raise ValueError(f'Face visor: the open face window is not enclosed as measured (lateral {lateral}, height {height} m)')
    vertices = points - v['recess_m'] * normals + shoulder_mid_torso  # torso_link frame
    index, used, faces = -np.ones(window.shape, int), [], []
    for i in range(len(hs) - 1):
        for j in range(len(ys) - 1):
            quad = ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
            if not any(window[c] for c in quad) or not all(np.isfinite(vertices[c]).all() for c in quad):
                continue
            for c in quad:
                if index[c] < 0:
                    index[c] = len(used)
                    used.append(vertices[c])
            faces.append([int(index[c]) for c in quad])
    used = np.asarray(used).round(6)
    mesh = UsdGeom.Mesh.Define(stage, f'{torso_path}/face_visor')
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in used])
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([k for face in faces for k in face])
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*v['display_colour'])])
    return {**{k: (list(x) if isinstance(x, tuple) else x) for k, x in v.items()}, 'prim': f'{torso_path}/face_visor',
            'window_nodes': int(window.sum()), 'quads': len(faces), 'window_lateral_range_m': list(lateral),
            'window_height_range_m': list(height), 'points_sha256': hashlib.sha256(used.tobytes()).hexdigest(),
            'collision': 'none: visual mesh only; the head collider hull is unchanged',
            'scope': 'AUTHORED_FACE_VISOR_OVER_THE_OPEN_FACE_WINDOW_OF_THE_RELEASED_G1_VISUAL_MESH'}


def build_scene(path, hand_asset=None, g1_asset=None, two_hands=False, face_visor=None, extra_sites=None):
    """Write the scene and return link paths, landmarks and drive settings.

    Use ``Articulation('/World/Robot', ...)``. Runtime joint values are radians;
    USD limits and drive targets are degrees. ``two_hands`` adds the left Sharpa hand
    on the mirrored mount and drives the left arm (mirrored two-handed signs).
    ``face_visor`` (the FACE_VISOR version a contract names) adds the visual-only face visor,
    which puts the mouth and nose sites on the visible body; without it the scene is unchanged.
    ``extra_sites`` (names from OPTIONAL_SITES a contract asks for) adds those contact sites; without it the sites are unchanged.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

    path = Path(path)
    hand_asset = Path(hand_asset or HAND_ASSET).resolve()
    g1_asset = Path(g1_asset or G1_ASSET).resolve()
    if two_hands and not (hand_asset.parent / LEFT_HAND_ASSET.name).is_file():
        # A missing reference composes silently into an empty prim, so refuse before building the stage.
        raise FileNotFoundError(f'Left Sharpa hand {LEFT_HAND_ASSET.name} must sit beside the right hand asset {hand_asset}')
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/World').GetPrim())
    scene = UsdPhysics.Scene.Define(stage, '/World/Physics')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    scene.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond', Sdf.ValueTypeNames.Int).Set(PHYSICS_HZ)
    UsdGeom.Xform.Define(stage, '/World/Robot').GetPrim().GetReferences().AddReference(str(g1_asset))
    hand = UsdGeom.Xform.Define(stage, '/World/Hand')
    hand.GetPrim().GetReferences().AddReference(str(hand_asset))
    # The left hand ships beside the right one; a job passes the right asset by absolute path, so look there.
    left_asset = (hand_asset.parent / LEFT_HAND_ASSET.name).resolve()
    if two_hands:
        UsdGeom.Xform.Define(stage, '/World/LeftHand').GetPrim().GetReferences().AddReference(str(left_asset))
    links = {p.GetName(): str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    if len(links) != (96 if two_hands else 63):
        raise ValueError(f'Expected 30 G1 and {66 if two_hands else 33} Sharpa rigid bodies, found {len(links)}')

    # Place each hand exactly at wrist x mount, then weld it into the G1 articulation.
    for side, root, position in (('right', '/World/Hand', MOUNT_POSITION_M), ('left', '/World/LeftHand', LEFT_MOUNT_POSITION_M))[:1 + two_hands]:
        cache = UsdGeom.XformCache()
        wrist = world(cache, stage, links[f'{side}_wrist_yaw_link'])
        palm_in_root = np.linalg.inv(world(cache, stage, root)) @ world(cache, stage, links[f'{side}_hand_C_MC'])
        UsdGeom.Xform(stage.GetPrimAtPath(root)).MakeMatrixXform().Set(
            Gf.Matrix4d((wrist @ mount_matrix(position) @ np.linalg.inv(palm_in_root)).T.tolist()))
        mount = UsdPhysics.FixedJoint.Define(stage, root + 'Mount')  # /World/HandMount, /World/LeftHandMount
        mount.CreateBody0Rel().SetTargets([links[f'{side}_wrist_yaw_link']])
        mount.CreateBody1Rel().SetTargets([links[f'{side}_hand_C_MC']])
        mount.CreateLocalPos0Attr(Gf.Vec3f(*position))
        x, y, z, w = MOUNT_QUATERNION_XYZW
        mount.CreateLocalRot0Attr(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        mount.CreateLocalPos1Attr(Gf.Vec3f(0.))
        mount.CreateLocalRot1Attr(Gf.Quatf(1.))

    cache = UsdGeom.XformCache()
    pelvis = world(cache, stage, links['pelvis'])
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and str(prim.GetPath()) != links['pelvis']:
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if 'PhysxArticulationAPI' in prim.GetAppliedSchemas():
                prim.RemoveAppliedSchema('PhysxArticulationAPI')
    root = stage.GetPrimAtPath(links['pelvis'])
    UsdPhysics.ArticulationRootAPI.Apply(root)
    root.AddAppliedSchema('PhysxArticulationAPI')
    root.CreateAttribute('physxArticulation:enabledSelfCollisions', Sdf.ValueTypeNames.Bool).Set(False)
    root.CreateAttribute('physxArticulation:solverPositionIterationCount', Sdf.ValueTypeNames.Int).Set(32)
    root.CreateAttribute('physxArticulation:solverVelocityIterationCount', Sdf.ValueTypeNames.Int).Set(8)
    weld = UsdPhysics.FixedJoint.Define(stage, '/World/PelvisWeld')
    weld.CreateBody1Rel().SetTargets([links['pelvis']])
    weld.CreateLocalPos0Attr(Gf.Vec3f(*map(float, pelvis[:3, 3])))
    weld.CreateLocalRot0Attr(Gf.Quatf(Gf.Matrix4d(pelvis.T.tolist()).ExtractRotationQuat()))

    limits = actuator_limits(g1_asset.parent / LIMITS_LAYER)
    drives, hand_joints, left_hand_joints = {}, [], []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.CreateAttribute('physxRigidBody:solverPositionIterationCount', Sdf.ValueTypeNames.Int).Set(32)
            prim.CreateAttribute('physxRigidBody:solverVelocityIterationCount', Sdf.ValueTypeNames.Int).Set(8)
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        name = prim.GetName()
        if str(prim.GetPath()).startswith(('/World/Hand/', '/World/LeftHand/')):
            stiffness, damping, force = FINGER_GAINS
            (hand_joints if str(prim.GetPath()).startswith('/World/Hand/') else left_hand_joints).append(name)
        elif name in ARM_JOINTS or (two_hands and name in LEFT_ARM_JOINTS):
            key = next(k for k in ARM_GAINS if k in name)
            (stiffness, damping), force = ARM_GAINS[key], limits[name]
        else:
            (stiffness, damping), force = HOLD_GAINS, limits[name]
        drive = UsdPhysics.DriveAPI.Apply(prim, 'angular')
        drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(stiffness)
        drive.CreateDampingAttr(damping)
        drive.CreateMaxForceAttr(force)
        drive.CreateTargetPositionAttr(0.)
        drives[name] = {'stiffness_per_deg': stiffness, 'damping_per_deg_s': damping, 'max_torque_nm': force}

    # Landmark bindings use actual rigid-body origins; the distal tip is a fixed
    # offset on the distal phalanx, as in components_hands.py.
    cache = UsdGeom.XformCache()
    bindings = {}
    for finger, key in FINGER_KEYS.items():
        tip_parent = links[f'right_{key}_DP']
        tip = world(cache, stage, links[f'right_{key}_fingertip'])[:3, 3]
        local = np.linalg.inv(world(cache, stage, tip_parent)) @ np.r_[tip, 1.]
        bindings[finger] = {'base': links[f'right_{key}_PP'], 'middle': links[f'right_{key}_DP' if finger == 'thumb' else f'right_{key}_MP'],
                            'tip_body': tip_parent, 'tip_local': local[:3].tolist()}

    torso = world(cache, stage, links['torso_link'])
    shoulders = [world(cache, stage, links[f'{s}_shoulder_pitch_link'])[:3, 3] for s in ('left', 'right')]
    center = np.mean(shoulders, axis=0)
    hulls = body_hulls(stage, links['torso_link'])
    shoulder_mid_torso = (np.linalg.inv(torso) @ np.r_[center, 1.])[:3]
    visor = {}
    if face_visor is not None:
        if face_visor != FACE_VISOR['version']:
            raise ValueError(f"Unknown face visor {face_visor!r}; this scene builds {FACE_VISOR['version']!r}")
        visor = {'face_visor': add_face_visor(stage, links['torso_link'], hulls, shoulder_mid_torso)}
    extra = tuple(extra_sites or ())
    if set(extra) - set(OPTIONAL_SITES) or len(set(extra)) != len(extra):
        raise ValueError(f'Unknown or repeated extra contact sites {list(extra)}; this scene offers {sorted(OPTIONAL_SITES)}')
    sites = visual_gaps(stage, links['torso_link'], contact_sites(hulls, shoulder_mid_torso, extra), shoulder_mid_torso)
    axes = torso[:3, :3]
    look = center + axes @ np.array([.15, -.06, .02])
    eye = center + axes @ np.array([1.0, -.72, .14])
    camera = UsdGeom.Camera.Define(stage, '/World/Camera')
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse())
    camera.CreateFocalLengthAttr(30.)
    camera.CreateClippingRangeAttr((.01, 100.))
    UsdLux.DomeLight.Define(stage, '/World/Light').CreateIntensityAttr(1400.)
    key = UsdLux.DistantLight.Define(stage, '/World/KeyLight')
    key.CreateIntensityAttr(1800.)
    key.AddOrientOp().Set(Gf.Quatf(*map(float, Rotation.from_euler('xyz', [35, 0, 35], degrees=True).as_quat()[[3, 0, 1, 2]])))
    floor = UsdGeom.Cube.Define(stage, '/World/Floor')  # visual only; the welded robot never touches it
    floor.CreateSizeAttr(1.)
    floor.AddTranslateOp().Set(Gf.Vec3d(0., 0., -.06))
    floor.AddScaleOp().Set(Gf.Vec3d(4., 4., .1))
    floor.CreateDisplayColorAttr([(.32, .34, .37)])
    stage.GetRootLayer().Save()
    two = {}
    if two_hands:
        two = {'two_hands': True, 'left_arm_joints': list(LEFT_ARM_JOINTS), 'left_hand_joints': sorted(left_hand_joints),
               'mirror_signs': {f'{k}_joint': v for k, v in MIRROR_SIGNS.items()},
               'hand_hulls': hand_hulls(stage, links),
               'left_mount': {'parent': 'left_wrist_yaw_link', 'child': 'left_hand_C_MC', 'position_m': list(LEFT_MOUNT_POSITION_M),
                              'quaternion_xyzw': list(MOUNT_QUATERNION_XYZW)},
               'control': ('73 physical joint drives: right arm 7, left arm 7, fingers 22 per hand, other G1 joints hold; the controller '
                           'mirrors every right-side target onto the left side; pelvis welded; no body-pose control')}
    return {
        'links': links, 'bindings': bindings, 'arm_joints': list(ARM_JOINTS), 'hand_joints': sorted(hand_joints),
        'drives': drives, 'physics_hz': PHYSICS_HZ,
        'mount': {'parent': 'right_wrist_yaw_link', 'child': 'right_hand_C_MC', 'position_m': list(MOUNT_POSITION_M),
                  'quaternion_xyzw': list(MOUNT_QUATERNION_XYZW)},
        'base': {'welded_link': 'pelvis', 'position_m': pelvis[:3, 3].tolist(),
                 'quaternion_wxyz': Rotation.from_matrix(pelvis[:3, :3]).as_quat()[[3, 0, 1, 2]].tolist()},
        'body_landmarks': {'torso': 'torso_link', 'shoulders': ['left_shoulder_pitch_link', 'right_shoulder_pitch_link']},
        'body_occupancy': body_occupancy(stage, links['torso_link']),
        'body_hulls': hulls, 'contact_sites': sites, 'body_frame_origin_torso_m': shoulder_mid_torso.tolist(),
        'camera_center': look.tolist(),
        'assets': {name: {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                   for name, p in (('g1', g1_asset), ('hand', hand_asset), ('g1_actuator_limits', g1_asset.parent / LIMITS_LAYER),
                                   *((('left_hand', left_asset),) if two_hands else ()))},
        'control': '51 physical joint drives: right arm 7, fingers 22, other G1 joints hold; pelvis welded; no body-pose control',
        'scope': 'AUTHORED_G1_SHARPA_SIGNING_SCENE_NOT_SOURCE_RECONSTRUCTION',
        **two, **visor,
    }

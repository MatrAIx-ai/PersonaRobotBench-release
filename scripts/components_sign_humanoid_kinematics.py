"""Controller-side kinematics for the G1 + Sharpa signing scene.

The IK only chooses joint-position drive targets. Physics decides the measured
motion, and the checker scores measured rigid-body poses, never these targets.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

KNUCKLES = ('right_index_MCP_VL', 'right_middle_MCP_VL', 'right_ring_MCP_VL')
# The middle of the palm surface, a point rigid in the palm frame: the palm centre plus 18.8 mm along the
# palmar axis, the support of the right_hand_C_MC_cut collider hull in that direction (BED and TABLE palm contacts).
PALM_SKIN, PALM_SKIN_M = 'palm_skin', .0188


def _transform(position, quaternion):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([*quaternion.GetImaginary(), quaternion.GetReal()]).as_matrix()
    m[:3, 3] = position
    return m


def joint_graph(stage, root_path):
    """Return the welded root pose and every two-body joint below /World."""
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    graph, limits = [], {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World')):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not a or not b:
            continue
        revolute = prim.IsA(UsdPhysics.RevoluteJoint)
        if revolute:
            r = UsdPhysics.RevoluteJoint(prim)
            limits[prim.GetName()] = tuple(np.deg2rad([r.GetLowerLimitAttr().Get(), r.GetUpperLimitAttr().Get()]))
        graph.append((str(a[0]), str(b[0]), prim.GetName(),
                      _transform(joint.GetLocalPos0Attr().Get() or Gf.Vec3f(0.), joint.GetLocalRot0Attr().Get() or Gf.Quatf(1.)),
                      _transform(joint.GetLocalPos1Attr().Get() or Gf.Vec3f(0.), joint.GetLocalRot1Attr().Get() or Gf.Quatf(1.)),
                      UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get() if revolute else None))
    root = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(root_path))).T.copy()
    return {'root_path': root_path, 'root': root, 'graph': graph, 'limits': limits}


def _step(j0, j1, axis, value):
    turn = np.eye(4)
    if axis:
        turn[:3, :3] = Rotation.from_rotvec(np.eye(3)['XYZ'.index(axis)] * value).as_matrix()
    return j0 @ turn @ np.linalg.inv(j1)


def forward(model, q):
    poses = {model['root_path']: model['root'].copy()}
    todo = list(model['graph'])
    while todo:
        remaining = [j for j in todo if j[0] not in poses]
        if len(remaining) == len(todo):
            raise ValueError('Unresolved joint graph')
        for a, b, name, j0, j1, axis in todo:
            if a in poses:
                poses[b] = poses[a] @ _step(j0, j1, axis, q.get(name, 0.))
        todo = remaining
    return poses


def chain(model, tip_path):
    by_child = {j[1]: j for j in model['graph']}
    path, result = tip_path, []
    while path != model['root_path']:
        joint = by_child[path]
        result.append(joint)
        path = joint[0]
    return result[::-1]


def hand_frame(positions):
    """Palm centre and axes from rigid-body origins: metacarpal, thumb-side, palmar.

    ``positions`` maps Sharpa link names to world positions. Knuckles exclude the
    little finger, whose metacarpal has its own joint.
    """
    root = np.asarray(positions['right_hand_C_MC'], float)
    knuckles = np.mean([positions[k] for k in KNUCKLES], axis=0)
    metacarpal = knuckles - root
    metacarpal /= np.linalg.norm(metacarpal)
    thumb_side = np.asarray(positions['right_index_MCP_VL'], float) - positions['right_ring_MCP_VL']
    thumb_side -= metacarpal * (thumb_side @ metacarpal)
    thumb_side /= np.linalg.norm(thumb_side)
    return {'center': root + .5 * (knuckles - root), 'metacarpal': metacarpal, 'thumb_side': thumb_side,
            'palmar': np.cross(thumb_side, metacarpal)}


class HandModel:
    """FK/IK of the palm frame for the right arm, at fixed finger angles."""

    def __init__(self, model, links):
        self.model, self.links = model, links
        self.palm = links['right_hand_C_MC']
        self.chain = chain(model, self.palm)
        # The waist is on the chain but holds its initial target.
        self.arm = [j[2] for j in self.chain if j[5] and j[2].startswith('right_')]
        # Knuckle origins are rigid in the palm frame for every finger angle.
        poses = forward(model, {})
        inverse = np.linalg.inv(poses[self.palm])
        local = {n: (inverse @ poses[links[n]])[:3, 3] for n in ('right_hand_C_MC', 'right_index_MCP_VL', 'right_ring_MCP_VL', *KNUCKLES)}
        frame = hand_frame(local)
        self.local_center = frame['center']
        self.local_axes = np.column_stack([frame['metacarpal'], frame['thumb_side'], frame['palmar']])

    def palm_pose(self, q):
        m = self.model['root'].copy()
        for _, _, name, j0, j1, axis in self.chain:
            m = m @ _step(j0, j1, axis, q.get(name, 0.))
        return m

    def frame(self, q):
        m = self.palm_pose(q)
        return m[:3, :3] @ self.local_center + m[:3, 3], m[:3, :3] @ self.local_axes

    def link_position(self, q, link):
        """World origin of any hand link (for example a fingertip), of the palm surface point, or of a point fixed in a link's
        frame given as (link, local position), at joint values q."""
        if isinstance(link, tuple):
            name, local = link
            chains = self.__dict__.setdefault('_chains', {})
            if name not in chains:
                chains[name] = chain(self.model, self.links[name])
            m = self.model['root'].copy()
            for _, _, joint, j0, j1, axis in chains[name]:
                m = m @ _step(j0, j1, axis, q.get(joint, 0.))
            return m[:3, :3] @ np.asarray(local, float) + m[:3, 3]
        if link == PALM_SKIN:
            m = self.palm_pose(q)
            return m[:3, :3] @ (self.local_center + PALM_SKIN_M * self.local_axes[:, 2]) + m[:3, 3]
        chains = self.__dict__.setdefault('_chains', {})
        if link not in chains:
            chains[link] = chain(self.model, self.links[link])
        m = self.model['root'].copy()
        for _, _, name, j0, j1, axis in chains[link]:
            m = m @ _step(j0, j1, axis, q.get(name, 0.))
        return m[:3, 3]

    def solve(self, q, center=None, axes=None, joints=None, regularize=.002, point=None, rotation_weight=2.):
        """Least-squares joint targets for a palm centre and/or hand axes.

        ``point=(link, position)`` places that hand link instead of the palm centre;
        a lower ``rotation_weight`` there favours the contact position over the axes.
        """
        if point is not None:
            link, target = point
            joints = list(joints or self.arm)
            lo, hi = np.array([self.model['limits'][n] for n in joints]).T
            lo, hi = lo + .02, hi - .02
            start = np.clip([q.get(n, 0.) for n in joints], lo + 1e-6, hi - 1e-6)

            def residual(x):
                values = {**q, **dict(zip(joints, x))}
                parts = [(self.link_position(values, link) - target) * 40.]
                if axes is not None:
                    parts.append(Rotation.from_matrix(axes.T @ self.frame(values)[1]).as_rotvec() * rotation_weight)
                return np.concatenate(parts + [regularize * (x - start)])

            fit = least_squares(residual, start, bounds=(lo, hi), max_nfev=200, ftol=1e-9, xtol=1e-9, gtol=1e-9)
            result = {**q, **dict(zip(joints, fit.x.tolist()))}
            error = {'position_m': float(np.linalg.norm(self.link_position(result, link) - target)),
                     'rotation_rad': float(Rotation.from_matrix(axes.T @ self.frame(result)[1]).magnitude()) if axes is not None else None,
                     'at_limit': [n for n, v, a, b in zip(joints, fit.x, lo, hi) if v <= a + 1e-4 or v >= b - 1e-4]}
            return result, error
        joints = list(joints or self.arm)
        lo, hi = np.array([self.model['limits'][n] for n in joints]).T
        lo, hi = lo + .02, hi - .02
        start = np.clip([q.get(n, 0.) for n in joints], lo + 1e-6, hi - 1e-6)

        def residual(x):
            c, r = self.frame({**q, **dict(zip(joints, x))})
            parts = []
            if center is not None:
                parts.append((c - center) * 40.)
            if axes is not None:
                parts.append(Rotation.from_matrix(axes.T @ r).as_rotvec() * 2.)
            parts.append(regularize * (x - start))
            return np.concatenate(parts)

        fit = least_squares(residual, start, bounds=(lo, hi), max_nfev=200, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        result = {**q, **dict(zip(joints, fit.x.tolist()))}
        c, r = self.frame(result)
        error = {'position_m': float(np.linalg.norm(c - center)) if center is not None else None,
                 'rotation_rad': float(Rotation.from_matrix(axes.T @ r).magnitude()) if axes is not None else None,
                 'at_limit': [n for n, v, a, b in zip(joints, fit.x, lo, hi) if v <= a + 1e-4 or v >= b - 1e-4]}
        return result, error

"""Generic same- or opposite-hand convex pair contact metrology.

A near-zero closest distance is not contact validity: intersecting solids have
zero distance too. Report signed intersection inradius independently. No sign
labels, motor targets, force-contact assertion, or adjacent-link exemptions.
Only the explicitly requested pair is covered, not whole-hand self collision.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from signing_measured_v2 import rotation
from signing_surface_queries_v10 import SurfaceQueries

VERSION = 'GENERIC-HAND-PAIR-CONTACT-33.0'

class PairContact:
    def __init__(self, mapping):
        self.surface = SurfaceQueries(mapping)

    def measure(self, frame, verification, first, second):
        if first == second:
            raise ValueError('distinct rigid bodies required')
        names = [Path(x).name for x in verification['link_paths']]
        q = np.asarray(frame['link_quaternions_wxyz'], float)
        p = np.asarray(frame['link_positions_m'], float)
        if (len(set(names)) != len(names) or p.shape != (len(names), 3)
                or q.shape != (len(names), 4) or not np.isfinite(p).all()
                or not np.isfinite(q).all()
                or np.any(abs(np.linalg.norm(q, axis=1) - 1) > 1e-3)):
            raise ValueError('invalid measured rigid poses')
        world = []
        for name in (first, second):
            meshes = [m for m in self.surface.meshes if m['body'] == name]
            if name not in names or len(meshes) != 1:
                raise ValueError('missing or ambiguous measured collider')
            m = meshes[0]
            i = names.index(name)
            R = rotation(q[i])
            normals = m['planes'][:, :3] @ R.T
            world.append((normals, m['planes'][:, 3] - normals @ p[i]))
        normals = np.concatenate([x[0] for x in world])
        offsets = np.concatenate([x[1] for x in world])
        fit = linprog([0., 0., 0., -1.],
                      A_ub=np.c_[normals, np.ones(len(normals))],
                      b_ub=-offsets, bounds=[(None, None)] * 4, method='highs')
        if not fit.success or not np.isfinite(fit.x).all():
            raise ValueError('pair intersection solver failed')
        result = self.surface.pair(frame, verification, first, second)
        radius = float(fit.x[3])
        result.update(version=VERSION, signed_intersection_inradius_m=radius,
                      nonpenetration=radius <= result['numerical_uncertainty_m'],
                      scope='Requested convex pair only; no force or complete self-collision certification.')
        return result

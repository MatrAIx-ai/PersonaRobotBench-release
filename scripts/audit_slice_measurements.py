"""Recompute slicing measurements from saved poses and broken-bond events.

This checks measurement consistency for the declared rigid-piece fixture. It
does not validate human-source fidelity, calibrated cutting, or task success.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def material_from_poses(scene, row):
    names = sorted(n for n in scene['objects'] if n.startswith('food_segment_'))
    objects = row['objects']
    if not names or set(objects) != set(names):
        raise ValueError('Missing or unexpected measured food objects')
    bonds = scene['material_bonds']
    known = {b['path'] for b in bonds}
    broken = set(row['broken_joint_paths'])
    if not broken <= known:
        raise ValueError('Unknown broken bond')
    groups = {n: {n} for n in names}
    for bond in bonds:
        if bond['path'] in broken:
            continue
        a, b = bond['objects']
        merged = groups[a] | groups[b]
        for n in merged:
            groups[n] = merged
    components = {tuple(sorted(g)) for g in groups.values()}
    geom = scene['slice_geometry']
    centers, extents = {}, {}
    for n in names:
        obj = objects[n]
        p = np.asarray(obj['position'], float)
        q = np.asarray(obj['quaternion_wxyz'], float)
        values = [*p, *q, *obj['velocity'], obj['tool_contact_N']]
        if p.shape != (3,) or q.shape != (4,) or not np.isfinite(values).all():
            raise ValueError('Invalid measured pose')
        if abs(np.linalg.norm(q)-1) > 1e-5:
            raise ValueError('Non-unit measured quaternion')
        rotation = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        if 'half_extents' in geom:
            extents[n] = np.abs(rotation) @ np.asarray(geom['half_extents'])
        else:
            # Cylinder local axis Y: exact support projected onto world axes.
            extents[n] = geom['radius']*np.sqrt(rotation[:,0]**2 + rotation[:,2]**2) + geom['half_thickness']*np.abs(rotation[:,1])
        centers[n] = p
    result = {}
    for group in sorted(components):
        gaps = [max(0., float(np.max(np.abs(centers[a]-centers[b])-extents[a]-extents[b])))
                for a in group for b in names if b not in group]
        result['+'.join(group)] = dict(thickness_m=2*geom['half_thickness']*len(group),
                                       gap_m=min(gaps, default=0.))
    retained = sum(.52 < p[0] < .88 and -.38 < p[1] < .52 and .79 < p[2] < .98
                   for p in centers.values()) / len(names)
    return dict(components=result,
                uncut_fraction=sum(len(g) for g in components if len(g)>1)/len(names),
                retained_fraction=retained)


def compare_material(expected, observed):
    if set(expected) != set(observed) or set(expected['components']) != set(observed['components']):
        raise ValueError('Measured component topology differs')
    errors = [abs(expected[k]-observed[k]) for k in ['uncut_fraction','retained_fraction']]
    for name, component in expected['components'].items():
        actual = observed['components'][name]
        if set(actual) != set(component):
            raise ValueError('Missing component measurement')
        errors.extend(abs(component[k]-actual[k]) for k in component)
    if not np.isfinite(errors).all() or max(errors) > 1e-9:
        raise ValueError('Recomputed measurement differs from recorded value')
    return max(errors)

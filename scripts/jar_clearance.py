"""Geometric lid-to-opening clearance for the authored cylindrical jar scene.

The aperture is a disk at the jar rim. The lid is an oriented solid cylinder.
We enclose the lid in a jar-axis-aligned cylinder and measure its distance to
the aperture disk. This is a conservative lower bound on true separation,
exact when the lid and jar axes are parallel. A tilted/touching lid cannot
pass merely because its centre is far away. No success thresholds live here.
"""
import math

MEASUREMENT_VERSION = 'jar_lid_clearance_v2'


def _finite(values, length):
    values = tuple(float(x) for x in values)
    if len(values) != length or not all(math.isfinite(x) for x in values):
        raise ValueError('Expected finite geometry/pose values')
    return values


def _quaternion(values):
    values = _finite(values, 4)
    norm = math.sqrt(sum(x*x for x in values))
    if norm == 0:
        raise ValueError('Zero quaternion has no orientation')
    return tuple(x/norm for x in values)


def _rotate(q, p):
    w, x, y, z = q
    a, b, c = p
    tx, ty, tz = 2*(y*c-z*b), 2*(z*a-x*c), 2*(x*b-y*a)
    return (a+w*tx+y*tz-z*ty, b+w*ty+z*tx-x*tz, c+w*tz+x*ty-y*tx)


def cylinder_disk_clearance(center, axis, opening_z, opening_radius, lid_radius, lid_half_height):
    """Return a certified lower bound in metres; never an axial signed height."""
    x, y, z = _finite(center, 3)
    axis = _finite(axis, 3)
    opening_z, opening_radius, lid_radius, lid_half_height = _finite(
        (opening_z, opening_radius, lid_radius, lid_half_height), 4)
    norm = math.sqrt(sum(v*v for v in axis))
    if norm == 0 or min(opening_radius, lid_radius, lid_half_height) <= 0:
        raise ValueError('Positive dimensions and a nonzero lid axis are required')
    cosine = min(1., abs(axis[2]/norm))
    sine = math.sqrt(max(0., 1-cosine*cosine))
    axial_extent = lid_half_height*cosine + lid_radius*sine
    radial_extent = lid_radius + lid_half_height*sine
    axial_clearance = max(0., abs(z-opening_z)-axial_extent)
    radial_clearance = max(0., math.hypot(x, y)-opening_radius-radial_extent)
    return math.hypot(axial_clearance, radial_clearance)


def lid_gap_m(spec, jar, lid):
    """Use measured world poses and authored metre-scale collider dimensions."""
    jp, lp = _finite(jar['position'], 3), _finite(lid['position'], 3)
    jq, lq = _quaternion(jar['quaternion_wxyz']), _quaternion(lid['quaternion_wxyz'])
    inv = (jq[0], -jq[1], -jq[2], -jq[3])
    center = _rotate(inv, tuple(b-a for a, b in zip(jp, lp)))
    axis = _rotate(inv, _rotate(lq, (0., 0., 1.)))
    return cylinder_disk_clearance(
        center, axis, spec['objects']['jar']['size'][2]/2,
        spec['screw']['jar_radius_m'], spec['objects']['lid']['size'][0],
        spec['objects']['lid']['size'][2]/2)

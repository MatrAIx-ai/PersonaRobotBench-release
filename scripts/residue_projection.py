"""Union of measured rigid crumb footprints clipped to the actual board.

64-sided cylinder projections approximate geometry, not wet residue or staining.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint,box
from shapely.ops import unary_union
from interaction_geometry import region_local


def residue_fraction(spec,states):
    bounds=spec['regions']['board'];lo=bounds['min'];hi=bounds['max']
    board=box(lo[0],lo[1],hi[0],hi[1]);patches=[]
    for name,state in states.items():
        cfg=spec['objects'][name]
        if cfg['class_id']!='residue':continue
        r=cfg['size'][0];h=cfg['size'][2]/2;q=state['quaternion_wxyz']
        rotation=Rotation.from_quat([*q[1:],q[0]])
        points=np.array([[r*np.cos(a),r*np.sin(a),z] for a in np.linspace(0,2*np.pi,64,endpoint=False) for z in (-h,h)])
        local=region_local(rotation.apply(points)+state['position'],bounds)
        # Residue above/below the modeled board volume is not a board occupant.
        if local[:,2].max()<lo[2] or local[:,2].min()>hi[2]:continue
        patches.append(MultiPoint(local[:,:2]).convex_hull.intersection(board))
    return float(unary_union(patches).area/board.area) if patches else 0.

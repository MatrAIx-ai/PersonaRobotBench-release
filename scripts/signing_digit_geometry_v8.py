"""Measured MCP bend/splay separate from interphalangeal chain curvature.

A straight distal finger can still fold at the MCP. Use actual rigid-link
positions, a chirality-calibrated palm basis and radians throughout.
Caller must also validate whole-body handedness with the existing observer.
No task label, desired target, reference trajectory or success decision.
"""
from pathlib import Path
import numpy as np
from signing_measured_v2 import unit


def measure(frame, verification):
    names=[Path(x).name for x in verification['link_paths']]
    positions=np.asarray(frame['link_positions_m'],float)
    if len(set(names))!=len(names) or positions.shape!=(len(names),3) or not np.isfinite(positions).all():
        raise ValueError('invalid measured rigid positions')
    points=dict(zip(names,positions));result={}
    for side in ['left','right']:
        radial=unit(points[side+'_index_PP']-points[side+'_pinky_PP'])
        distal=points[side+'_middle_PP']-points[side+'_hand_C_MC']
        distal=unit(distal-radial*(radial@distal))
        normal=unit(np.cross(radial,distal))*(-1 if side=='left' else 1)
        result[side]={}
        for digit in ['index','middle','ring','pinky']:
            proximal=unit(points[side+'_'+digit+'_MP']-points[side+'_'+digit+'_PP'])
            components=np.array([proximal@radial,proximal@distal,proximal@normal])
            if np.hypot(components[1],components[2])<1e-8:
                raise ValueError('degenerate MCP bend projection')
            result[side][digit]=dict(proximal_axis_palm=components.tolist(),
                mcp_palmar_bend_rad=float(np.arctan2(components[2],components[1])),
                proximal_radial_splay_rad=float(np.arctan2(components[0],components[1])),
                units='radians',measurement='Actual PP to MP rigid-origin axis; positive bend is toward calibrated palm normal. Palm-basis offset is measured, not assumed zero.')
    return result

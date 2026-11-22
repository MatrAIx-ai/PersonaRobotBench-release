"""No-physics pose/path precheck. Never contact, integrity, or runtime evidence.

The contact-driven native evaluator remains mandatory for runtime episodes.
This precheck uses the recorded kinematic rollout, not authored goal histories.
"""
import numpy as np
from .common import result


def evaluate_geometry(native, episode, persona):
    if episode.meta.get('physics') is not False or episode.meta.get('backend') != 'kinematic':
        return result(persona, {'geometry_only':False})
    return whiteboard_geometry(native,episode,persona)


def whiteboard_geometry(native,episode,persona):
    """Coverage predicted from recorded tool geometry; never PhysX/contact evidence."""
    config,criteria=native.CONFIG,native.CRITERIA
    poses=episode.arrays['objects/eraser/pose']
    positions=poses[:,:3]
    half=np.asarray(config['objects']['eraser']['size'])/2
    on_plane=np.abs(positions[:,2]-half[2]-criteria['board_z_m'])<=.005
    coverage={}
    for name,points in config['mark_cells'].items():
        coverage[name]=[bool(np.any(on_plane & (np.linalg.norm(positions[:,:2]-np.asarray(p)[:2],axis=1)<=criteria['eraser_radius_m']))) for p in points]
    tail=episode.time>=episode.time[-1]-criteria['settle_s']
    holder=config['regions']['holder']
    returned=bool(np.all(np.linalg.norm(positions[tail]-holder['center'],axis=1)<=holder['tolerance_m']))
    checks={}
    for user,keep in config['arrangements'].items():
        checks[user]=(returned and not any(coverage[keep]) and not any(coverage['header'])
                      and all(all(values) for n,values in coverage.items() if n not in (keep,'header')))
    return result(persona,{'geometry_wipe_path':any(checks.values()),'persona_arrangement':checks[persona]},
                  float(checks[persona]),evidence_scope='kinematic footprint only; physical erasure untested')

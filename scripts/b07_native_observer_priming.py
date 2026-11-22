"""Explicit measured-view readback priming before bounded-native installation.

This is a candidate observation ordering, not a state initialization or a
general noninterference proof. It does not set poses, velocities or forces.
The original failing cold-observer replay remains a separate software version.
"""
import hashlib
from pathlib import Path

import numpy as np


def prime_state_views(c):
    """Exactly the live views and read order used by the short diagnostic."""
    robot,bodies,objects=c['robot'],c['bodies'],c['objects']
    body_p,body_q=bodies.get_world_poses()
    object_p,object_q=objects.get_world_poses()
    root_p,root_q=robot.get_world_poses()
    return dict(world_time_s=float(c['world'].current_time),
        body_position_m=np.asarray(body_p).copy(),body_quaternion_wxyz=np.asarray(body_q).copy(),
        body_velocity=np.asarray(bodies.get_velocities()).copy(),
        object_position_m=np.asarray(object_p).copy(),object_quaternion_wxyz=np.asarray(object_q).copy(),
        object_velocity=np.asarray(objects.get_velocities()).copy(),
        joint_position_rad=np.asarray(robot.get_joint_positions()).copy(),
        joint_velocity_rad_s=np.asarray(robot.get_joint_velocities()).copy(),
        root_position_m=np.asarray(root_p).copy(),root_quaternion_wxyz=np.asarray(root_q).copy(),
        root_velocity=np.asarray(robot.get_velocities()).copy())


def install_primed_native_observer(core,c,calibration_path,entrypoint,*,install_fn):
    """Share this exact installation ordering between retained and real runs.

    install_fn is the SHA-pinned original native installer. This function does
    not modify it or perform extra diagnostic stage checkpoints. Primer array
    persistence is deferred until after the last recorded physics step.
    """
    if c['trace']:
        raise RuntimeError('State-view priming must precede all recorded physics')
    state=prime_state_views(c)
    report=install_fn(core,c,calibration_path,entrypoint)
    source=Path(__file__)
    target=c['out']/'native_state_primer_snapshot.py'
    target.write_bytes(source.read_bytes())
    report['preinstall_state_view_priming']=dict(schema='b07_native_state_view_priming.v1',
        method='Read body/object/robot pose and velocity views once before native installer; no state setters.',
        source_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        setup_world_time_s=state['world_time_s'],state_fields=list(state),
        evidence_scope='Initial readback priming only; exact historical transfer requires separate full-trace comparison.',
        source_human_motion_modified=False)
    finish=c['finish_controller_adapter']
    def primed_finish():
        path=c['out']/'native_state_primer.private.npz'
        np.savez_compressed(path,**{k:np.asarray(v) for k,v in state.items()})
        report['preinstall_state_view_priming']['private_readback_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        return finish()
    c['finish_controller_adapter']=primed_finish
    return report

#!/usr/bin/env python3
"""One explicitly bounded native AS IK retry, preserving frozen source targets.

Process-local wrappers add an engineering joint speed cap to the existing solver;
the shared implementation/files and original accepted artifacts are unchanged.
No per-frame interpolation, target smoothing, retiming or fit-gate relaxation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import humanoid_source_retarget as generic

CAP_RAD_S=6.

def engineering_limits(documented,cap=CAP_RAD_S):
    limits=np.asarray(documented,float)
    if limits.ndim!=1 or not np.isfinite(limits).all() or np.any(limits<=0) or cap!=CAP_RAD_S:
        raise ValueError('Require documented positive limits and predeclared 6rad/s cap')
    return np.minimum(limits,cap)

def run(config_path,output):
    config_path=Path(config_path).resolve();config=json.loads(config_path.read_text())
    if (config.get('source_route')!='actionsense_native_camera' or config.get('wrist_position_gate_m')!=.02
        or config.get('wrist_rotation_gate_rad')!=.2 or config.get('engineering_joint_speed_cap_rad_s')!=CAP_RAD_S):
        raise ValueError('Only explicit native source with unchanged 20mm/0.2rad gates and 6rad/s cap')
    snapshot=generic.verified(config['continuity_wrapper_snapshot'])
    if snapshot.read_bytes()!=Path(__file__).read_bytes():raise ValueError('Executing wrapper differs from declared snapshot')
    fit=generic.fit_body;load=generic.load_inputs
    def inputs(*args,**kwargs):
        tracks,world,eligible,source=load(*args,**kwargs)
        source['additional_source_artifacts'].append(generic.artifact(snapshot))
        tracks.metadata['engineering_continuity_retry']={'wrapper':generic.artifact(snapshot),'joint_speed_cap_rad_s':CAP_RAD_S,
            'scope':'new IK trust-region speed bound only; source targets/timestamps unchanged; not vendor rating or hardware safety'}
        return tracks,world,eligible,source
    def bounded(world,eligible,tracks,mjcf,**kwargs):
        original=np.asarray(kwargs['velocity_limits'],float).copy();bounded_limits=engineering_limits(original)
        kwargs['velocity_limits']=bounded_limits
        arrays,diag,mounts=fit(world,eligible,tracks,mjcf,**kwargs)
        times=tracks.source_timestamps_seconds if tracks.source_timestamps_seconds is not None else tracks.playback_times_seconds
        speeds=np.abs(np.diff(arrays['joint_positions_rad'],axis=0))/np.diff(times)[:,None]
        if np.any(speeds>bounded_limits+1e-7):raise ValueError('Saved solver result violates engineering interval cap')
        diag['engineering_joint_speed_constraints']={'enforced':True,'predeclared_cap_rad_s':CAP_RAD_S,
            'effective_limits_rad_s':bounded_limits.tolist(),'maximum_observed_rad_s':float(speeds.max()),
            'violating_interval_joint_count':int(np.count_nonzero(speeds>bounded_limits+1e-7)),
            'clock':'unchanged exact source camera epochs','scope':'additional engineering bound, not manufacturer specification or dynamics validation'}
        # Both sets of constraints hold. Keep the original documented-URDF
        # field faithful to the actual model; report the stricter cap separately.
        diag['joint_speed_constraints']['limits_rad_s']=original.tolist()
        diag['joint_speed_constraints']['violating_interval_joint_count']=int(np.count_nonzero(speeds>original+1e-7))
        return arrays,diag,mounts
    with patch.object(generic,'load_inputs',inputs),patch.object(generic,'fit_body',bounded):
        report=generic.retarget(config_path,output)
    # Standard independent FK/clock/mount verifier still accepts this source
    # schema. The engineered bound is separately recomputed from saved arrays.
    tracks=generic.load_humanoid_tracks(Path(output)/'retarget_evidence.json')
    with np.load(generic.verified(report['motion'])) as motion:
        speeds=np.abs(np.diff(motion['joint_positions_rad'],axis=0))/np.diff(tracks.source_timestamps_seconds)[:,None]
        if np.any(speeds>CAP_RAD_S+1e-7):raise ValueError('Exported motion fails engineering cap')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();report=run(a.config,a.output);print(json.dumps({'status':report['status'],'frames':report['source_frames'],
        'fit':report['target_fit_gate'],'wrist_position':report['diagnostics']['wrist_position_error_m'],
        'wrist_rotation':report['diagnostics']['wrist_rotation_error_rad'],'engineering_speed':report['diagnostics']['engineering_joint_speed_constraints']}))
if __name__=='__main__':main()

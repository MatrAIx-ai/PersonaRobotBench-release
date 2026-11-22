"""Read-only501 full-rate body/mount audit alongside the unchanged native auditor."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation
from components_g1_mounted_tool import PALM,tool_from_palm

ROOT=Path(__file__).resolve().parents[1]


def joint_limit_observations(evidence,result):
    """Retain measured excursions separately from the issued motor targets."""
    from pxr import Usd,UsdPhysics
    stage=Usd.Stage.Open(str(evidence/'initial.usda'));names=result['native_live_settings']['joint_names']
    limits={p.GetName():np.deg2rad([UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(),UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get()])
        for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)}
    lo=np.array([limits[n][0] for n in names]);hi=np.array([limits[n][1] for n in names]);measured=np.zeros(43);commanded=np.zeros(43)
    with gzip.open(evidence/'native_steps.jsonl.gz','rt') as stream:
        for line in stream:
            row=json.loads(line)
            if row['kind']!='step':continue
            q=np.asarray(row['joint_positions_rad']);target=np.asarray(row['commanded_joint_positions_rad'])
            measured=np.maximum(measured,np.maximum(lo-q,q-hi));commanded=np.maximum(commanded,np.maximum(lo-target,target-hi))
    return dict(scope='Unmodified measured and commanded joint-limit excursions; not a relaxed task criterion',
        maximum_measured_excursion_rad=float(max(measured)),maximum_commanded_excursion_rad=float(max(commanded)),
        joints=[dict(name=n,limits_rad=limits[n].tolist(),maximum_measured_excursion_rad=float(measured[i]),
            maximum_commanded_excursion_rad=float(commanded[i])) for i,n in enumerate(names) if measured[i]>0 or commanded[i]>0])


def audit_body_stream(evidence,result,scene):
    paths=result['native_body_paths'];b=scene['native_g1'];i=paths.index(PALM);count=0
    complete=finite=unit=closure_equal=True;maximum_position=maximum_rotation=0.
    with gzip.open(evidence/'native_bodies_480hz.jsonl.gz','rt') as stream:
        for line in stream:
            row=json.loads(line);count+=1
            complete &= row['kind']=='body_step' and row['step']==count and abs(row['t']-count/480)<1e-7 and row['native_body_paths']==paths
            pos=np.asarray(row['native_body_positions_m']);quat=np.asarray(row['native_body_quaternions_wxyz'])
            tp=np.asarray(row['tool_position_m']);tq=np.asarray(row['tool_quaternion_wxyz'])
            if pos.shape!=(len(paths),3) or quat.shape!=(len(paths),4) or tp.shape!=(3,) or tq.shape!=(4,):
                raise ValueError('Incomplete full-rate native501 body shape')
            finite &= bool(np.isfinite(np.r_[pos.ravel(),quat.ravel(),tp,tq,row['mount_position_residual_m'],row['mount_rotation_residual_rad']]).all())
            unit &= bool(np.max(abs(np.linalg.norm(quat,axis=1)-1))<1e-5 and abs(np.linalg.norm(tq)-1)<1e-5)
            palm=np.eye(4);palm[:3,:3]=Rotation.from_quat(quat[i][[1,2,3,0]]).as_matrix();palm[:3,3]=pos[i]
            predicted,rotation=tool_from_palm(palm,b['mount_position_palm'],b['mount_rotation_palm'])
            pe=float(np.linalg.norm(predicted-tp));re=float(Rotation.from_matrix(rotation.T@Rotation.from_quat(tq[[1,2,3,0]]).as_matrix()).magnitude())
            closure_equal &= abs(pe-row['mount_position_residual_m'])<1e-12 and abs(re-row['mount_rotation_residual_rad'])<1e-12
            maximum_position=max(maximum_position,pe);maximum_rotation=max(maximum_rotation,re)
    checks=dict(complete_480hz_native_body_stream=bool(complete and count==result['full_rate_body_samples']==round(result['final_sim_seconds']*480)),
        finite_native_body_stream=bool(finite),unit_native_body_quaternions=bool(unit),independent_mount_closure_equal=bool(closure_equal))
    return dict(checks=checks,full_rate_body_samples=count,maximum_measured_mount_position_residual_m=maximum_position,
        maximum_measured_mount_rotation_residual_rad=maximum_rotation,
        scope='Rigid mount residuals measured from actual palm and tool transforms; no new task/tracking threshold')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evidence',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--expected-task',choices=['PASS','FAIL'],default='PASS');parser.add_argument('--expected-contact',choices=['required','absent','either'],default='required')
    args=parser.parse_args();e=args.evidence.resolve();result=json.loads((e/'verification.json').read_text());scene=json.loads((e/'scene.json').read_text())
    if result['clip_id']!=501 or result['source_clip_id']!=501 or scene['number']!=501 or result['source_sample']!=scene['source_sample']:
        raise ValueError('Exact501 evidence required')
    with tempfile.TemporaryDirectory(prefix='native501_raw_audit_') as folder:
        base=Path(folder)/'native.json'
        subprocess.run([sys.executable,str(ROOT/'scripts/audit_native_articulated.py'),'--evidence',str(e),'--out',str(base),
            '--expected-task',args.expected_task,'--expected-contact',args.expected_contact],check=True)
        report=json.loads(base.read_text())
    bodies=audit_body_stream(e,result,scene);report['checks'].update(bodies['checks']);report['full_rate_body_audit']=bodies
    report['native_joint_limit_observations']=joint_limit_observations(e,result)
    report.update(scope='Read-only501 native/contact/body/mount diagnosis; original checker unchanged, no model admission',
        status='REQUIRES_TRACKING_REVIEW' if all(report['checks'].values()) else 'REJECTED_MECHANICAL_OR_TASK_CHECK',
        source_clip_id=501,source_sample=result['source_sample'])
    report['input_sha256']['native_bodies_480hz.jsonl.gz']=hashlib.sha256((e/'native_bodies_480hz.jsonl.gz').read_bytes()).hexdigest()
    report['body_analyzer_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.out.open('x') as stream:stream.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=report['status'],checks=report['checks'],full_rate_body_samples=bodies['full_rate_body_samples'])))


if __name__=='__main__':main()

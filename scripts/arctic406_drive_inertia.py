"""CPU-only joint inertia and damping diagnosis from original406 native bodies."""
import argparse
import gzip
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics
import arctic_g1_kinematics as ik
from arctic_persona20_box_measured import raw_forward
from arctic_persona_pilot import artifact, verify, write, require


def axis_inertia(mass, principal_inertia, body_rotation, principal_rotation, com_world, origin_world, axis_world):
    axis=np.asarray(axis_world,float);axis=axis/np.linalg.norm(axis)
    orientation=np.asarray(body_rotation)@np.asarray(principal_rotation)
    rotational=float((orientation.T@axis)**2@np.asarray(principal_inertia))
    offset=np.asarray(com_world)-np.asarray(origin_world)
    return rotational+float(mass)*(float(offset@offset)-float(offset@axis)**2)


def damping_for_ratio(stiffness_per_rad, locked_inertia, ratio=2.):
    require(stiffness_per_rad>0 and locked_inertia>0 and ratio>0,'Positive physical parameters required')
    return 2.*ratio*math.sqrt(stiffness_per_rad*locked_inertia)


def analyze(candidate,probe,out):
    model,spec=ik.load_candidate(candidate);require(spec['number']==406,'Exact406 only')
    stage=Usd.Stage.Open(str(candidate/spec['scene']))
    verification=json.loads((probe/'verification.json').read_text());trace=probe/'trace.jsonl.gz'
    require(artifact(trace)['sha256']==verification['trace_sha256'],'Trace hash mismatch')
    refs=[artifact(p) for p in [candidate/'g1_candidate.json',candidate/spec['scene'],probe/'verification.json',trace,Path(__file__),Path(ik.__file__)]]+spec['asset_dependencies']
    for ref in refs:verify(ref)
    names=[n for n in model.limits if n.startswith('right_thumb_')]
    joints={j['name']:j for _,_,j,_ in model.order if j['name'] in names}
    subtrees={n:[b for b in model.bodies if any(j['name']==n for j,_ in model.paths[b])] for n in names}
    masses={}
    for b in sorted({b for s in subtrees.values() for b in s}):
        api=UsdPhysics.MassAPI(stage.GetPrimAtPath(b));q=api.GetPrincipalAxesAttr().Get()
        orientation=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
        masses[b]=dict(mass=float(api.GetMassAttr().Get()),inertia=list(api.GetDiagonalInertiaAttr().Get()),
            com=list(api.GetCenterOfMassAttr().Get()),principal_rotation=orientation.tolist())
        require(masses[b]['mass']>0 and min(masses[b]['inertia'])>0,'Missing native body mass/inertia')
    values={n:[] for n in names};live={};rows=0
    with gzip.open(trace,'rt') as stream:
        for line in stream:
            r=json.loads(line);q=dict(zip(r['joint_names'],r['joint_positions']))
            poses={b:raw_forward(model,q,b) for b in masses}
            for n,j in joints.items():
                axisframe=raw_forward(model,q,j['body0'])@j['frame0'];axis=axisframe[:3,:3]@ik.AXES[j['axis']];origin=axisframe[:3,3]
                inertia=0.
                for b in subtrees[n]:
                    m=masses[b];pose=poses[b];com=(pose@np.r_[m['com'],1.])[:3]
                    inertia+=axis_inertia(m['mass'],m['inertia'],pose[:3,:3],m['principal_rotation'],com,origin,axis)
                values[n].append(inertia)
                i=r['joint_names'].index(n);d=r['diagnostic_drive_readback']
                current=(d['stiffness'][i],d['damping'][i],d['max_effort'][i])
                require(n not in live or live[n]==current,'Native drive changed during diagnostic')
                live[n]=current
            rows+=1
    require(rows==verification['trace_frames'],'Rows omitted')
    results={}
    for n,v in values.items():
        k,d,cap=live[n];upper=max(v);new=damping_for_ratio(k,upper,2.)
        results[n]=dict(locked_descendant_inertia_kg_m2_min=min(v),locked_descendant_inertia_kg_m2_max=upper,
            live_stiffness_Nm_per_rad=k,live_damping_Nm_s_per_rad=d,live_effort_cap_Nm=cap,
            minimum_free_joint_damping_ratio=d/(2*math.sqrt(k*upper)),
            proposed_damping_ratio_at_max_locked_inertia=2.,proposed_damping_Nm_s_per_rad=new,
            proposed_usd_angular_damping_per_degree=new*math.pi/180.,bodies=subtrees[n])
    for ref in refs:verify(ref)
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema='arctic406.inertia_damping_diagnosis/1',source=406,rows=rows,joints=results,mass_properties=masses,
        methodology='M_ii: all native descendants rotate rigidly about the actual joint axis; world principal inertia and parallel-axis terms summed over all1080 measured poses. This is locked-other-joint inertia, not contact-constrained effective inertia.',
        prospective_rule='One fixed damping ratio2 at the maximum locked-descendant inertia over the existing07 trajectory; stiffness/cap/targets/geometry/materials/checkers unchanged. No native outcome predicted.',
        limitations=['Free-joint damping ratio is a conditioning diagnostic, not a claim that contact response is a scalar spring.',
            'Object support/contact and coupled articulated constraints can change effective inertia. New measured control qualification required.',
            'Native reported velocities are retained. No finite-difference replacement or old score rewrite.'],
        criteria_changed=False,source_arrays_changed=False,new_model_calls=0,new_simulations=0,inputs=refs)
    write(out/'inertia.json',report);print(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('candidate','probe','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();analyze(a.candidate.resolve(),a.probe.resolve(),a.out.resolve())

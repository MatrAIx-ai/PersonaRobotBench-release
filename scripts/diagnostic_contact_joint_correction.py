#!/usr/bin/env python3
"""One bounded derived hand-pose correction; no source annotation mutation.

Only implicated finger-joint ancestors may change. Wrists/object stay exactly
fixed during geometric optimization. A strict initial-contact gate must pass
before any derived dynamic experiment can be interpreted.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parent))
from diagnostic_fixed_wrist_grasp import build_model, validated_collision_report, load_motion_tracks, sha256, save


class ContactObjective:
    def __init__(self, model, data, qadr, vadr, source, selected, pairs, max_calls=80):
        self.model=model;self.data=data;self.qadr=qadr;self.vadr=vadr;self.source=source
        self.selected=np.asarray(selected,int);self.pairs=pairs;self.max_calls=max_calls
        self.calls=0;self.last_x=None;self.last_res=None;self.last_jac=None
        self.max_per_joint=.20;self.max_norm=.40;self.penalty_scale=1000.
        self.source_weight=.005/self.max_per_joint

    def evaluate(self,x):
        x=np.asarray(x,float)
        if self.last_x is not None and np.array_equal(x,self.last_x):
            return self.last_res,self.last_jac
        self.calls+=1
        if self.calls>self.max_calls:
            raise RuntimeError('Fixed total collision-evaluation budget exhausted')
        self.data.qpos[self.qadr]=self.source
        self.data.qpos[self.qadr[self.selected]]=self.source[self.selected]+x
        mujoco.mj_forward(self.model,self.data)
        n=len(self.pairs);k=len(x);res=np.zeros(n+k+1);jac=np.zeros((n+k+1,k))
        best={}
        for c in self.data.contact:
            key=tuple(sorted((int(c.geom1),int(c.geom2))))
            if key in self.pairs and c.dist<0 and (key not in best or c.dist<best[key].dist):
                best[key]=c
        for key,c in best.items():
            index=self.pairs[key];res[index]=-float(c.dist)*self.penalty_scale
            j1=np.zeros((3,self.model.nv));j2=np.zeros_like(j1)
            b1=int(self.model.geom_bodyid[c.geom1]);b2=int(self.model.geom_bodyid[c.geom2])
            normal=c.frame[:3]
            mujoco.mj_jac(self.model,self.data,j1,None,c.pos-.5*c.dist*normal,b1)
            mujoco.mj_jac(self.model,self.data,j2,None,c.pos+.5*c.dist*normal,b2)
            jac[index]=-self.penalty_scale*normal@(j2-j1)[:,self.vadr[self.selected]]
        res[n:n+k]=x*self.source_weight;jac[n:n+k]=np.eye(k)*self.source_weight
        norm=np.linalg.norm(x)
        if norm>self.max_norm:
            res[-1]=(norm-self.max_norm)*1000.;jac[-1]=1000.*x/norm
        self.last_x=x.copy();self.last_res=res;self.last_jac=jac
        return res,jac

    def fun(self,x): return self.evaluate(x)[0]
    def jac(self,x): return self.evaluate(x)[1]


def implicated_joints(model,data,replay):
    names=set()
    parents={}
    for side in ('left','right'):
        root=ET.parse(replay['urdfs'][side]['path']).getroot()
        for j in root.findall('joint'):
            parents[j.find('child').get('link')]=(j.find('parent').get('link'),j.get('name'),j.get('type'))
    contacts=[]
    for c in data.contact:
        if c.dist>=0:continue
        bodies=[model.body(int(model.geom_bodyid[g])).name for g in (c.geom1,c.geom2)]
        if not any(n in ('bottom','top') for n in bodies):continue
        for body in bodies:
            if body.startswith(('left_','right_')):
                contacts.append(body)
                while body in parents:
                    body,joint,kind=parents[body]
                    if kind!='fixed':names.add(joint)
    return names,sorted(set(contacts))


def run(args):
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();report={'status':'RUNNING','task_success':'NOT_EVALUATED',
        'full_trajectory_corrected':False,'source_assets_modified':False,'physics_simulation_executed':False}
    save(args.output/'correction_evidence.json',report)
    try:
        baseline=json.loads(args.baseline_evidence.read_text())
        if baseline['status']!='COMPLETED_COMPONENT_DIAGNOSTIC' or baseline['source_frame']!=346:
            raise ValueError('Require reviewed completed frame346 component diagnostic')
        rp=Path(baseline['accepted_replay']['path']);replay=json.loads(rp.read_text());tracks=load_motion_tracks(rp)
        import pyarrow.parquet as pq
        row=pq.read_table(baseline['source_motion']['path']).to_pylist()[0]
        cp=Path(baseline['collision_evidence']['path']);collision=validated_collision_report(cp,rp,Path(replay['urdfs']['object']['path']))
        spec,m,d,qa,va,source,opened,efforts,meta=build_model(replay,tracks,row,collision,346,True,.0005,5.,.1)
        initial_qpos=d.qpos.copy();initial_wrist={s:d.xpos[m.body(f'{s}_hand_C_MC').id].copy() for s in ('left','right')}
        implicated,bodies=implicated_joints(m,d,replay)
        selected=[i for i,n in enumerate(meta['finger_joint_names']) if n in implicated]
        if not selected:raise ValueError('No implicated finger ancestors found')
        objects={m.body(n).id for n in ('bottom','top')}
        og=[i for i in range(m.ngeom) if m.geom_bodyid[i] in objects and m.geom_contype[i]]
        hg=[i for i in range(m.ngeom) if m.geom_bodyid[i] not in objects and m.geom_contype[i]]
        pairs={tuple(sorted((a,b))):j for j,(a,b) in enumerate((a,b) for a in og for b in hg)}
        objective=ContactObjective(m,d,qa,va,source,selected,pairs,max_calls=80)
        limits=np.array([m.jnt_range[m.joint(meta['finger_joint_names'][i]).id] for i in selected])
        lo=np.maximum(-.20,limits[:,0]-source[selected]);hi=np.minimum(.20,limits[:,1]-source[selected])
        x0=np.zeros(len(selected))
        if not np.all((x0>=lo)&(x0<=hi)):
            if np.max(np.maximum(lo-x0,x0-hi))>1e-8:
                raise ValueError('Initial source pose is outside original URDF bounds')
            # Original float32 values can miss decimal URDF limits by 5e-9rad.
            # Keep the source exact; start the derived optimizer inside bounds.
            x0=np.clip(x0,lo,hi)
        initial_depth=max((-float(c.dist) for c in d.contact),default=0.)
        # Native contact-normal Jacobian, independently sanity checked on three
        # initially free variables. No finite-difference optimization loop.
        original_res,analytic=objective.evaluate(x0);checks=[]
        for col in [i for i in range(len(selected)) if lo[i]<-1e-5 and hi[i]>1e-5][:3]:
            epsilon=1e-5;p=x0.copy();n=x0.copy();p[col]+=epsilon;n[col]-=epsilon
            plus=objective.fun(p).copy();minus=objective.fun(n).copy()
            numerical=(plus-minus)/(2*epsilon)
            active=np.abs(analytic[:,col])>1e-6
            checks.append({'joint':meta['finger_joint_names'][selected[col]],
                'active_contact_derivatives':int(active[:len(pairs)].sum()),
                'max_active_jacobian_absolute_difference':float(np.max(np.abs(numerical[active]-analytic[active,col]))) if active.any() else 0.,
                'relative_l2_error':float(np.linalg.norm(numerical[active]-analytic[active,col])/max(np.linalg.norm(analytic[active,col]),1e-12)) if active.any() else 0.})
        if any(c['relative_l2_error']>.10 for c in checks):
            raise ValueError('Analytic contact Jacobian failed independent finite-difference sanity check')
        report.update(dataset=tracks.metadata['dataset'],sample_id=tracks.metadata['sample_id'],user_id=tracks.metadata['user_id'],
            source_frame=346,accepted_replay=baseline['accepted_replay'],
            baseline_evidence={'path':str(args.baseline_evidence.resolve()),'sha256':sha256(args.baseline_evidence)},
            collision_evidence=baseline['collision_evidence'],
            declared_constraints={'max_per_joint_change_rad':.20,'max_joint_change_l2_rad':.40,
                'initial_contact_penetration_gate_m':.0001,'original_urdf_joint_limits':True,'original_effort_limits_preserved':True,
                'wrists_fixed':True,'object_pose_and_hinge_fixed_during_geometry_optimization':True,
                'max_total_collision_evaluations':80,'max_optimizer_function_evaluations':70,
                'budget_reason':'0.20rad is11.46degrees; conservative small angular adjustment with aggregate0.40rad cap, selected before optimization, not expanded after failure.'},
            derived_start_boundary_roundoff_adjustment_max_rad=float(np.max(np.abs(x0))),
            implicated_contact_links=bodies,optimized_joints=[meta['finger_joint_names'][i] for i in selected],
            initial_penetration_m=initial_depth,jacobian_sanity_checks=checks,
            objective='Minimize original hand-object penetration plus small joint-deviation penalty; no collider shrinking or object attachment.')
        save(args.output/'correction_evidence.json',report)
        result=least_squares(objective.fun,x0,jac=objective.jac,bounds=(lo,hi),method='trf',
                             max_nfev=70,ftol=1e-8,xtol=1e-8,gtol=1e-8)
        objective.evaluate(result.x)
        corrected=source.copy();corrected[selected]+=result.x
        depth=max((-float(c.dist) for c in d.contact),default=0.)
        norm=float(np.linalg.norm(result.x));max_delta=float(np.abs(result.x).max())
        actual_limits=np.array([m.jnt_range[m.joint(n).id] for n in meta['finger_joint_names']])
        unchanged=np.ones(m.nq,bool);unchanged[qa[selected]]=False
        fixed_error=float(np.max(np.abs(d.qpos[unchanged]-initial_qpos[unchanged])))
        wrist_error=max(float(np.linalg.norm(d.xpos[m.body(f'{s}_hand_C_MC').id]-initial_wrist[s])) for s in ('left','right'))
        gate=bool(depth<=.0001 and norm<=.40+1e-8 and max_delta<=.20+1e-8 and fixed_error==0 and wrist_error<1e-10
            and np.all(corrected>=actual_limits[:,0]-1e-8) and np.all(corrected<=actual_limits[:,1]+1e-8))
        path=args.output/'derived_frame_pose.npz'
        np.savez_compressed(path,source_finger_joints=source,derived_finger_joints=corrected,
            joint_names=np.array(meta['finger_joint_names']),selected_joint_indices=np.array(selected),
            source_qpos=initial_qpos,derived_qpos=d.qpos.copy())
        for code in (Path(__file__),Path(sys.modules['diagnostic_fixed_wrist_grasp'].__file__)):
            shutil.copyfile(code,args.output/code.name)
        report.update(status='PASS_DERIVED_POSE_INITIAL_CONTACT_GATE_PENDING_DYNAMICS' if gate else 'FAIL_INITIAL_CONTACT_GATE',
            optimization={'success':bool(result.success),'message':result.message,'nfev':int(result.nfev),
                'njev':int(result.njev),'total_collision_evaluations':objective.calls,'cost':float(result.cost)},
            final_penetration_m=depth,max_joint_change_rad=max_delta,joint_change_l2_rad=norm,
            nonoptimized_qpos_max_difference=fixed_error,wrist_position_max_difference_m=wrist_error,
            pose={'path':str(path),'sha256':sha256(path)},
            joint_changes=[{'joint':meta['finger_joint_names'][i],'source_rad':float(source[i]),'derived_rad':float(corrected[i]),
                           'delta_rad':float(corrected[i]-source[i]),'effort_limit_Nm':float(efforts[i])} for i in selected],
            all_hand_object_contacts_checked=True,
            dynamics_reason='Pending identical bounded controls after initial gate' if gate else 'Not run: initial collision/pose-budget gate failed; no relaxed gate or second optimizer attempt.',
            limitations=['One derived diagnostic frame, not a modification to released source labels or full trajectory.',
                'Approximate object colliders and authored physical coefficients remain; contact gate is not grasp/task success.'])
    except Exception as e:
        report.update(status='FAIL',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc());raise
    finally:
        report['wall_seconds']=time.monotonic()-start
        save(args.output/'correction_evidence.json',report)
    print(json.dumps({k:report.get(k) for k in ('status','initial_penetration_m','final_penetration_m','max_joint_change_rad','joint_change_l2_rad','wall_seconds')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())

"""CPU-only source413 fixed-zeta thumb damping candidate, never a native launch.

All840 original measured poses define max locked-descendant M_ii. Only five
USD damping attributes may change. Native stiffness is derived from the exact
413 USD force drive, independently cross-bound to406's equivalent-hand measured
gain readback; no claim that413 has a live gain measurement is made.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from scipy.spatial.transform import Rotation

PRODUCER=Path('/home/haichao/code/PersonaRobotBench-arctic-laptop-cross-part-v2-producer-20261114')
COMMIT='d3c0ac0a8e41a1d7eb5e97790c02e838ab6ff335'
S=Path('/home/haichao/code/persona_pilot_staging/validation_runs/arctic_persona20_20261114')
OLD=S/'source413_cross_controls02'
PACKAGE_SHA='ff843e1176a53ad86ba2552d3e00b6e25f2c026e7014fed7dff55a5aae8cc15d'
GAIN=S/'source406_drive_probe01/episode'
GAIN_CANDIDATE=S/'source406_controls07/candidate'
THUMB=('right_thumb_CMC_FE','right_thumb_CMC_AA','right_thumb_MCP_FE','right_thumb_MCP_AA','right_thumb_IP')
RATIO=2.


def require(ok,message):
    if not ok:raise ValueError(message)


def artifact(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def verify(ref):require(artifact(ref['path'])==ref,'Bound input changed: '+ref['path'])


def write(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def read(path):return json.loads(Path(path).read_bytes())


def axis_inertia(mass,diagonal,body_rotation,principal_rotation,com,origin,axis):
    vals=np.r_[mass,diagonal,np.asarray(body_rotation).ravel(),np.asarray(principal_rotation).ravel(),com,origin,axis]
    require(np.isfinite(vals).all() and mass>0 and min(diagonal)>0,'Finite positive native inertia required')
    axis=np.asarray(axis,float);length=np.linalg.norm(axis);require(length>0,'Finite nonzero axis required');axis/=length
    orientation=np.asarray(body_rotation)@np.asarray(principal_rotation);offset=np.asarray(com)-np.asarray(origin)
    return float((orientation.T@axis)**2@np.asarray(diagonal))+float(mass)*(float(offset@offset)-float(offset@axis)**2)


def damping(stiffness_rad,inertia):
    require(math.isfinite(stiffness_rad) and math.isfinite(inertia) and stiffness_rad>0 and inertia>0,'Positive finite K and M_ii required')
    return 2*RATIO*math.sqrt(stiffness_rad*inertia)


def validated_usd_gain(drive,measured):
    require(drive['type']=='force','Original force drive required')
    require(all(math.isfinite(drive[k]) and drive[k]>0 for k in ('stiffness','damping','max_force')),'Finite positive USD drive required')
    expected=(drive['stiffness']*180/math.pi,drive['damping']*180/math.pi,drive['max_force'])
    require(all(math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-7)for a,b in zip(expected,measured)),'Same-hand live gain does not match USD degree-to-radian conversion')
    return expected


def properties(stage):
    return {str(p.GetPath()):dict(type=str(p.GetTypeName()),schemas=list(p.GetAppliedSchemas()),attrs={a.GetName():(str(a.GetTypeName()),repr(a.Get()))for a in p.GetAttributes()},rels={r.GetName():list(map(str,r.GetTargets()))for r in p.GetRelationships()})for p in stage.Traverse()}


def only_damping_delta(before,after,expected):
    require(set(before)==set(after),'Prim inventory changed');changes=[]
    for p in before:
        a,b=before[p],after[p]
        require(all(a[k]==b[k]for k in ('type','schemas','rels'))and set(a['attrs'])==set(b['attrs']),'Native schema/relationship/attribute inventory changed')
        changes.extend((p,k)for k in a['attrs']if a['attrs'][k]!=b['attrs'][k])
    require(sorted(changes)==sorted(expected) and len(changes)==5,'Exactly five damping values only may change')
    return sorted(changes)


def original_conditions_equal(old,new):
    fields=('number','mode','sensors','reset_state','motor_plan','initial_settle_s','final_hold_s','motor_interpolation','clock','model_calls_allowed','source_persona_outcome','designed_persona_outcome','control_scope','original_numeric_task_thresholds_changed','cross_part_laptop_v2')
    require(all(old[k]==new[k]for k in fields),'Original action/clock/reset/sensor/criterion changed')
    require(new['number']==413 and new['cross_part_laptop_v2'] is True and new['model_calls_allowed']==0,'Own zero-model cross-part413 required')


class RawLoader(importlib.abc.Loader):
    def __init__(self,path,loaded):self.path=path;self.loaded=loaded
    def create_module(self,spec):return None
    def exec_module(self,module):
        raw=self.path.read_bytes();self.loaded[str(self.path)]=dict(path=str(self.path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());module.__file__=str(self.path)
        exec(compile(raw,str(self.path),'exec'),module.__dict__)


class FrozenSources(importlib.abc.MetaPathFinder):
    def __init__(self):self.loaded={}
    def find_spec(self,fullname,path=None,target=None):
        relative=Path(*fullname.split('.'))
        for root in (PRODUCER/'scripts',PRODUCER):
            file=root/relative.with_suffix('.py');package=root/relative/'__init__.py'
            if package.is_file():return importlib.util.spec_from_file_location(fullname,package,loader=RawLoader(package,self.loaded),submodule_search_locations=[str(package.parent)])
            if file.is_file():return importlib.util.spec_from_file_location(fullname,file,loader=RawLoader(file,self.loaded))
        return None


def frozen_modules():
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=PRODUCER,text=True).strip()==COMMIT and not subprocess.check_output(['git','status','--porcelain'],cwd=PRODUCER),'Exact clean d3c0 producer required')
    require(all(n not in sys.modules for n in ('arctic_g1_grasp_run','arctic_g1_kinematics','prepare_arctic_g1_candidate','prepare_arctic_frozen_controls')),'Use a fresh CPU process without foreign native modules')
    finder=FrozenSources();sys.meta_path.insert(0,finder);sys.path.insert(0,str(PRODUCER/'scripts'));sys.path.insert(1,str(PRODUCER));os.environ['PRB_ARCTIC_REGISTRY_B05']='1'
    modules=[importlib.import_module(n)for n in ('arctic_g1_grasp_run','arctic_g1_kinematics','prepare_arctic_g1_candidate','prepare_arctic_frozen_controls')]
    require(all(Path(m.__file__).resolve().parent==PRODUCER/'scripts' for m in modules),'Native worker origin is not d3c0')
    return (*modules,finder)


def raw_poses(model,q,axes):
    require(set(q)==set(model.limits)and np.isfinite(list(q.values())).all(),'Complete finite original measured q required')
    poses={model.base_body:model.world_from_base.copy()}
    for body,other,joint,forward in model.order:
        motion=np.eye(4)
        if joint['kind']=='revolute':motion[:3,:3]=Rotation.from_rotvec(axes[joint['axis']]*q[joint['name']]).as_matrix()
        change=joint['frame0']@motion@joint['frame1_inverse'];poses[other]=poses[body]@(change if forward else np.linalg.inv(change))
    return poses


def hand_assets(spec):
    prefix='/right/right_sharpa_wave/'
    result={x['path'].split(prefix,1)[1]:x for x in spec['asset_dependencies']if prefix in x['path']}
    require(len(result)==9,'Complete9 native right hand asset files required')
    return result


def without_layer_documentation(path):
    """Normalize only nonphysical documentation in an anonymous layer; never edit inputs."""
    from pxr import Sdf
    original=Sdf.Layer.FindOrOpen(str(path));require(original is not None,'Native USD layer unavailable')
    clone=Sdf.Layer.CreateAnonymous();require(clone.ImportFromString(original.ExportToString()),'Native USD layer cannot be copied')
    documentation=clone.documentation;clone.documentation=''
    return clone.ExportToString(),documentation


def equivalent_hand_properties(before,after):
    """Keep all physical definitions; enumerate only authored initial-state differences."""
    root='/World/Robot/RightHand';a={p:v for p,v in before.items()if p==root or p.startswith(root+'/')};b={p:v for p,v in after.items()if p==root or p.startswith(root+'/')}
    require(a and set(a)==set(b),'Complete composed hand prim inventories differ');changes=[]
    for p in a:
        x,y=a[p],b[p]
        require(all(x[k]==y[k]for k in ('type','schemas','rels'))and set(x['attrs'])==set(y['attrs']),'Composed hand schema/relationship/inventory differs')
        for k,v in x['attrs'].items():
            if v==y['attrs'][k]:continue
            initial_pose=k=='xformOp:transform'and(p==root or x['type']=='Xform'and 'PhysicsRigidBodyAPI'in x['schemas']and 'PhysicsCollisionAPI'not in x['schemas'])
            initial_q=k in ('drive:angular:physics:targetPosition','state:angular:physics:position')and x['type']=='PhysicsRevoluteJoint'
            require(initial_pose or initial_q,'Composed hand physical definition differs: '+p+' '+k)
            changes.append(dict(path=p,property=k,source413=v,reference406=y['attrs'][k],scope='Authored initial body pose or joint state only; never copied into413'))
    return dict(composed_prim_count=len(a),physical_parameters_equal=True,comparison='All prim types, schemas, relationships and attributes equal except the individually listed initial body poses/joint states. Collider-local transforms are not excluded.',initial_state_differences=changes)


def hand_equivalence(spec,other,stage,oldstage):
    a,b=hand_assets(spec),hand_assets(other);require(set(a)==set(b),'Native hand asset inventory differs');rows=[]
    for k in sorted(a):
        verify(a[k]);verify(b[k]);av,ad=without_layer_documentation(a[k]['path']);bv,bd=without_layer_documentation(b[k]['path'])
        require(av==bv,'Native hand asset differs beyond layer documentation: '+k)
        rows.append(dict(relative_path=k,source413=a[k],reference406=b[k],original_bytes_equal=a[k]['sha256']==b[k]['sha256'],canonical_without_documentation_sha256=hashlib.sha256(av.encode()).hexdigest(),source413_documentation=ad,reference406_documentation=bd))
    return dict(schema='arctic413.406_hand_physical_equivalence.v1',initial_same_byte_gate='REJECTED: nine original asset hashes differ; no original same-byte claim is retained',normalization='Only Sdf layer documentation removed from anonymous in-memory copies; original files unchanged',files=rows,composed=equivalent_hand_properties(properties(stage),properties(oldstage)))


def native_gain_evidence(spec,stage,refs):
    from pxr import Usd
    other=read(GAIN_CANDIDATE/'g1_candidate.json');require(other['number']==406,'Exact406 measured gain reference required')
    a,b=hand_assets(spec),hand_assets(other)
    refs.extend([*a.values(),*b.values(),artifact(GAIN_CANDIDATE/'g1_candidate.json'),artifact(GAIN_CANDIDATE/other['scene']),artifact(GAIN/'verification.json'),artifact(GAIN/'trace.jsonl.gz')])
    verification=read(GAIN/'verification.json');require(verification['number']==406 and verification['mode']=='positive'and verification['trace_sha256']==artifact(GAIN/'trace.jsonl.gz')['sha256'],'Original406 live gain trace binding failed')
    for ref in refs:verify(ref)
    oldstage=Usd.Stage.Open(str(GAIN_CANDIDATE/other['scene']));equivalence=hand_equivalence(spec,other,stage,oldstage);drives={};live={};count=0
    for n in THUMB:
        def values(st,s):
            p=st.GetPrimAtPath(s['joints'][n]['path'])
            return {k:p.GetAttribute('drive:angular:physics:'+v).Get()for k,v in [('type','type'),('stiffness','stiffness'),('damping','damping'),('max_force','maxForce')]}
        drives[n]=values(stage,spec);require(drives[n]==values(oldstage,other),'Composed413/406 native thumb force drives differ')
    with gzip.open(GAIN/'trace.jsonl.gz','rt')as stream:
        for line in stream:
            r=json.loads(line);d=r['diagnostic_drive_readback']
            for n in THUMB:
                i=r['joint_names'].index(n);x=tuple(float(d[k][i])for k in ('stiffness','damping','max_effort'))
                require(n not in live or live[n]==x,'406 live gain changed');live[n]=x
            count+=1
    require(count==verification['trace_frames']==1080,'Complete406 gain evidence required')
    converted={n:validated_usd_gain(drives[n],live[n])for n in THUMB}
    return drives,converted,dict(scope='413 values are exact composed USD-derived, not413 live measured.406 physically equivalent hand gains validate conversion only; original asset bytes differ. No force/outcome/qualification transfer.',equivalent_hand_asset_files=9,hand_equivalence=equivalence,reference_source=406,reference_gain_rows=count,reference_live_gains={n:list(live[n])for n in THUMB})


def prepare(out):
    require(not out.exists(),'Fresh output required')
    worker,ik,base,controls,finder=frozen_modules();package=controls.verify_package(OLD/'package.json',PACKAGE_SHA);candidate=Path(package['candidate']);model,spec=ik.load_candidate(candidate)
    require(spec['number']==413 and spec['source']['source_sample']['sample_id']=='s07/laptop_grab_01','Exact own413 source required')
    from pxr import Usd,UsdPhysics
    stage=Usd.Stage.Open(str(candidate/spec['scene']));before=properties(stage);episode=OLD/'native_controls_run01/positive_episode';verification=read(episode/'verification.json');trace=episode/'trace.jsonl.gz'
    require(verification['number']==413 and verification['mode']=='positive' and verification['physical_execution_completed'] is True and verification['trace_frames']==840 and artifact(trace)['sha256']==verification['trace_sha256'],'Full own413 original measured trace required')
    refs=[artifact(p)for p in(Path(__file__),OLD/'package.json',candidate/'g1_candidate.json',candidate/spec['scene'],episode/'verification.json',trace,S/'source413_sensor_api_review01/receipt.json',S/'source413_velocity_diagnosis02/analysis.json')]+spec['asset_dependencies']
    require(verification['strict_task_outcome']=='FAIL' and verification['physical_quality']['status']=='FAIL','Original413 F/F must be retained')
    for ref in refs:verify(ref)
    drives,converted,gain_binding=native_gain_evidence(spec,stage,refs)
    joints={j['name']:j for _,_,j,_ in model.order if j['name']in THUMB};require(set(joints)==set(THUMB),'Five exact native thumb joints required')
    subtrees={n:sorted(b for b in model.bodies if any(j['name']==n for j,_ in model.paths[b]))for n in THUMB};mass={}
    for b in sorted({b for ss in subtrees.values()for b in ss}):
        api=UsdPhysics.MassAPI(stage.GetPrimAtPath(b));q=api.GetPrincipalAxesAttr().Get();mass[b]=dict(mass=float(api.GetMassAttr().Get()),diagonal=list(api.GetDiagonalInertiaAttr().Get()),com=list(api.GetCenterOfMassAttr().Get()),principal_rotation=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix().tolist())
        require(mass[b]['mass']>0 and min(mass[b]['diagonal'])>0,'Missing original native mass or inertia')
    values={n:[]for n in THUMB};max_excursions={};count=0;last_t=None;last_callback=None
    with gzip.open(trace,'rt')as stream:
        for line in stream:
            r=json.loads(line);require(r['contact_measurements_valid'] and not any(r['object_sleep_states'].values()),'Invalid/sleeping own413 raw input')
            require(last_t is None or r['t']>last_t and r['observed_physics_step_callbacks']==last_callback+4,'Raw frame sequence changed')
            last_t=r['t'];last_callback=r['observed_physics_step_callbacks'];q=dict(zip(r['joint_names'],r['joint_positions']));poses=raw_poses(model,q,ik.AXES)
            for n,v in q.items():
                lo,hi=model.limits[n];e=max(lo-v,v-hi,0.)
                if e:max_excursions[n]=max(max_excursions.get(n,0.),e)
            for n,j in joints.items():
                frame=poses[j['body0']]@j['frame0'];axis=frame[:3,:3]@ik.AXES[j['axis']];origin=frame[:3,3];inertia=0.
                for b in subtrees[n]:
                    m=mass[b];p=poses[b];com=(p@np.r_[m['com'],1.])[:3];inertia+=axis_inertia(m['mass'],m['diagonal'],p[:3,:3],m['principal_rotation'],com,origin,axis)
                values[n].append(inertia)
            count+=1
    require(count==840,'All840 original raw rows must be used')
    results={}
    for n in THUMB:
        k,d,cap=converted[n];v=values[n];proposed=damping(k,max(v));results[n]=dict(usd_original_drive=drives[n],usd_derived_stiffness_Nm_per_rad=k,usd_derived_old_damping_Nm_s_per_rad=d,effort_cap_Nm=cap,locked_descendant_inertia_kg_m2_min=min(v),locked_descendant_inertia_kg_m2_max=max(v),max_inertia_row=v.index(max(v)),bodies=subtrees[n],selected_damping_ratio=RATIO,proposed_damping_Nm_s_per_rad=proposed,proposed_usd_angular_damping_per_degree=proposed*math.pi/180.)
    for ref in refs:verify(ref)
    out.mkdir(parents=True);shutil.copyfile(__file__,out/'adapter_source.py')
    write(out/'hand_physical_equivalence.json',gain_binding.pop('hand_equivalence'));gain_binding['hand_equivalence']=artifact(out/'hand_physical_equivalence.json')
    inertia=dict(schema='arctic413.own_trace_locked_inertia_fixed_zeta2.v1',source=413,rows=count,joints=results,mass_properties=mass,measured_joint_excursions_rad_retained=max_excursions,measurements_clamped=False,gain_binding=gain_binding,rule='D_rad=4sqrt(K_rad*max_all840 M_ii); K_rad=K_USD*180/pi; D_USD=D_rad*pi/180; zeta=2 fixed before candidate execution',limitations=['Locked-other-joint descendant M_ii is not contact-constrained effective inertia.','Physically equivalent-hand406 gains validate unit conversion, not413 live gain readback or qualification.','Velocity/pose discrepancy is a consistent solver hypothesis, not a demonstrated cause or authorization to replace SDK slip with finite differences.','No controller success, force response or new source-persona result is predicted.'],original_outcomes=dict(task=verification['strict_task_outcome'],physical=verification['physical_quality'],sensor_api_review=artifact(S/'source413_sensor_api_review01/receipt.json'),velocity_diagnostic=artifact(S/'source413_velocity_diagnosis02/analysis.json'),historical416_raw_reverified_locally=False),inputs=refs,new_simulations=0,new_model_calls=0)
    write(out/'inertia.json',inertia)
    freshdir=out/'candidate';freshdir.mkdir();shutil.copyfile(candidate/spec['scene'],freshdir/spec['scene']);freshstage=Usd.Stage.Open(str(freshdir/spec['scene']));expected=[]
    for n,row in results.items():
        p=spec['joints'][n]['path'];attr=freshstage.GetPrimAtPath(p).GetAttribute('drive:angular:physics:damping');require(attr.Get()==drives[n]['damping'],'Original damping changed before edit');attr.Set(row['proposed_usd_angular_damping_per_degree']);expected.append((p,'drive:angular:physics:damping'))
    freshstage.GetRootLayer().Save();changed=only_damping_delta(before,properties(freshstage),expected)
    fresh=copy.deepcopy(spec);fresh['scene_sha256']=base.digest(freshdir/spec['scene']);fresh['engineering_control_adapter']=dict(schema='arctic413.thumb_damping_fixed_zeta2_v1',generator=artifact(out/'adapter_source.py'),inertia=artifact(out/'inertia.json'),original_package=artifact(OLD/'package.json'),rule=inertia['rule'],source_arrays_numeric_checkers_drives_except_five_damping_unchanged=True,qualification_inherited=False)
    fresh['preparation_sources']=[*fresh['preparation_sources'],artifact(out/'adapter_source.py'),artifact(out/'inertia.json'),artifact(out/'hand_physical_equivalence.json')];write(freshdir/'g1_candidate.json',fresh);base.preflight(freshdir)
    jobs=[]
    for mode in ('positive','no_action','wrong_action'):
        oldjob=read(Path(package['jobs'][mode])/'job.json');plan=None if mode=='no_action'else Path(oldjob['motor_plan_file']['path']);job=worker.prepare(freshdir,out/mode,mode=mode,motor_plan=plan,selected='right_index_elastomer',opposing='right_thumb_elastomer',part='top',cross_part_laptop_v2=True);original_conditions_equal(oldjob,job);jobs.append(dict(job=str(out/mode)))
    write(out/'source_control_conditions.json',jobs)
    for ref in refs:verify(ref)
    for ref in finder.loaded.values():verify(ref)
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=PRODUCER,text=True).strip()==COMMIT and not subprocess.check_output(['git','status','--porcelain'],cwd=PRODUCER),'Frozen producer changed')
    proof=dict(schema='arctic413.five_thumb_damping_cpu_candidate.v1',status='CPU_PREPARED_NOT_EXECUTED_NEW_OWN_PFF_REQUIRED',source=413,producer_commit=COMMIT,original_package=artifact(OLD/'package.json'),inertia=artifact(out/'inertia.json'),candidate=artifact(freshdir/'g1_candidate.json'),scene=artifact(freshdir/spec['scene']),composed_prims=len(before),changed_properties=[dict(path=p,property=k)for p,k in changed],all_other_composed_properties_schemas_relationships_exact=True,original_three_roles_actions_sensors_reset_clock_limits_force_caps_stiffness_unchanged=True,source_object_geometry_materials_solver_thresholds_unchanged=True,controls=[artifact(Path(x['job'])/'job.json')for x in jobs],loaded_frozen_sources=list(finder.loaded.values()),generator=artifact(out/'adapter_source.py'),source_conditions=artifact(out/'source_control_conditions.json'),old_task_and_physical_failures_preserved=True,qualification_inherited=False,new_models=0,new_simulations=0,limitations=inertia['limitations'])
    write(out/'proof.json',proof);print(json.dumps(dict(status=proof['status'],proof=artifact(out/'proof.json'),damping_USD={n:r['proposed_usd_angular_damping_per_degree']for n,r in results.items()}),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.out.resolve())

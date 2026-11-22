"""Original-clock executed-motion comparison; no DTW or source substitution."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

def compare(source,execution):
    try:return _compare(source,execution)
    except (KeyError,ValueError,IndexError,AssertionError) as error:return {'status':'NOT_MEASURED','reason':str(error),'retention_gate_pass':False}

def _compare(s,e):
    t=np.asarray(e['time'],float);st=np.asarray(s['target_times_seconds'],float)
    assert len(t)>2 and len(st)>2 and np.all(np.diff(t)>0) and np.all(np.diff(st)>0),'Invalid measurement clock'
    assert np.isfinite(t).all() and np.isfinite(st).all(),'Nonfinite clock'
    assert t[0]>=st[0]-1e-9 and t[-1]<=st[-1]+1e-9,'Execution must use original elapsed clock without extrapolation'
    sample_t=np.clip(t,st[0],st[-1]) # Only floating-point endpoint roundoff, not time alignment.
    sn=list(np.asarray(s['joint_names']).astype(str));en=list(np.asarray(e['joint_names']).astype(str));shared=[n for n in sn if n in en]
    assert len(shared)==len(sn)==29,'All29 source body joints required'
    source_q=np.asarray(s['joint_positions_rad'],float);actual=np.asarray(e['joint_positions_rad'],float)
    assert source_q.shape==(len(st),len(sn)) and actual.shape==(len(t),len(en))
    assert np.isfinite(source_q).all() and np.isfinite(actual).all(),'Nonfinite joints'
    reference=np.stack([np.interp(t,st,source_q[:,sn.index(n)]) for n in shared],axis=1)
    err=np.rad2deg(actual[:,[en.index(n) for n in shared]]-reference)
    upper=[i for i,n in enumerate(shared) if n.startswith('waist_') or any(v in n for v in ['shoulder','elbow','wrist'])];assert len(upper)==17
    sl=list(np.asarray(s['g1_link_names']).astype(str));el=list(np.asarray(e['link_names']).astype(str))
    ep=np.asarray(e['link_positions_m']);eq=np.asarray(e['link_quaternions_wxyz']);sp=np.asarray(s['g1_positions_m']);sq=np.asarray(s['g1_quaternions_wxyz'])
    assert ep.shape==(len(t),len(el),3) and eq.shape==(len(t),len(el),4)
    assert all(np.isfinite(v).all() for v in [ep,eq,sp,sq]),'Nonfinite measured body poses'
    assert np.max(abs(np.linalg.norm(eq,axis=-1)-1))<.01,'Invalid execution quaternions'
    def original_pos(name):
        raw=sp[:,sl.index(name)];return np.stack([np.interp(t,st,raw[:,k]) for k in range(3)],axis=1)
    def original_rot(name):return Slerp(st,Rotation.from_quat(sq[:,sl.index(name)][:,[1,2,3,0]]))(sample_t)
    pelvis=el.index('pelvis');rp=ep[:,pelvis];rr=Rotation.from_quat(eq[:,pelvis][:,[1,2,3,0]]);srp=original_pos('pelvis');srr=original_rot('pelvis')
    world=[];relative=[]
    for side in ['left','right']:
        name=side+'_wrist_yaw_link';a=ep[:,el.index(name)];b=original_pos(name)
        world.append(np.linalg.norm(a-b,axis=1));relative.append(np.linalg.norm(rr.inv().apply(a-rp)-srr.inv().apply(b-srp),axis=1))
    rms=lambda v:float(np.sqrt(np.mean(np.asarray(v)**2)))
    angle=np.rad2deg((srr.inv()*rr).magnitude());ratio=float((t[-1]-t[0])/(st[-1]-st[0]))
    result={'status':'COMPARED','alignment':'Original elapsed timestamps; linear joint/position interpolation and quaternionSLERP; no DTW',
        'similarity_percent':float(np.mean(abs(err[:,upper])<=10)*100),'similarity_definition':'Percentage of17waist/arm joint samples within10degrees of source at the same elapsed time',
        'upper_body_rmse_deg':rms(err[:,upper]),'all29_body_rmse_deg':rms(err),'world_wrist_rms_cm':rms(world)*100,
        'pelvis_relative_wrist_rms_cm':rms(relative)*100,'root_translation_rms_cm':rms(np.linalg.norm(rp-srp,axis=1))*100,
        'root_rotation_rms_deg':rms(angle),'root_rotation_max_deg':float(angle.max()),'duration_ratio':ratio,
        'finger_similarity':'NOT_MEASURED: source has no finger observations' if not any(k in s for k in ['left_positions_m','right_positions_m']) else 'Requires separate observed-finger adapter',
        'task_success_separate_required':True}
    result['numerical_endpoint_clamp_max_s']=float(np.max(abs(sample_t-t)))
    checks={'joint_agreement':result['similarity_percent']>=90,'upper_rmse':result['upper_body_rmse_deg']<=10,
            'world_wrists':result['world_wrist_rms_cm']<=5,'relative_wrists':result['pelvis_relative_wrist_rms_cm']<=5,
            'root_translation':result['root_translation_rms_cm']<=5,'root_rotation':result['root_rotation_max_deg']<=10,'duration':.9<=ratio<=1.1}
    result['retention_checks']=checks;result['retention_gate_pass']=all(checks.values());return result

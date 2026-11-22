"""Export actual physics to the existing checker; absent slip stays invalid."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from scipy.spatial.transform import Rotation

def export(measurement,binding_path):
    measurement=Path(measurement);report=json.loads(measurement.read_text());binding=json.loads(Path(binding_path).read_text())
    assert binding['status']=='SOURCE_WINDOW_AND_OBJECT_HAND_BINDING_CANDIDATE' and not binding['physical_outcomes_or_rewards_used']
    assert report['id']==binding['id'] and report['sample_id']==binding['sample_id']
    assert report['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY' and report['measurement_schema'] in ('arctic_physical_state_v3','arctic_physical_state_v4')
    if report['measurement_schema']=='arctic_physical_state_v4':
        observer=measurement.parent/'contact_observer_snapshot.py'
        assert hashlib.sha256(observer.read_bytes()).hexdigest()==report['contact_observer_sha256']
    assert all(report[k]==0 for k in ('object_runtime_pose_commands','object_runtime_velocity_commands','external_object_forces','hand_object_constraints'))
    assert report['collision_enabled_count']>0 and report['collision_disabled_count']==0
    driver=measurement.parent/'driver_snapshot.py';assert hashlib.sha256(driver.read_bytes()).hexdigest()==report['driver_sha256']
    trace=measurement.parent/'private_measured_trace.npz';assert hashlib.sha256(trace.read_bytes()).hexdigest()==report['measured_trace_sha256']
    with np.load(trace,allow_pickle=False) as z:x={key:z[key].copy() for key in z.files}
    assert set(x['object_names'].tolist())=={'bottom','top'} and len(x['object_names'])==2
    assert np.all(np.diff(x['time'])>0) and np.max(np.diff(x['time']))<=1/60+1e-8
    for key,tail in [('hand_palm_position',(2,3)),('hand_palm_quaternion_wxyz',(2,4)),('position',(2,3)),('quaternion_wxyz',(2,4)),
                     ('hand_force',(2,2)),('contact_slip_speed_m_s',(2,2)),('contact_slip_observed',(2,2)),
                     ('support_clearance_m',(2,)),('support_clearance_observed',(2,)),('support_force',(2,))]:
        assert x[key].shape==(len(x['time']),)+tail and np.isfinite(x[key]).all(),key
    for key in ['hand_palm_quaternion_wxyz','quaternion_wxyz']:assert abs(np.linalg.norm(x[key],axis=-1)-1).max()<1e-3,key
    t=x['time'];indices=np.flatnonzero((t>=binding['start_seconds']-1e-8)&(t<=binding['end_seconds']+1e-8))
    assert len(indices)>=2 and t[indices[0]]>t[0] and t[indices[-1]]-t[indices[0]]>=.5-1e-8
    hand=['left','right'].index(binding['hand']);bottom=x['object_names'].tolist().index('bottom')
    palm=Rotation.from_quat(x['hand_palm_quaternion_wxyz'][:,hand][:,[1,2,3,0]])
    object_rotation=Rotation.from_quat(x['quaternion_wxyz'][:,bottom][:,[1,2,3,0]])
    relative_rotation=palm.inv()*object_rotation
    relative_position=palm.inv().apply(x['position'][:,bottom]-x['hand_palm_position'][:,hand])
    displacement=np.linalg.norm(relative_position-relative_position[indices[0]],axis=-1)
    rotation=(relative_rotation[indices[0]].inv()*relative_rotation).magnitude()
    force=x['hand_force'][:,:,hand].sum(axis=1);active_parts=x['hand_force'][:,:,hand]>.005
    slip_valid=(x['contact_slip_observed'][:,:,hand]|(~active_parts)).all(axis=1)&active_parts.any(axis=1)
    slip=np.where(active_parts,x['contact_slip_speed_m_s'][:,:,hand],0).max(axis=1)
    clearance=x['support_clearance_m'].min(axis=1);clearance_valid=x['support_clearance_observed'].all(axis=1)
    def signal(value,unit,valid=True):return dict(value=value,unit=unit,entity_id=binding['logical_target'],valid=bool(valid),source='simulator_state')
    initial=dict(t=float(t[0]),measurements={'hand_contact_force':signal(float(force[0]),'N')})
    snapshots=[]
    for i in indices:
        snapshots.append(dict(t=float(t[i]),measurements=dict(
            hand_contact_force=signal(float(force[i]),'N'),
            hand_object_translation_drift=signal(float(displacement[i]),'m'),
            hand_object_rotation_drift=signal(float(rotation[i]),'rad'),
            contact_slip_speed=signal(float(slip[i]),'m/s',slip_valid[i]),
            object_control_source=signal('contact_dynamics','1'),
            support_clearance=signal(float(clearance[i]),'m',clearance_valid[i]),
            support_contact_force=signal(float(x['support_force'][i].sum()),'N'))))
    return dict(schema_version='1.0',sample=dict(dataset='arctic',sample_id=report['sample_id']),
        provenance=dict(kind='robot_execution',run_id=measurement.parent.name,producer='Measured native-reference physical hand/object replay; full G1 and persona not validated',clock='measured',
            measured_report_sha256=hashlib.sha256(measurement.read_bytes()).hexdigest(),binding_sha256=hashlib.sha256(Path(binding_path).read_bytes()).hexdigest(),
            completion_window='Source-only proximity selection fixed before consulting physical outcome; semantic review pending'),
        initial=initial,final_window=snapshots)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--measurement',type=Path,required=True);p.add_argument('--binding',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=export(a.measurement,a.binding)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print('Exported measured completion-window snapshots:',len(result['final_window']))

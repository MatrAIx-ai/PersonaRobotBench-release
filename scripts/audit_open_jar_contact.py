"""Independent recorded-state audit; never fills missing data with goal states."""
import argparse,json,hashlib,math,sys
from pathlib import Path
from jar_clearance import lid_gap_m
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdPhysics
from interaction_scoring import score,signal,circle_overlap
from interaction_evidence import evidence_directory,read_record,record_bytes
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--expect',choices=['PASS','FAIL'],default='PASS');a=p.parse_args()
folder=evidence_directory(a.tag)
out=ROOT/'outputs/open_jar_friction'/a.tag;out.mkdir(parents=True,exist_ok=True)
report=read_record(folder,'verification.json');trace=read_record(folder,'trace.json');thread=read_record(folder,'thread.json')
scene=ROOT/report['parameters']['scene'];spec=json.loads((scene/'scene.json').read_text());sc=spec['screw'];stage=Usd.Stage.Open(str(scene/'initial.usda'))
checks={};checks['scene_hash_matches']=hashlib.sha256((scene/'initial.usda').read_bytes()).hexdigest()==report['scene_sha256']
wall=stage.GetPrimAtPath('/World/Objects/jar/Part0')
opening_radius=float(wall.GetAttribute('xformOp:translate').Get()[0])-float(wall.GetAttribute('xformOp:scale').Get()[0])/2
lid_radius=float(stage.GetPrimAtPath('/World/Objects/lid/Shape').GetAttribute('radius').Get())
attachments=[]
for prim in stage.Traverse():
    if prim.IsA(UsdPhysics.Joint):
        j=UsdPhysics.Joint(prim)
        if any('/World/Objects/' in str(x) for rel in [j.GetBody0Rel(),j.GetBody1Rel()] for x in rel.GetTargets()):attachments.append(str(prim.GetPath()))
checks['no_hand_object_joints']=not attachments and report['hand_attachments']==0
checks['no_object_teleport_during_execution']=report['object_pose_assignments_during_execution']==0
checks['gravity_enabled']=report['gravity_enabled'] and report.get('gravity_m_s2',9.81)>9.
def rotation(obj):
    q=obj['quaternion_wxyz'];return Rotation.from_quat([*q[1:],q[0]])
derived=[];angles=[];raw=[]
for frame,state in zip(trace,thread):
    assert abs(frame['t']-state['t'])<1e-6
    jar,lid=frame['objects']['jar'],frame['objects']['lid'];jr=rotation(jar);local=jr.inv().apply(np.array(lid['position'])-jar['position']);raw.append((jr.inv()*rotation(lid)).as_euler('xyz')[2])
    area=circle_overlap(opening_radius,lid_radius,np.linalg.norm(local[:2]));aperture=max(0,1-area/(math.pi*opening_radius**2))
    derived.append({'t':frame['t'],'measurements':{'thread_engaged':signal(state['engaged'],'1'),'lid_gap':signal(lid_gap_m(spec,jar,lid),'m'),'aperture_fraction':signal(float(aperture),'1')}})
assert len(trace)==len(thread)>1
angles=np.unwrap(raw);max_angle_error=float(np.max(np.abs(angles-np.array([x['angle_rad'] for x in thread]))))
checks['turns_match_object_orientations']=max_angle_error<.02
released=[x for x in thread if not x['engaged']]
checks['two_turns_and_axial_release']=bool(released) and released[0]['angle_rad']>=sc['turns']*2*math.pi and released[0]['travel_m']>=sc['pitch_m']*sc['turns']-.001
active=[f for f in trace if f['t']>=3.]
checks['left_jar_continuously_held']=bool(active) and all(f['objects']['jar']['relative_drift_m']<.02 and f['objects']['jar']['hand_contact_N']>.1 and f['objects']['jar']['table_contact_N']<.1 for f in active)
manipulating=[(f,s) for f,s in zip(trace,thread) if s['phase'] in ('turn','separate','hold')]
checks['right_lid_contact_during_manipulation']=bool(manipulating) and all(f['objects']['lid']['hand_contact_N']>.1 and f['objects']['lid']['table_contact_N']<.1 for f,s in manipulating)
initial=min(derived,key=lambda x:abs(x['t']-3.)) if trace[-1]['t']>3.5 else derived[0]
scored,config,data=score(spec,json.loads((scene/'bound_config.json').read_text()),initial,derived)
checks['independent_strict_score_pass']=scored['outcome']=='PASS'
last=[f for f in trace if f['t']>=trace[-1]['t']-.5];hold={}
for n in ('jar','lid'):
    times=np.array([f['t'] for f in last]);pos=np.array([f['objects'][n]['position'] for f in last]);relpos=np.array([f['objects'][n]['relative_position_m'] for f in last])
    def palm_rotation(f):
        q=f['objects'][n]['palm_quaternion_wxyz'];return Rotation.from_quat([*q[1:],q[0]])
    relative=[palm_rotation(f).inv()*rotation(f['objects'][n]) for f in last]
    hold[n]={'max_measured_world_speed_m_s':float(np.linalg.norm(np.diff(pos,axis=0)/np.diff(times)[:,None],axis=1).max()),
        'max_solver_reported_speed_m_s':max(float(np.linalg.norm(f['objects'][n]['velocity'][:3])) for f in last),
        'max_relative_drift_m':float(np.linalg.norm(relpos-relpos[0],axis=1).max()),
        'max_relative_rotation_rad':max(float((relative[0].inv()*r).magnitude()) for r in relative),
        'min_hand_contact_N':min(f['objects'][n]['hand_contact_N'] for f in last),'max_table_contact_N':max(f['objects'][n]['table_contact_N'] for f in last)}
    h=hold[n];h['pass']=h['max_measured_world_speed_m_s']<.03 and h['max_relative_drift_m']<.02 and h['max_relative_rotation_rad']<.2 and h['min_hand_contact_N']>.1 and h['max_table_contact_N']<.1
checks['final_measured_motion_hold_pass']=all(h['pass'] for h in hold.values())
result={'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,'attachments':attachments,'max_recorded_angle_error_rad':max_angle_error,'independent_task_score':scored,
        'radii_measured_from_usd_m':{'jar_opening':opening_radius,'lid':lid_radius},
        'final_hold_from_measured_poses':hold,'raw_solver_velocity_hold_diagnostic_pass':report['hold_pass'],
        'speed_definition':'120 Hz finite difference of recorded world positions; 0.03 m/s threshold unchanged; raw solver velocity diagnostic retained separately',
        'actual_duration_s':trace[-1]['t'],'measured_turns':float(angles[-1]/(2*math.pi)),'first_release':released[0] if released else None,
        'final_measurements':derived[-1]['measurements'],'scene_sha256':report['scene_sha256'],'trace_sha256':hashlib.sha256(record_bytes(folder,'trace.json')).hexdigest()}
(out/'contact_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

sys.exit(0 if result['status']==a.expect else 1)

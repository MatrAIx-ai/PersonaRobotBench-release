"""Read-only contact/onset diagnostics, never a task-success threshold change."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def audit(folder):
    folder=Path(folder);e=json.loads((folder/'episode.json').read_text())
    trace=folder/'measured_state.npz';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(trace)!=e['trace_sha256']:raise ValueError('Trace fingerprint differs')
    contract=json.loads((folder/'frozen_contract.json').read_text())
    with np.load(trace,allow_pickle=False) as x:
        t=x['time_s'];q=x['root_quaternion_wxyz']
        tilt=np.arccos(np.clip(Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()[:,2,2],-1,1))
        force=np.linalg.norm(x['robot_environment_force_N'],axis=-1)
        bodies=e['provenance']['contact_diagnostic_body_paths'];env=e['provenance']['contact_diagnostic_environment_paths']
        if force.shape!=(len(t),len(bodies),len(env)):raise ValueError('Contact path ordering differs')
        start=e['start_index'];first=lambda mask:float(t[start+np.flatnonzero(mask[start:])[0]]) if mask[start:].any() else None
        events=[]
        for j,path in enumerate(env):
            if not path.startswith('/World/Desk/'):continue
            for i,body in enumerate(bodies):
                f=force[:,i,j];time=first(f>1.)
                if time is not None:events.append({'body':body,'environment':path,'first_above_1N_s':time,'max_force_N':float(f[start:].max())})
        events.sort(key=lambda r:r['first_above_1N_s'])
        return {'schema':'v2d_approach_contact_diagnostic.v1','id':e['id'],'episode_sha256':sha(folder/'episode.json'),'trace_sha256':e['trace_sha256'],
            'source_scene_sha256':e['source_scene_sha256'],'measured_frames':len(t),'task_start_index':start,
            'diagnostic_contact_threshold_N':1.,'diagnostic_threshold_scope':'Contact-onset diagnosis above sensor noise; not a changed success criterion.',
            'first_desk_contact_above_1N_s':events[0]['first_above_1N_s'] if events else None,'desk_contact_events':events,
            'root_tilt_first_above_0p05rad_s':first(tilt>.05),'root_tilt_first_above_contract_limit_s':first(tilt>contract['root_tilt_rad']),
            'contract_root_tilt_limit_rad':contract['root_tilt_rad'],'max_root_tilt_rad':float(tilt[start:].max()),
            'new_model_calls':0,'new_physics_steps':0,'source_replay':e.get('source_replay'),'original_motion_modified':e.get('original_motion_modified'),
            'scope':'Temporal association only; scene-only matched replay is required for causal comparison. No episode scores are altered.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=audit(a.input)
    with a.output.open('x',encoding='utf-8') as f:json.dump(r,f,indent=2)
    print(json.dumps({k:r[k] for k in ('id','first_desk_contact_above_1N_s','root_tilt_first_above_contract_limit_s','max_root_tilt_rad')}))

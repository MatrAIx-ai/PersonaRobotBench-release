from pathlib import Path
import json
import sys
import numpy as np

root=Path('/home/myid/zl00705/RoboBench_interaction_20261010/outputs/repair50_20261019')
rows=[]
for run in sorted(root.glob('physics*')):
    report=run/'report.json'
    if not report.exists():continue
    for sample in json.loads(report.read_text()).get('samples',[]):
        row={'run':run.name,'id':sample['number'],'tracking':sample['status'],
             'task':sample.get('contact_replay_outcome',{}),'error':sample.get('error'),
             'similarity':sample.get('executed_motion_similarity')}
        row['variant']=sample.get('variant')
        path=(run/sample['variant'] if sample.get('variant') else run)/str(sample['number'])/'private_object_trace.npz'
        if path.exists():
            z=np.load(path);t=z['time'];p=z['position'][:,0];v=z['linear_velocity'][:,0]
            maxima=np.flatnonzero((v[:-1,2]>0)&(v[1:,2]<=0))+1
            minima=np.flatnonzero((v[:-1,2]<0)&(v[1:,2]>=0))+1
            row['trace']={'apex_times_s':t[maxima].tolist(),'apex_z_m':p[maxima,2].tolist(),
                          'bounce_times_s':t[minima].tolist(),'bounce_z_m':p[minima,2].tolist(),
                          'max_speed_m_s':float(np.linalg.norm(v,axis=-1).max()),
                          'max_z_m':float(p[:,2].max()),'max_hand_force_N':float(z['hand_force'].max()),
                          'hand_contact_samples':int((z['hand_force']>.005).any(axis=-1).sum())}
        rows.append(row)
out=root/'current_physics_summary.json'
out.write_text(json.dumps(rows,indent=2))
if '--compact' in sys.argv:
    print(json.dumps([{'run':r['run'],'id':r['id'],'variant':r['variant'],
        'tracking':r['tracking'],'task':r['task'].get('task_outcome'),
        'checks':r['task'].get('checks'),'error':r['error'],
        'max_z_m':r.get('trace',{}).get('max_z_m'),
        'hand_contact_samples':r.get('trace',{}).get('hand_contact_samples')} for r in rows],indent=2))
else:print(json.dumps(rows,indent=2))

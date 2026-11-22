from pathlib import Path
import sys
import numpy as np
import json

root=Path('/home/myid/zl00705/RoboBench_interaction_20261010')
sys.path.insert(0,str(root/'scripts'))
from fit_sports_initial_contact import source_for
report=[]
for n in (605,606,607):
    source,_,_=source_for(n)
    times=source['target_times_seconds'];names=list(source['g1_link_names'])
    item={'id':n,'source_hands':{}}
    for side in ('left','right'):
        i=names.index(side+'_wrist_yaw_link');p=source['g1_positions_m'][:,i]
        v=np.gradient(p,times,axis=0)
        item['source_hands'][side]={'initial':p[0].tolist(),'minimum':p.min(0).tolist(),'maximum':p.max(0).tolist(),
            'initial_velocity':v[0].tolist(),'maximum_speed':float(np.linalg.norm(v,axis=1).max())}
    candidates=[Path('/dev/shm/robobench_source_remaining18_20261017/sports_in_hand_v1/replay_balls')/str(n)/'private_object_trace.npz']
    if n==607:candidates.append(root/'outputs/repair50_20261019/physics607_lower_right_source/607/private_object_trace.npz')
    item['runs']=[]
    for path in candidates:
        z=np.load(path);position=z['position'][:,0];end=position[-1];t=z['time']
        row={'path':str(path),'initial':position[0].tolist(),'final':end.tolist(),'minimum':position.min(0).tolist(),'maximum':position.max(0).tolist(),
             'peak_velocity':float(np.linalg.norm(z['linear_velocity'],axis=-1).max()),'time_of_apex':float(t[position[:,2].argmax()])}
        for key in ('hand_force','floor_force','support_force','nonhand_robot_force'):
            if key not in z:
                row[key]={'status':'NOT_MEASURED_IN_OLD_RUN'}
                continue
            row[key]={'maximum_N':float(z[key].max()),'samples_nonzero':int((z[key]>.005).sum())}
        item['runs'].append(row)
    report.append(item)
path=root/'outputs/repair50_20261019/ball_trace_diagnostics.json'
path.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))

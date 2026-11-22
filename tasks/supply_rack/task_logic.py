"""Identity-only observations and scorer-only persona rules. No simulator dependency."""
import copy
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def read_config(name):
    return json.loads((ROOT/'config'/name).read_text(encoding='utf-8'))
CONFIG=read_config('task.json')
PERSONAS=read_config('personas.json')

def initial_state():
    return {n:{'position':list(c['initial_position']),'orientation_wxyz':list(c['initial_orientation_wxyz'])} for n,c in CONFIG['objects'].items()}

def reference_state(persona):
    """Scorer/debug fixture only; never included in observations."""
    return read_config('reference_goals.json')[persona]

def make_observation(state,persona):
    if persona not in ('A','B'): raise ValueError('Unknown identity')
    return {'instruction':CONFIG['instruction'],'current_user':persona,'objects':copy.deepcopy(state),
            'observation_source':'simulator_ground_truth; identity label is the only user information'}

def rotation(q):
    if len(q)!=4 or not all(math.isfinite(float(v)) for v in q):raise ValueError('Invalid quaternion')
    norm=math.sqrt(sum(float(v)**2 for v in q))
    if norm<1e-8:raise ValueError('Zero quaternion')
    w,x,y,z=[float(v)/norm for v in q]
    return [[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]

def bounds(name,pose):
    p=pose['position'];r=rotation(pose['orientation_wxyz']);s=CONFIG['objects'][name]['size']
    if len(p)!=3 or not all(math.isfinite(float(v)) for v in p):raise ValueError('Invalid position')
    h=[sum(abs(r[i][j])*s[j]/2 for j in range(3)) for i in range(3)]
    return [p[i]-h[i] for i in range(3)],[p[i]+h[i] for i in range(3)]

def evaluate(state,persona,*,scope='runtime'):
    if persona not in ('A','B'):raise ValueError('Unknown identity')
    if scope not in ('runtime','geometry_only'):raise ValueError('Unknown evaluation scope')
    target=read_config('personas.json')[persona]['target_shelf_z_m']
    rules=CONFIG['scoring'];rack=CONFIG['rack'];checks={};metrics={};missing=[]
    try:
        boxes={n:bounds(n,state[n]) for n in CONFIG['objects']}
        for name,(lo,hi) in boxes.items():
            pose=state[name]
            checks[name+'_upright']=rotation(pose['orientation_wxyz'])[2][2]>=math.cos(math.radians(rules['upright_max_degrees']))
            checks[name+'_target_shelf']=abs(lo[2]-target)<=rules['height_tolerance_m']
            checks[name+'_fully_supported_footprint']=all(lo[i]>=rack[key][0]-1e-7 and hi[i]<=rack[key][1]+1e-7 for i,key in enumerate(('usable_x','usable_y')))
            checks[name+'_clear_above']=hi[2]<min((z-.02 for z in rack['shelf_heights'] if z>target),default=2)
            metrics[name+'_bottom_z_m']=lo[2]
            if scope=='runtime':
                for field in ('linear_velocity','angular_velocity','rest_duration_s','target_shelf_contact'):
                    if field not in pose:missing.append(name+'.'+field)
                if not any(x.startswith(name+'.') for x in missing):
                    speeds=[]
                    for field in ('linear_velocity','angular_velocity'):
                        v=pose[field]
                        if len(v)!=3 or not all(math.isfinite(float(x)) for x in v):raise ValueError('Invalid velocity')
                        speeds.append(math.sqrt(sum(float(x)**2 for x in v)))
                    rest=pose['rest_duration_s']
                    if not math.isfinite(rest) or rest<0 or type(pose['target_shelf_contact']) is not bool:raise ValueError('Invalid rest/contact evidence')
                    checks[name+'_at_rest']=speeds[0]<rules['linear_speed_max_m_s'] and speeds[1]<rules['angular_speed_max_rad_s'] and rest>=rules['rest_duration_s']
                    checks[name+'_shelf_contact']=pose['target_shelf_contact']
        names=list(boxes)
        for i,a in enumerate(names):
            for b in names[i+1:]:
                aa,bb=boxes[a],boxes[b]
                gap=max(bb[0][0]-aa[1][0],aa[0][0]-bb[1][0],bb[0][1]-aa[1][1],aa[0][1]-bb[1][1])
                checks[a+'_'+b+'_not_stacked_or_overlapping']=gap>=rules['minimum_gap_m']-1e-7
    except (KeyError,TypeError,ValueError,OverflowError) as exc:
        return {'success':None,'status':'NOT_EVALUATED','checks':checks,'error':str(exc),'evaluation_scope':scope}
    success=all(checks.values()) if not missing else None
    return {'success':success,'status':'NOT_EVALUATED' if missing else ('PASS' if success else 'FAIL'),
            'persona':persona,'checks':checks,'metrics':metrics,'missing_evidence':missing,'evaluation_scope':scope}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--state',required=True);p.add_argument('--persona',choices=['A','B'],required=True);p.add_argument('--geometry-only',action='store_true')
    a=p.parse_args();print(json.dumps(evaluate(json.loads(Path(a.state).read_text()),a.persona,scope='geometry_only' if a.geometry_only else 'runtime'),indent=2))

"""Object-state sports scorer. No robot-pose success proxies.

Trace NPZ: time[T], names[N], position[T,N,3], quaternion_wxyz[T,N,4],
linear_velocity[T,N,3], angular_velocity[T,N,3], hand_force[T,N,2],
grip_force[T,N,2], floor_force[T,N], support_force[T,N]. Forces in N.
grip_force is contact on the racket Grip collider only, not its frame.
Missing/invalid observations yield NOT_EVALUABLE, never a silent pass.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def sustained(mask, time, seconds):
    return [(a, b) for a, b in runs(mask) if time[b-1]-time[a] >= seconds]


def score(trace, config):
    try:
        return _score(trace, config)
    except (KeyError, ValueError, IndexError, TypeError) as error:
        return dict(task_outcome='NOT_EVALUABLE', success=None, error=str(error))


def _score(x, c):
    t = np.asarray(x['time'], float)
    names = list(np.asarray(x['names']).astype(str))
    if t.ndim != 1 or len(t) < 3 or len(names) != len(set(names)):
        raise ValueError('Invalid clock or duplicate object identities')
    if not np.isfinite(t).all() or not np.all(np.diff(t) > 0) or np.max(np.diff(t)) > c['max_sample_gap_s']+1e-8:
        raise ValueError('Missing/nonmonotonic/undersampled telemetry')
    shapes = dict(position=(3,), quaternion_wxyz=(4,), linear_velocity=(3,),
                  angular_velocity=(3,), hand_force=(2,), grip_force=(2,),
                  floor_force=(), support_force=())
    for key, tail in shapes.items():
        arr = np.asarray(x[key], float)
        if arr.shape != (len(t), len(names))+tail or not np.isfinite(arr).all():
            raise ValueError('Invalid observation '+key)
        if key.endswith('force') and np.min(arr) < -1e-8:
            raise ValueError('Forces must be nonnegative magnitudes')
    q = np.asarray(x['quaternion_wxyz'])
    if np.max(abs(np.linalg.norm(q, axis=-1)-1)) > .01:
        raise ValueError('Invalid orientation quaternion')
    missing = set(c['objects'])-set(names)
    if missing:
        raise ValueError('Missing objects '+str(sorted(missing)))
    p=np.asarray(x['position']); v=np.asarray(x['linear_velocity'])
    hand=np.asarray(x['hand_force']) >= c['hand_contact_N']
    floor=np.asarray(x['floor_force']) >= c['floor_contact_N']
    support=np.asarray(x['support_force']) >= c['support_contact_N']
    checks={}; metrics={}; events=[]
    group=c['task_group']

    if group == 'shoot_at_basket':
        j=names.index('basketball'); h=hand[:,j].any(axis=1)
        holds=sustained(h,t,c['min_hand_contact_s'])
        radius=c['ball_radius_m']; center=np.asarray(c['hoop_center_m'])
        clearance=c['hoop_inner_radius_m']-radius-c['rim_margin_m']
        successful=[]
        releases=[b for a,b in holds if b < len(t)]
        for release in releases:
            # Require ascent after a genuine hand contact. A dropped prop is not a shot.
            end=next((i for i in range(release,len(t)) if h[i] or floor[i,j] or support[i,j]),len(t))
            top=center[2]+radius; bottom=center[2]-radius
            def crossing(z, start):
                for k in range(max(start,release),end-1):
                    if p[k,j,2] > z >= p[k+1,j,2]:
                        f=(p[k,j,2]-z)/(p[k,j,2]-p[k+1,j,2])
                        return k, p[k,j]+f*(p[k+1,j]-p[k,j])
                return None
            upper=crossing(top,release)
            lower=crossing(bottom,upper[0] if upper else release)
            if not upper or not lower: continue
            a,b=upper[0],lower[0]
            section=np.vstack([upper[1],p[a+1:b+1,j],lower[1]])
            radial=float(np.linalg.norm(section[:,:2]-center[:2],axis=1).max())
            ascent=float(p[release:b+2,j,2].max()-p[release,j,2])
            if radial <= clearance and ascent >= c['min_shot_ascent_m'] and v[release:b+2,j,2].max()>0:
                successful.append(dict(release_t=float(t[release]),entry_t=float(t[a]),exit_t=float(t[b+1]),
                                       max_radial_error_m=radial,ascent_m=ascent))
        checks.update(prior_hand_contact=bool(holds),released_from_hand=bool(releases),
                      whole_ball_downward_hoop_passage=bool(successful))
        metrics.update(valid_shots=len(successful),radial_clearance_m=clearance)
        events=successful

    elif group == 'bounce_ball':
        j=names.index('basketball'); h=hand[:,j].any(axis=1)
        holds=sustained(h,t,c['min_hand_contact_s']); impacts=runs(floor[:,j])
        cycles=[]; last_hand=-1
        for a,b in impacts:
            prior=[(s,e) for s,e in holds if e<=a and e>last_hand and t[a]-t[e-1]<=c['max_cycle_s']]
            if not prior: continue
            s,e=prior[-1]
            if v[e-1:a+1,j,2].min()>-c['min_downward_speed_m_s']: continue
            next_impact=next((u for u,w in impacts if u>b),len(t))
            catches=[(u,w) for u,w in holds if u>=b and u<next_impact and t[u]-t[a]<=c['max_cycle_s']]
            if not catches: continue
            u,w=catches[0]
            rise=float(p[b:u+1,j,2].max()-p[a:b,j,2].min()) if u>=b and b>a else 0.
            if rise>=c['min_rebound_height_m'] and v[b:u+1,j,2].max()>=c['min_upward_speed_m_s']:
                cycles.append(dict(impact_t=float(t[a]),catch_t=float(t[u]),rebound_height_m=rise))
                # The catch can initiate the following bounce, but cannot credit two impacts.
                last_hand=u-1
        checks.update(prior_hand_contact=bool(holds),repeated_controlled_bounces=len(cycles)>=c['min_bounces'])
        gaps=np.diff([r['impact_t'] for r in cycles])
        checks['continuous_bounces']=bool(cycles) and bool(np.all(gaps<=c['max_cycle_s']))
        metrics.update(controlled_bounces=len(cycles),required_bounces=c['min_bounces']);events=cycles

    elif group == 'tennis_bat_swing':
        j=names.index('tennis_racket')
        grip=np.asarray(x['grip_force'])[:,j]>=c['hand_contact_N']
        valid=[]; retained=[]
        for side in range(2):
            for a,b in sustained(grip[:,side] & ~support[:,j] & ~floor[:,j],t,c['min_grip_s']):
                if b != len(t): continue  # A later dropped or released racket cannot be a controlled final result.
                first=np.flatnonzero(grip[:,side])
                kept=bool(len(first) and a==first[0])
                if c.get('require_retained_grip',False) and not kept:continue
                retained.append(dict(start_t=float(t[a]),end_t=float(t[b-1]),hand=side))
                # Track the physical racket head; translating the robot arm alone cannot pass.
                rot=Rotation.from_quat(q[a:b,j][:,[1,2,3,0]])
                head=p[a:b,j]+rot.apply(np.tile(c['racket_head_local_m'],(b-a,1)))
                excursion=float(np.linalg.norm(head-head[0],axis=1).max())
                angle=float(np.max((rot[0].inv()*rot).magnitude()))
                speed=float(np.linalg.norm(np.diff(head,axis=0)/np.diff(t[a:b])[:,None],axis=1).max())
                # V1 required an authored terminal stop. User task review for
                # V2 explicitly permits continuing motion while retaining grip.
                controlled=True
                if c.get('require_end_stop',True):
                    end=t[a:b]>=t[b-1]-c['end_hold_s']
                    controlled=bool(np.max(np.linalg.norm(v[a:b,j][end],axis=1))<=c['end_speed_m_s'] and
                                    np.max(np.linalg.norm(np.asarray(x['angular_velocity'])[a:b,j][end],axis=1))<=c['end_angular_speed_rad_s'])
                row=dict(start_t=float(t[a]),end_t=float(t[b-1]),hand=side,
                         head_excursion_m=excursion,rotation_rad=angle,head_peak_speed_m_s=speed,controlled_end=controlled,
                         terminal_stop_required=c.get('require_end_stop',True),retained_grip=kept)
                if excursion>=c['min_head_excursion_m'] and angle>=c['min_rotation_rad'] and speed>=c['min_head_speed_m_s'] and controlled:
                    valid.append(row)
        checks.update(handle_contact=bool(sustained(grip.any(axis=1),t,c['min_grip_s'])),
                      controlled_object_swing=bool(valid))
        if c.get('require_retained_grip',False):checks['retained_grip_to_end']=bool(retained)
        metrics.update(valid_swings=len(valid));events=valid

    elif group == 'juggle_table_tennis':
        catches=[]; counts={}; dropped=[]; airborne_count=np.zeros(len(t),int)
        for name in c['objects']:
            j=names.index(name); h=hand[:,j].any(axis=1)
            holds=sustained(h,t,c['min_hand_contact_s']); count=0
            for a,b in holds:
                if b>=len(t): continue
                after=[(u,w) for u,w in holds if u>b]
                if not after: continue
                u,w=after[0]
                launch=int(np.argmax(np.sum(np.asarray(x['hand_force'])[a:b,j],axis=0)))
                catch=int(np.argmax(np.sum(np.asarray(x['hand_force'])[u:w,j],axis=0)))
                airborne=(~h[b:u]) & (~floor[b:u,j]) & (~support[b:u,j])
                ascent=float(p[b:u+1,j,2].max()-p[b,j,2])
                if (t[u]-t[b]>=c['min_airborne_s'] and t[u]-t[b]<=c['max_flight_s'] and airborne.all()
                    and ascent>=c['min_throw_ascent_m'] and v[b:u,j,2].max()>0 and v[b:u+1,j,2].min()<0
                    and launch!=catch):
                    catches.append(dict(object=name,release_t=float(t[b]),catch_t=float(t[u]),
                                        launch_hand=launch,catch_hand=catch,ascent_m=ascent));count+=1
                    airborne_count[b:u]+=1
            counts[name]=count
            if holds and floor[holds[0][0]:,j].any(): dropped.append(name)
        catches.sort(key=lambda r:r['catch_t'])
        gaps=np.diff([r['catch_t'] for r in catches])
        # All three identities must participate; one ball repeatedly tossed is insufficient.
        checks.update(all_ball_identities=len(counts)==3,
                      alternating_catches_each_ball=all(n>=c['min_catches_per_ball'] for n in counts.values()),
                      continuous_sequence=bool(catches) and bool(np.all(gaps<=c['max_catch_gap_s'])),
                      interleaved_ball_identities=len(catches)>1 and all(a['object']!=b['object'] for a,b in zip(catches,catches[1:])),
                      alternating_catch_hands=len(catches)>1 and all(a['catch_hand']!=b['catch_hand'] for a,b in zip(catches,catches[1:])),
                      concurrent_airborne_balls=bool(sustained(airborne_count>=2,t,c['min_airborne_overlap_s'])),
                      no_floor_drops=not dropped)
        metrics.update(catches_per_ball=counts,dropped_objects=dropped);events=catches
    else:
        raise ValueError('Unknown task group '+str(group))
    passed=all(checks.values())
    return dict(task_outcome='PASS' if passed else 'FAIL',success=passed,
                task_group=group,checks=checks,failed_checks=[k for k,v in checks.items() if not v],
                metrics=metrics,events=events,threshold_origin=c.get('threshold_origin','AUTHORED_REVIEWABLE_V1'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True)
    p.add_argument('--trace',type=Path,required=True);p.add_argument('--config',type=Path)
    p.add_argument('--output',type=Path);a=p.parse_args()
    binding=json.loads((ROOT/f'motion_player/task_models/clips/{a.number:03d}/criteria_binding.json').read_text())
    config=json.loads((a.config or ROOT/binding['object_scoring_config']).read_text())
    with np.load(a.trace,allow_pickle=False) as data: result=score(data,config)
    result['number']=a.number
    text=json.dumps(result,indent=2)
    if a.output:a.output.write_text(text+'\n')
    print(text)


if __name__=='__main__':main()

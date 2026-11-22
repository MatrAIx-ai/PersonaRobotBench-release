"""Versioned shot-release scoring proposal; numeric thresholds are unchanged.

Duration-qualified measured hand contact can be followed by brief fingertip recontacts during release.
Evaluate each subsequent contact-run end until floor/support contact resets
that held episode. Existing reports remain bound to their original scorer;
this module does not replace source motion or default package scoring.
"""
import numpy as np
from sports_object_scoring import score as baseline_score,runs,sustained

def score(trace,config):
    try:
        return _score(trace,config)
    except (KeyError,ValueError,IndexError,TypeError) as error:
        return dict(task_outcome='NOT_EVALUABLE',success=None,error=str(error))

def _score(trace,config):
    baseline=baseline_score(trace,config)
    if baseline['task_outcome']=='NOT_EVALUABLE' or config.get('task_group')!='shoot_at_basket':return baseline
    for key in ('hand_contact_N','floor_contact_N','support_contact_N','min_hand_contact_s','ball_radius_m','hoop_inner_radius_m','rim_margin_m','min_shot_ascent_m','max_sample_gap_s'):
        if not np.isfinite(float(config[key])):raise ValueError('Nonfinite criterion '+key)
    target=np.asarray(config['hoop_center_m'],float)
    if target.shape!=(3,) or not np.isfinite(target).all():raise ValueError('Invalid hoop center')
    t=np.asarray(trace['time']);names=list(np.asarray(trace['names']).astype(str));j=names.index('basketball')
    h=(np.asarray(trace['hand_force'])[:,j]>=config['hand_contact_N']).any(axis=1)
    floor=np.asarray(trace['floor_force'])[:,j]>=config['floor_contact_N'];support=np.asarray(trace['support_force'])[:,j]>=config['support_contact_N']
    holds=sustained(h,t,config['min_hand_contact_s']);releases=[]
    for _,end in runs(h):
        if end>=len(t):continue
        # Recontact alone is insufficient: duration-qualified hand contact must precede
        # it, and floor/equipment contact after that hold invalidates the episode.
        if any(e<=end and not np.any((floor|support)[e:end]) for s,e in holds):releases.append(end)
    p=np.asarray(trace['position']);v=np.asarray(trace['linear_velocity']);center=np.asarray(config['hoop_center_m']);radius=config['ball_radius_m'];clearance=config['hoop_inner_radius_m']-radius-config['rim_margin_m'];successful=[]
    for release in releases:
        end=next((i for i in range(release,len(t)) if h[i] or floor[i] or support[i]),len(t))
        def crossing(z,start):
            for k in range(max(start,release),end-1):
                if p[k,j,2]>z>=p[k+1,j,2]:
                    f=(p[k,j,2]-z)/(p[k,j,2]-p[k+1,j,2]);return k,p[k,j]+f*(p[k+1,j]-p[k,j])
            return None
        upper=crossing(center[2]+radius,release);lower=crossing(center[2]-radius,upper[0] if upper else release)
        if not upper or not lower:continue
        a,b=upper[0],lower[0];section=np.vstack([upper[1],p[a+1:b+1,j],lower[1]]);radial=float(np.linalg.norm(section[:,:2]-center[:2],axis=1).max());ascent=float(p[release:b+2,j,2].max()-p[release,j,2])
        if radial<=clearance and ascent>=config['min_shot_ascent_m'] and v[release:b+2,j,2].max()>0:
            successful.append(dict(release_t=float(t[release]),entry_t=float(t[a]),exit_t=float(t[b+1]),max_radial_error_m=radial,ascent_m=ascent))
    checks=dict(prior_hand_contact=bool(holds),released_from_hand=bool(releases),whole_ball_downward_hoop_passage=bool(successful));passed=all(checks.values())
    return dict(task_outcome='PASS' if passed else 'FAIL',success=passed,task_group=config['task_group'],checks=checks,failed_checks=[k for k,v in checks.items() if not v],metrics=dict(valid_shots=len(successful),radial_clearance_m=clearance),events=successful,threshold_origin=config.get('threshold_origin','AUTHORED_REVIEWABLE_V1'))

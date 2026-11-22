"""Replay native camera pickup and stable held-viewpoint evidence."""
import math
from tasks.product_photography.task_logic import CONFIG,evaluate,_logic,initial_state

def measured_velocities(previous, current, dt):
    """World translation rate and shortest quaternion rotation rate from poses."""
    p,q=previous['camera'],current['camera']
    linear=[(b-a)/dt for a,b in zip(p['position'],q['position'])]
    a=p['orientation_wxyz'];b=q['orientation_wxyz']
    an=math.sqrt(sum(v*v for v in a));bn=math.sqrt(sum(v*v for v in b))
    a=[v/an for v in a];b=[v/bn for v in b]
    # b * conjugate(a), a world-frame incremental rotation.
    w=b[0]*a[0]+sum(b[i]*a[i] for i in (1,2,3))
    xyz=[-b[0]*a[1]+b[1]*a[0]-b[2]*a[3]+b[3]*a[2],
         -b[0]*a[2]+b[1]*a[3]+b[2]*a[0]-b[3]*a[1],
         -b[0]*a[3]-b[1]*a[2]+b[2]*a[1]+b[3]*a[0]]
    if w<0:w=-w;xyz=[-v for v in xyz]
    norm=math.sqrt(sum(v*v for v in xyz))
    factor=2*math.atan2(norm,w)/norm/dt if norm>1e-12 else 0.
    return linear,[v*factor for v in xyz]

def bilateral(events):
    hands={'left':set(),'right':set()}
    for e in events:
        if '/World/Objects/camera' not in e['actors'] or e['impulse_Ns']<=1e-6:continue
        for actor in e['actors']:
            for side in hands:
                for finger in ('thumb','index','middle'):
                    if actor.startswith('/World/Robot/') and f'{side}_hand_{finger}_' in actor:hands[side].add(finger)
    return any('thumb' in f and bool(f&{'index','middle'}) for f in hands.values())

def _normalize(q):
    n=math.sqrt(sum(v*v for v in q))
    if n<1e-12:raise ValueError('Degenerate orientation')
    return [v/n for v in q]

def _rotation_angle(a,b):
    """World-frame rotation from quaternion a to quaternion b, as an angle."""
    a=_normalize(a);b=_normalize(b)
    w=b[0]*a[0]+sum(b[i]*a[i] for i in (1,2,3))
    if w<0:w=-w
    return 2*math.acos(max(-1,min(1,w)))

def summarize_execution(rows,persona,dt):
    if not rows or not math.isfinite(dt) or abs(dt-CONFIG['physics_dt'])>1e-9:
        raise ValueError('Nonempty trace at configured dt required')
    if [r['step'] for r in rows]!=list(range(len(rows))):
        raise ValueError('Consecutive trace starting at zero required')
    initial_matches=all(_logic.matches(rows[0]['objects'],n,p) for n,p in initial_state().items())
    from tasks.product_photography.contacts import CameraContactPairs
    pairs=CameraContactPairs()
    base=_logic.validate_state(rows[0]['objects'])['camera'][0][2]
    cfg=CONFIG['evaluation'];air=longest=stable=0;lifted=False;max_lift=0.
    previous=rows[0]["objects"];tail=[]
    for row in rows:
        bottom=_logic.validate_state(row['objects'])['camera'][0][2]
        rise=bottom-base;max_lift=max(max_lift,rise);loaded=bilateral(row['contacts'])
        pairs.update(row['contact_events']);grasped=pairs.grasped()
        air=air+1 if loaded and rise>cfg['pickup_height_m'] else 0
        longest=max(longest,air);lifted|=max(0,air-1)*dt>=.1
        linear,angular=measured_velocities(previous,row['objects'],dt)
        previous=row['objects']
        # A photo needs a steady *pose*, not a steady per-step speed: a live
        # friction grasp jitters above any per-sample speed threshold while
        # the camera stays within a millimetre of one spot. Readiness therefore
        # only excludes *gross* motion (transit to the target, a drop): the
        # bound sits far above the native jitter scale (measured max
        # ~0.12 m/s / ~0.9 rad/s) and far below transit speed (~1.3 m/s), so
        # jitter is allowed and a real drop or move breaks the window.
        moving=(math.dist(linear,[0,0,0])>=cfg['transport_linear_speed_limit_m_s']
                or math.dist(angular,[0,0,0])>=cfg['transport_angular_speed_limit_rad_s'])
        ready=(grasped and lifted and not moving and all(math.isfinite(v) for v in linear+angular) and evaluate(row['objects'],persona,require_contacts=False)['success'])
        if ready:
            stable+=1;tail.append((row['objects']['camera']['position'],row['objects']['camera']['orientation_wxyz']))
        else:stable=0;tail=[]
    hold_n=int(round(cfg['hold_duration_s']/dt));held=stable>hold_n
    position_deviation=orientation_deviation=float('inf')
    if held:
        window=tail[-(hold_n+1):]
        # Excursion is measured from the pose at the START of the hold window,
        # not from the window mean: a constant-velocity drift has zero
        # deviation from its own mean and would otherwise slip through.
        anchor_p,anchor_q=window[0]
        position_deviation=max(math.dist(p,anchor_p) for p,_ in window)
        orientation_deviation=max(_rotation_angle(anchor_q,q) for _,q in window)
        # The drift budget comes from the original per-step limits scaled over
        # the hold window, capped by the pose tolerances the task already uses.
        position_budget=min(cfg['linear_speed_limit_m_s']*cfg['hold_duration_s'],cfg['position_tolerance_m'])
        orientation_budget=min(cfg['angular_speed_limit_rad_s']*cfg['hold_duration_s'],math.radians(cfg['orientation_tolerance_deg']))
        held=position_deviation<=position_budget and orientation_deviation<=orientation_budget
    return {'max_bottom_lift_m':max_lift,'longest_airborne_grasp_s':max(0,longest-1)*dt,
            'final_stable_viewpoint_s':max(0,stable-1)*dt,
            'hold_position_deviation_m':position_deviation,
            'hold_orientation_deviation_deg':math.degrees(orientation_deviation),
            'initial_scene_matches':initial_matches,
            'physical_hold_verified':bool(initial_matches and lifted and held)}

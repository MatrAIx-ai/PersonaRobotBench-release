"""Whiteboard wiping motion primitive. Only the trusted PhysX recorder removes marks.

Base and grasp use the benchmark's documented assists. This is not a
force-controlled wiping policy; the 1 mm commanded compression is explicit.
"""
import numpy as np


def wipe_region(env, region):
    from persona_robot_bench.control import skills, motion
    if env.task.key != 'whiteboard_reset':
        raise skills.SkillFailed('wipe_region requires whiteboard_reset')
    config=env.task.config
    if region not in config['mark_cells'] or region=='header':
        raise skills.SkillFailed('invalid wipe region')
    points=np.asarray(config['mark_cells'][region],float)
    # Arrange the sweep along three columns, alternating direction.
    ordered=[]
    for i,x in enumerate(sorted(set(points[:,0]))):
        col=sorted((p for p in points if p[0]==x),key=lambda p:p[1],reverse=bool(i%2))
        ordered.extend(col)
    # Center the local stance on the whole patch rather than its nearest corner.
    # This leaves equal reach margin for both ends of each wiping stroke.
    first=points.mean(axis=0)+[0,0,.01]
    if not any(n=='eraser' for n,_ in env.held.values()):
        skills.pick(env,'eraser',place_hint={'position':first.tolist(),'orientation_wxyz':[1,0,0,0]})
    # Reuse the collision-checked transport, keeping the tool in the hand.
    skills.place(env,'eraser',first.tolist(),[1,0,0,0],release=False,speed_mps=.12)
    side=next(s for s,(n,_) in env.held.items() if n=='eraser')
    current=env.backend.object_matrix('eraser')
    skills._carry(env,side,[current[:3,3],first+[0,0,.08]],.06,lambda _: [1,0,0,0])
    for point in ordered:
        index=next(i for i,p in enumerate(points) if np.allclose(p,point))
        if env.backend.physics and env.backend.adapter.coverage.values[region][index]==0:
            continue
        for compression in (.001,.002,.003,.004,.005):
            target=np.asarray(point)+[0,0,.01-compression]
            current=env.backend.object_matrix('eraser')[:3,3]
            skills._carry(env,side,[current,target],.025,lambda _: [1,0,0,0])
            for _ in range(6): skills._tick(env)
            if not env.backend.physics or env.backend.adapter.coverage.values[region][index]==0:
                break
        else:
            raise skills.SkillFailed(f'no erasing contact at {region} cell {index}')
    current=env.backend.object_matrix('eraser')[:3,3]
    skills._carry(env,side,[current,current+[0,0,.08]],.06,lambda _: [1,0,0,0])
    env.recorder.event(env.elapsed,'native_wipe_motion',region=region,max_commanded_compression_m=.005,
                       evidence='marks updated only by measured PhysX contact')

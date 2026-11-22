"""Measured rigid crumbs for clip 137; no source-video reconstruction claim."""
import math
import numpy as np


def residue_spec():
    return dict(revision='measured_dry_crumbs_velocity1_v6',
        objects={f'crumb_{i:02d}':dict(path=f'/World/Residue/crumb_{i:02d}',
            initial=[x,y,.707],size=[.01,.01,.01],mass_kg=.002)
            for i,(x,y) in enumerate((x,y) for x in [-.51,-.36,-.21,-.06] for y in [-.15,.10,.35])},
        board=dict(min=[-.65,-.62,.69],max=[.04,.62,.80]),
        catch_tray=dict(min=[-.69,.68,.57],max=[.09,.99,.76]),
        lanes={f'lane_{i}':x for i,x in enumerate([-.51,-.36,-.21,-.06])},
        initial_count=12,contact_offset_m=.002,rest_offset_m=.00005,solver_position_iterations=128,solver_velocity_iterations=1,
        max_depenetration_velocity_m_s=.25,
        contact_model_note='50 micrometre rest separation (0.5% of crumb width), 2 mm contact offset on crumbs/tray and 0.25 m/s maximum solver depenetration velocity; uncalibrated authored contact model',
        tool='Rigid carriage-mounted sweep bar; no cloth/wet-cleaning claim',
        fraction_definition='Fraction of conserved crumb IDs whose conservative bounds overlap the board')


def measure_residue(spec, states):
    expected=spec['objects']
    if set(states)!=set(expected):
        return dict(valid=False,reason='Missing or unexpected residue identities',residue_fraction=None)
    remaining=[];collected=[];lost=[];max_speed=0.
    for name,o in expected.items():
        s=states[name]
        p=np.asarray(s['position'],float);q=np.asarray(s['quaternion_wxyz'],float);v=np.asarray(s['velocity'],float)
        if p.shape!=(3,) or q.shape!=(4,) or v.shape!=(6,) or not np.isfinite(np.r_[p,q,v]).all() or not math.isclose(float(np.linalg.norm(q)),1.,abs_tol=1e-4):
            return dict(valid=False,reason='Invalid measured residue state',residue_fraction=None)
        # Circumscribed cube bounds are conservative at every orientation.
        extent=float(np.linalg.norm(np.asarray(o['size'])/2));lo=p-extent;hi=p+extent
        board=spec['board'];tray=spec['catch_tray']
        if np.all(hi>=board['min']) and np.all(lo<=board['max']):remaining.append(name)
        elif np.all(p>=tray['min']) and np.all(p<=tray['max']):collected.append(name)
        else:lost.append(name)
        max_speed=max(max_speed,float(np.linalg.norm(v[:3])))
    return dict(valid=True,residue_fraction=len(remaining)/len(expected),remaining_ids=remaining,
                collected_ids=collected,uncontained_ids=lost,identity_count=len(states),max_speed_m_s=max_speed,
                collection_complete=not remaining and not lost and max_speed<.05)


def build_residue(stage, spec):
    from pxr import PhysxSchema
    from build_interaction_scenes import body,shape
    for name,o in spec['objects'].items():
        body(stage,o['path'],o['initial'],o['mass_kg'])
        rigid=PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(o['path']))
        rigid.CreateSolverPositionIterationCountAttr(spec['solver_position_iterations'])
        rigid.CreateSolverVelocityIterationCountAttr(spec['solver_velocity_iterations'])
        rigid.CreateEnableCCDAttr(True)
        rigid.CreateMaxDepenetrationVelocityAttr(spec['max_depenetration_velocity_m_s'])
        prim=shape(stage,o['path']+'/shape',(0,0,0),o['size'],(.88,.65,.26)).GetPrim()
        contact=PhysxSchema.PhysxCollisionAPI.Apply(prim)
        contact.CreateContactOffsetAttr(spec['contact_offset_m']);contact.CreateRestOffsetAttr(spec['rest_offset_m'])
    tray_shapes=[shape(stage,'/World/ResidueTray/floor',(-.30,.835,.56),(.78,.31,.04),(.40,.49,.53))]
    for name,pos,size in [
        ('left',(-.70,.835,.655),(.02,.31,.15)),
        ('right',(.10,.835,.655),(.02,.31,.15)),
        ('back',(-.30,1.,.655),(.82,.02,.15)),
        ('front',(-.30,.67,.61),(.82,.02,.06)),
    ]:
        tray_shapes.append(shape(stage,'/World/ResidueTray/'+name,pos,size,(.40,.49,.53)))
    for obj in tray_shapes:
        contact=PhysxSchema.PhysxCollisionAPI.Apply(obj.GetPrim())
        contact.CreateContactOffsetAttr(spec['contact_offset_m'])
        contact.CreateRestOffsetAttr(0.)

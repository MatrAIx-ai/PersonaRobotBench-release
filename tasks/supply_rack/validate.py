"""CPU adversarial scoring tests; optionally validate the complete relocated USD package."""
import copy
import hashlib
import json
from pathlib import Path
import task_logic as t

def main():
    checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:raise AssertionError(name)
    for p,other in [('A','B'),('B','A')]:
        goal=t.reference_state(p)
        check(p+'_own_goal',t.evaluate(goal,p,scope='geometry_only')['success'])
        check(p+'_opposite_goal',t.evaluate(goal,other,scope='geometry_only')['success'] is False)
        check(p+'_initial_fails',t.evaluate(t.initial_state(),p,scope='geometry_only')['success'] is False)
        check(p+'_missing_runtime_evidence',t.evaluate(goal,p)['status']=='NOT_EVALUATED')
        alternate=copy.deepcopy(goal)
        for s in alternate.values():s['position'][1]=.04
        check(p+'_alternate_valid_layout',t.evaluate(alternate,p,scope='geometry_only')['success'])
        for case in ('overhang','tilt','stack','wrong_low','wrong_high','missing','nan'):
            bad=copy.deepcopy(goal);a,b=list(bad)[:2]
            if case=='overhang':bad[a]['position'][0]=.43
            if case=='tilt':bad[a]['orientation_wxyz']=[.70710678,.70710678,0,0]
            if case=='stack':bad[a]['position']=[*bad[b]['position'][:2],bad[b]['position'][2]+.12]
            if case.startswith('wrong_'):
                z=.35 if case=='wrong_low' else 1.45
                for n,s in bad.items():s['position'][2]=z+t.CONFIG['objects'][n]['size'][2]/2
            if case=='missing':del bad[a]
            if case=='nan':bad[a]['position'][0]=float('nan')
            check(p+'_'+case,t.evaluate(bad,p,scope='geometry_only')['success'] is not True)
        dynamic={n:{**s,'linear_velocity':[0,0,0],'angular_velocity':[0,0,0],'rest_duration_s':.6,'target_shelf_contact':True} for n,s in goal.items()}
        check(p+'_runtime_fixture',t.evaluate(dynamic,p)['success'])
        for case in ('moving','no_contact','short_rest'):
            bad=copy.deepcopy(dynamic);name=next(iter(bad))
            field,value={'moving':('linear_velocity',[.1,0,0]),'no_contact':('target_shelf_contact',False),'short_rest':('rest_duration_s',.1)}[case]
            bad[name][field]=value;check(p+'_'+case,t.evaluate(bad,p)['success'] is False)
    a=t.make_observation(t.initial_state(),'A');b=t.make_observation(t.initial_state(),'B');a.pop('current_user');b.pop('current_user')
    check('observations_identical_except_identity',a==b)
    check('no_persona_or_goal_fields',set(a)=={'instruction','objects','observation_source'})
    from pxr import Usd,UsdGeom,UsdPhysics
    for path in (t.ROOT/'scenes').glob('*.usda'):
        stage=Usd.Stage.Open(str(path));check(path.name+'_composition',stage is not None and not stage.GetCompositionErrors())
        check(path.name+'_units',UsdGeom.GetStageMetersPerUnit(stage)==1 and UsdGeom.GetStageUpAxis(stage)=='Z')
        check(path.name+'_portable',all(not x.realPath or Path(x.realPath).resolve().is_relative_to(t.ROOT.resolve()) for x in stage.GetUsedLayers()))
        robot=stage.GetPrimAtPath('/World/Robot')
        if robot:check(path.name+'_43_joints',sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))==43)
        for n,c in t.CONFIG['objects'].items():
            check(path.name+'_'+n+'_dynamic',stage.GetPrimAtPath(c['prim_path']).HasAPI(UsdPhysics.RigidBodyAPI))
        check(path.name+'_no_people',not any(any(word in str(p.GetPath()).lower() for word in ('patient','person','human','clinician')) for p in stage.Traverse()))
        for k,z in enumerate(t.CONFIG['rack']['shelf_heights']):
            shelf=stage.GetPrimAtPath(f'/World/Rack/Shelf{k}')
            wires=[p for p in shelf.GetChildren() if p.GetName().startswith('Wire')]
            check(path.name+f'_shelf{k}_wire_colliders',len(wires)==43 and all(p.HasAPI(UsdPhysics.CollisionAPI) for p in wires))
            check(path.name+f'_shelf{k}_top_height',all(abs(p.GetAttribute('xformOp:translate').Get()[2]+p.GetAttribute('radius').Get()-z)<1e-6 for p in wires))
        if path.name=='supply_rack_g1.usda':
            for n,c in t.CONFIG['objects'].items():
                check('usd_initial_'+n,all(abs(a-b)<1e-6 for a,b in zip(stage.GetPrimAtPath(c['prim_path']).GetAttribute('xformOp:translate').Get(),c['initial_position'])))
    for entry in json.loads((t.ROOT/'assets/vendor/provenance.json').read_text())['files']:
        check('vendor_'+entry['path'],hashlib.sha256((t.ROOT/entry['path']).read_bytes()).hexdigest()==entry['sha256'])
    report=json.dumps({'passed':len(checks),'checks':checks},indent=2)
    out=t.ROOT/'validation/offline.json';out.parent.mkdir(exist_ok=True);out.write_text(report)
    (t.ROOT/'validation_report.json').write_text(report)
    print('Passed',len(checks),'offline checks')
if __name__=='__main__':main()

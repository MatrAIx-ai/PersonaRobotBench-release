"""Validate USD composition, G1 assets, and both persona outcomes (plus physical-layout and clinical-rule checks for the medical suite)."""
import copy
import hashlib
import importlib
import json
import sys
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics


def validate(root):
    root=Path(root)
    sys.path.insert(0,str(root))
    from task_logic import CONFIG, initial_state, make_observation, evaluate
    from scene_state import state_from_stage
    from plan_task import plan
    medical=CONFIG.get('suite')=='medical'
    if medical:
        from task_logic import PERSONAS
        from robobench_support.persona_task_logic import persona_rule_checks
        from robobench_support.physical_layout_checks import bounds_match, layout_report, robot_clearance
    checks={}
    def check(name,condition):
        checks[name]=bool(condition)
        if not condition:raise AssertionError(name)
    states={}
    for file in (CONFIG['scene_name']+'.usda',CONFIG['scene_name']+'_g1.usda','goal_A.usda','goal_B.usda'):
        stage=Usd.Stage.Open(str(root/'scenes'/file))
        check(file+'_opens',stage is not None and not stage.GetCompositionErrors())
        check(file+'_units',UsdGeom.GetStageMetersPerUnit(stage)==1 and UsdGeom.GetStageUpAxis(stage)=='Z')
        check(file+'_physics',sum(p.IsA(UsdPhysics.Scene) for p in stage.Traverse())==1)
        check(file+'_camera',stage.GetPrimAtPath('/World/Cameras/Overview').IsA(UsdGeom.Camera))
        if '_g1' in file or file.startswith('goal_'):
            robot=stage.GetPrimAtPath('/World/Robot')
            check(file+'_G1_43_joints',sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))==43)
            check(file+'_fixed_base',stage.GetPrimAtPath('/World/Robot/TaskBaseAnchor').HasAPI(UsdPhysics.ArticulationRootAPI))
        for name,cfg in CONFIG['objects'].items():
            prim=stage.GetPrimAtPath(cfg['prim_path'])
            check(file+'_'+name+'_dynamic',prim.HasAPI(UsdPhysics.RigidBodyAPI))
            check(file+'_'+name+'_collision',any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim)))
            check(file+'_'+name+'_mass',UsdPhysics.MassAPI(prim).GetMassAttr().Get()>0)
        if medical and file==CONFIG['scene_name']+'.usda':
            for name,ok in bounds_match(stage,CONFIG).items():
                check(file+'_'+name+'_config_bounds_match_collision_geometry',ok)
        elif medical:
            for name,result in layout_report(stage,CONFIG).items():
                check(file+'_'+name+'_rests_on_static_surface',result['supported'])
                check(file+'_'+name+'_clear_of_static_colliders',result['static_clearance'])
                check(file+'_'+name+'_clear_of_other_objects',result['object_clearance'])
            if '_g1' in file:check(file+'_robot_rest_pose_clear_of_furniture',robot_clearance(stage,CONFIG)['clear'])
        if '_g1' in file:states['initial']=state_from_stage(stage)
        if file.startswith('goal_'):states[file[5]]=state_from_stage(stage)
    check('initial_matches_config',states['initial']==initial_state())
    for persona in ('A','B'):
        other='B' if persona=='A' else 'A'
        check(persona+'_goal_passes',evaluate(states[persona],persona)['success'])
        check(persona+'_goal_fails_other',not evaluate(states[persona],other)['success'])
        check(persona+'_initial_fails',not evaluate(states['initial'],persona)['success'])
        bad=copy.deepcopy(states[persona]);bad[next(iter(bad))]['position'][0]=float('nan')
        check(persona+'_invalid_rejected',not evaluate(bad,persona)['success'])
        bad=copy.deepcopy(states[persona]);bad[next(iter(bad))]['position'][2]+=.3
        check(persona+'_lifted_rejected',not evaluate(bad,persona)['success'])
    a,b=(make_observation(states['initial'],p) for p in ('A','B'))
    check('same_instruction',a['instruction']==b['instruction']==CONFIG['instruction'])
    check('same_initial_objects',a['objects']==b['objects'])
    check('different_preferences',a['persona']['preferences']!=b['persona']['preferences'])
    check('different_plans',plan('A')['actions']!=plan('B')['actions'])
    mutations={'dining':('A','fork',[.26,.21,.784]),'bedside':('B','glasses',[.1,-.05,.738]),
               'handover':('B','mug',[-.43,.34,.975]),'living':('B','drink',[.30,-.28,.48]),
               'overbed':('B','water_cup',[.39,.05,.86]),'medication':('A','green_bottle',[.18,.05,.8295]),
               'mayo':('A','scalpel',[.53,.02,.908]),'phlebotomy':('A','discard_tube',[-.35,.06,.8345])}
    persona,name,pos=mutations[CONFIG['task_type']]
    bad=copy.deepcopy(states[persona]);bad[name]['position']=pos
    result=evaluate(bad,persona)
    check('wrong_preference_rejected',not result['success'])
    if medical:
        # The mutation must fail on the preference itself, not on a collision it happens to create.
        check('wrong_preference_rejection_isolated',all(v for k,v in result['checks'].items() if k.endswith('_separate')))
        # Mirroring the placed objects across the task's axis of symmetry must break the persona's goal.
        layout,typ=CONFIG['layout'],CONFIG['task_type']
        mirror={'overbed':(lambda:layout['patient']['midline_x'],lambda prefs,n:prefs[n] in ('patient_left','patient_right')),
                'mayo':(lambda:layout['surgeon']['position'][0],lambda prefs,n:n in prefs['mayo_instruments']),
                'phlebotomy':(lambda:sum(layout['draw_rack']['wells_x'])/len(layout['draw_rack']['wells_x']),lambda prefs,n:n in prefs['draw_order'])}.get(typ)
        if mirror:
            x0,selected=mirror
            for persona in ('A','B'):
                flipped=copy.deepcopy(states[persona])
                for n,pose in flipped.items():
                    if selected(PERSONAS[persona]['preferences'],n):pose['position'][0]=2*x0()-pose['position'][0]
                result=evaluate(flipped,persona)
                check(persona+'_mirrored_layout_rejected',not result['success'] and all(v for k,v in result['checks'].items() if k.endswith('_separate')))
        if CONFIG['task_type']=='mayo':
            for persona in ('A','B'):
                wrong=copy.deepcopy(states[persona]);wrong['scalpel']['orientation_wxyz']=[1,0,0,0]
                check(persona+'_scalpel_blade_toward_surgeon_rejected',not evaluate(wrong,persona)['success'])
    if medical:
        for persona in ('A','B'):
            for name,ok in persona_rule_checks(CONFIG,PERSONAS[persona]).items():check(persona+'_'+name,ok)
    manifest=json.loads((root/'assets/vendor/provenance.json').read_text())
    for item in manifest['files']:
        check('vendor_'+Path(item['path']).name,hashlib.sha256((root/item['path']).read_bytes()).hexdigest()==item['sha256'])
    scope='Offline composition, physics metadata, robot, personas and assets; runtime testing separate.'
    if medical:scope+=' Medical suite adds collision-bound, resting-contact, penetration, robot zero-pose clearance, isolated-mutation, mirrored-layout and persona-rule consistency checks on the authored layouts; these are geometric checks, not a physics rollout.'
    report={'passed':len(checks),'checks':checks,'scope':scope}
    (root/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Passed',len(checks),'checks for',CONFIG['title'])

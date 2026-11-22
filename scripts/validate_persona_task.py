"""Validate USD composition, G1 assets, and every persona outcome."""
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
    from task_logic import CONFIG, PERSONAS, initial_state, make_observation, evaluate
    from scene_state import state_from_stage
    from plan_task import plan
    checks={}
    def check(name,condition):
        checks[name]=bool(condition)
        if not condition:raise AssertionError(name)
    states={}
    personas=tuple(PERSONAS)
    files=(CONFIG['scene_name']+'.usda',CONFIG['scene_name']+'_g1.usda',*(f'goal_{persona}.usda' for persona in personas))
    for file in files:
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
        if '_g1' in file:states['initial']=state_from_stage(stage)
        if file.startswith('goal_'):states[file[5]]=state_from_stage(stage)
    check('initial_matches_config',states['initial']==initial_state())
    for persona in personas:
        check(persona+'_goal_passes',evaluate(states[persona],persona)['success'])
        for other in personas:
            if other!=persona:
                name = persona+'_goal_fails_other' if len(personas)==2 else persona+'_goal_fails_'+other
                check(name,not evaluate(states[persona],other)['success'])
        check(persona+'_initial_fails',not evaluate(states['initial'],persona)['success'])
        bad=copy.deepcopy(states[persona]);bad[next(iter(bad))]['position'][0]=float('nan')
        check(persona+'_invalid_rejected',not evaluate(bad,persona)['success'])
        bad=copy.deepcopy(states[persona]);bad[next(iter(bad))]['position'][2]+=.3
        check(persona+'_lifted_rejected',not evaluate(bad,persona)['success'])
    observations={p:make_observation(states['initial'],p) for p in personas}
    a=observations[personas[0]]
    check('same_instruction',all(obs['instruction']==CONFIG['instruction'] for obs in observations.values()))
    check('same_initial_objects',all(obs['objects']==a['objects'] for obs in observations.values()))
    check('different_preferences',len({json.dumps(obs['persona']['preferences'],sort_keys=True) for obs in observations.values()})==len(personas))
    check('different_plans',len({json.dumps(plan(p)['actions'],sort_keys=True) for p in personas})==len(personas))
    if CONFIG['task_type']=='container_stacking':
        bad=copy.deepcopy(states['B'])
        bad['container_light']['orientation_wxyz']=[0,0,0,1]
        check('wrong_preference_rejected',not evaluate(bad,'B')['success'])
        bad=copy.deepcopy(states['B'])
        bad['container_heavy']['position'],bad['container_medium_heavy']['position']=(
            bad['container_medium_heavy']['position'],bad['container_heavy']['position'])
        check('wrong_weight_order_rejected',not evaluate(bad,'B')['success'])
    elif CONFIG['task_type']=='drawer_organizer':
        bad=copy.deepcopy(states['A'])
        bad['marker']['position'][0]=bad['cable']['position'][0]
        check('wrong_preference_rejected',not evaluate(bad,'A')['success'])
        bad=copy.deepcopy(states['B'])
        bad['watch']['position']=list(bad['keys']['position'])
        check('duplicate_compartment_rejected',not evaluate(bad,'B')['success'])
        check('category_metadata_in_observation',a['object_semantics']['pen']['category']=='writing')
        check('divider_metadata_in_observation',a['object_semantics']['divider_spine']['divider_role']=='lengthwise_spine')
    elif CONFIG['task_type']=='serving_tray_loading':
        bad=copy.deepcopy(states['A'])
        bad['plate']['position'][0]=.32
        check('wrong_preference_rejected',not evaluate(bad,'A')['success'])
        bad=copy.deepcopy(states['B'])
        bad['snack_container']['position'][1]=.28
        check('blocked_front_access_rejected',not evaluate(bad,'B')['success'])
        check('mass_metadata_in_observation',a['object_semantics']['plate']['mass']==1.0)
        check('access_metadata_in_observation',a['object_semantics']['cup']['frequently_used'] is True)
    elif CONFIG['task_type']=='tool_pegboard_setup':
        bad=copy.deepcopy(states['A'])
        bad['hammer']['position'][0],bad['wrench']['position'][0]=bad['wrench']['position'][0],bad['hammer']['position'][0]
        check('wrong_workflow_order_rejected',not evaluate(bad,'A')['success'])
        bad=copy.deepcopy(states['B'])
        bad['screwdriver']['orientation_wxyz']=[.70710678,.70710678,0,0]
        check('unsafe_point_orientation_rejected',not evaluate(bad,'B')['success'])
        bad=copy.deepcopy(states['C'])
        bad['tape_measure']['position'][0]=.68
        check('noncompact_layout_rejected',not evaluate(bad,'C')['success'])
        check('workflow_metadata_in_observation',a['object_semantics']['hammer']['workflow_rank']==3)
        check('hook_metadata_in_observation',a['object_semantics']['hook_hammer']['attached_tool']=='hammer')
        check('three_personas_supported',set(PERSONAS)=={'A','B','C'})
    else:
        mutations={'dining':('A','fork',[.26,.21,.784]),'bedside':('B','glasses',[.1,-.05,.738]),
                   'handover':('B','mug',[-.43,.34,.975]),'living':('B','drink',[.30,-.28,.48]),
                   'kitchen':('B','spatula',[-.245,.22,.955]), 'beverage':('A','sparkling_water',[-.27,0,.95])}
        persona,name,pos=mutations[CONFIG['task_type']]
        bad=copy.deepcopy(states[persona]);bad[name]['position']=pos
        check('wrong_preference_rejected',not evaluate(bad,persona)['success'])
    if CONFIG['task_type']=='kitchen':
        for persona in ('A','B'):
            bad=copy.deepcopy(states[persona])
            first,second=('spice_basil','spice_cumin') if persona=='A' else ('spice_paprika','spice_basil')
            bad[first]['position'][0],bad[second]['position'][0]=bad[second]['position'][0],bad[first]['position'][0]
            check(persona+'_wrong_spice_order_rejected',not evaluate(bad,persona)['success'])
        check('frequency_metadata_in_observation',a['object_semantics']['spice_paprika']['frequency_rank']==1)
        check('different_storage_goal',states['A']['spatula']['position']!=states['B']['spatula']['position'])
    manifest=json.loads((root/'assets/vendor/provenance.json').read_text())
    for item in manifest['files']:
        check('vendor_'+Path(item['path']).name,hashlib.sha256((root/item['path']).read_bytes()).hexdigest()==item['sha256'])
    report={'passed':len(checks),'checks':checks,'scope':'Offline composition, physics metadata, robot, personas and assets; runtime testing separate.'}
    (root/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Passed',len(checks),'checks for',CONFIG['title'])

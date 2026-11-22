"""Offline checks of USD composition, persona goals, invalid outcomes, and portability."""
import copy
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics
from task_logic import ROOT, CONFIG, initial_state, reference_state, make_observation, evaluate
from scene_state import state_from_stage
from plan_task import plan

def main():
    checks, goal_scores = {}, {}
    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)
    for filename in (CONFIG['scene_name']+'.usda',CONFIG['scene_name']+'_g1.usda','goal_A.usda','goal_B.usda'):
        stage = Usd.Stage.Open(str(ROOT/'scenes'/filename))
        check(filename+'_resolves',stage is not None and not stage.GetCompositionErrors())
        check(filename+'_units',UsdGeom.GetStageMetersPerUnit(stage)==1 and UsdGeom.GetStageUpAxis(stage)=='Z')
        check(filename+'_single_physics_scene',sum(p.IsA(UsdPhysics.Scene) for p in stage.Traverse())==1)
        check(filename+'_overview_camera',stage.GetPrimAtPath('/World/Cameras/Overview').IsA(UsdGeom.Camera))
        if '_g1' in filename or filename.startswith('goal_'):
            robot = stage.GetPrimAtPath('/World/Robot')
            check(filename+'_43_G1_joints',sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))==43)
            check(filename+'_hands',all(robot.GetVariantSet(side+'_hand').GetVariantSelection()=='ThreeFinger' for side in ('left','right')))
            check(filename+'_fixed_base',stage.GetPrimAtPath('/World/Robot/TaskBaseAnchor').HasAPI(UsdPhysics.ArticulationRootAPI))
        for name,cfg in CONFIG['objects'].items():
            if cfg['movable']:
                prim = stage.GetPrimAtPath(cfg['prim_path'])
                check(filename+'_'+name+'_rigid',prim.HasAPI(UsdPhysics.RigidBodyAPI) and any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim)))
                check(filename+'_'+name+'_mass',UsdPhysics.MassAPI(prim).GetMassAttr().Get()>0)
        state = state_from_stage(stage)
        if filename==CONFIG['scene_name']+'_g1.usda':
            initial = state
        if filename.startswith('goal_'):
            persona = filename[5]
            for name,cfg in CONFIG['objects'].items():
                for key in cfg.get('fold_joints',{}):
                    joint=stage.GetPrimAtPath(cfg['placement_path']+'/Joints/'+key)
                    authored=joint.GetAttribute('state:angular:physics:position').Get()
                    measured=state[name]['fold_angles_rad'][key]
                    check(filename+'_'+name+'_'+key+'_physical_initial_fold',
                          authored is not None and abs(math.remainder(math.radians(authored)-measured,2*math.pi))<1e-5)
            score = evaluate(state,persona,require_contacts=False)
            goal_scores[persona] = score
            if not score['success']:
                print(json.dumps(score,indent=2))
            check(filename+'_passes_own_persona_geometry',score['success'])
            check(filename+'_fails_other_persona',not evaluate(state,'B' if persona=='A' else 'A',require_contacts=False)['success'])
    for name,pose in initial_state().items():
        check(name+'_initial_matches',math.dist(initial[name]['position'],pose['position'])<1e-6)
    a,b = (make_observation(initial,p) for p in ('A','B'))
    check('identical_instruction',a['instruction']==b['instruction']==CONFIG['instruction'])
    check('identical_initial_objects',a['objects']==b['objects'] and a['object_semantics']==b['object_semantics'])
    check('different_preferences',a['persona']['preferences']!=b['persona']['preferences'])
    check('goals_not_in_observations','target_position' not in json.dumps(a) and 'reference_goal' not in json.dumps(a))
    check('plans_differ',plan('A')['actions']!=plan('B')['actions'])
    for persona in ('A','B'):
        check('initial_fails_'+persona,not evaluate(initial,persona,require_contacts=False)['success'])
        name = next(k for k,cfg in CONFIG['objects'].items() if cfg['movable'])
        state = copy.deepcopy(reference_state(persona)); state[name]['position'][0]=float('nan')
        check('invalid_position_fails_'+persona,not evaluate(state,persona)['success'])
        state = copy.deepcopy(reference_state(persona)); state[name]['position'][2]+=.2
        check('lifted_object_fails_'+persona,not evaluate(state,persona,require_contacts=False)['success'])
    if CONFIG['task_type']=='coffee':
        for persona in ('A','B'):
            state=reference_state(persona); state['spoon']['position']=[.58,-.30,.7835]
            check('distant_spoon_fails_'+persona,not evaluate(state,persona)['success'])
        state=reference_state('A'); state['machine']['position'][0]+=.03
        check('moved_machine_fails',not evaluate(state,'A')['success'])
    elif CONFIG['task_type']=='shoes':
        state=reference_state('A'); state['frequent_left']['position'][2]=1.01
        check('one_shoe_on_wrong_shelf_fails',not evaluate(state,'A')['success'])
        state=reference_state('A'); state['frequent_right']['position']=list(state['frequent_left']['position'])
        check('overlapping_shoes_fail',not evaluate(state,'A')['success'])
    else:
        for persona,name in (('A','shirt'),('B','pants')):
            state=reference_state(persona)
            state[name]['fold_angles_rad']={key:0 for key in CONFIG['objects'][name]['fold_joints']}
            check('unfolded_'+name+'_in_drawer_fails',not evaluate(state,persona,require_contacts=False)['success'])
        state=reference_state('A'); state['pants']['fold_angles_rad']={'leg_fold':0}; state['pants']['position']=[-.30,.47,.391]
        check('A_allows_unfolded_pants_on_lower_shelf',evaluate(state,'A',require_contacts=False)['success'])
        state=reference_state('B')
        check('hovering_shirt_fails',not evaluate(state,'B')['success'])
        state['shirt']['hanger_contact']=True
        check('hanger_contact_required',evaluate(state,'B')['success'])
        stage=Usd.Stage.Open(str(ROOT/'scenes'/(CONFIG['scene_name']+'.usda')))
        for name,cfg in CONFIG['objects'].items():
            for key in cfg['fold_joints']:
                joint=stage.GetPrimAtPath(cfg['placement_path']+'/Joints/'+key)
                check(name+'_'+key+'_passive_hinge',joint.IsA(UsdPhysics.RevoluteJoint) and not UsdPhysics.DriveAPI(joint,'angular'))
    with tempfile.TemporaryDirectory(prefix='persona_task_validate_') as temp:
        moved=Path(temp)/ROOT.name
        shutil.copytree(ROOT,moved,ignore=shutil.ignore_patterns('__pycache__','previews','validation_report.json'))
        stage=Usd.Stage.Open(str(moved/'scenes'/(CONFIG['scene_name']+'_g1.usda')))
        check('relocated_package_resolves',not stage.GetCompositionErrors())
        robot=stage.GetPrimAtPath('/World/Robot')
        check('relocated_G1_has_43_joints',sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))==43)
    stage=Usd.Stage.Open(str(ROOT/'scenes'/(CONFIG['scene_name']+'_g1.usda')))
    stage.SetEditTarget(stage.GetSessionLayer())
    anchor=stage.GetPrimAtPath('/World/Robot/TaskBaseAnchor')
    anchor.SetActive(False)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath('/World/Robot/pelvis'))
    check('free_base_session_override_removes_anchor',not anchor.IsActive())
    check('free_base_has_single_articulation_root',sum(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')))==1)
    manifest=json.loads((ROOT/'assets/vendor/provenance.json').read_text())
    for entry in manifest['files']:
        check('vendor_hash_'+Path(entry['path']).name,hashlib.sha256((ROOT/entry['path']).read_bytes()).hexdigest()==entry['sha256'])
    report={'passed':len(checks),'checks':checks,'reference_geometry_scores':goal_scores,
            'initial_scene_sha256':hashlib.sha256((ROOT/'scenes'/(CONFIG['scene_name']+'.usda')).read_bytes()).hexdigest(),
            'validation_scope':'Offline USD, task logic and portability. Physical action smoke tests are separate.'}
    (ROOT/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Passed',len(checks),'checks for',CONFIG['title'])

if __name__=='__main__':
    main()

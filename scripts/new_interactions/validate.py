"""Validate semantics and, when USD is installed, composed assets. No GPU needed."""
import hashlib,json,math,subprocess,sys
from pathlib import Path
from scripts.new_interactions.catalog import active_catalogue
from scripts.new_interactions.logic import InteractionLogic
from scripts.new_interactions.fixtures import episode
from scripts.task_registry import resolve_task
ROOT=Path(__file__).resolve().parents[2]

def main():
    designs=active_catalogue()
    if not designs:
        print('No interaction designs in the public release; historical validation preserved')
        return
    try:
        from pxr import Usd,UsdGeom,UsdPhysics
        usd=True
    except ImportError:usd=False
    records=[]
    for c in designs:
        folder=ROOT / "tasks" / c['scene_name'];logic=InteractionLogic(folder);checks=[]
        assert resolve_task(c['scene_name'])==c['scene_name'];checks.append('stable_alias')
        assert resolve_task(c['task_id'])==c['scene_name'];checks.append('public_numeric_alias')
        initial=logic.initial_state()
        for p in logic.personas:
            trace,contacts=episode(logic,p);r=logic.score_trace(trace,contacts,p)
            assert r['success'] and sum(r['per_persona'].values())==1,(c['scene_name'],p,r)
            checks.extend([p+':synthetic_positive',p+':cross_persona_negatives'])
            assert not logic.score_trace(trace,[],p)['success'];checks.append(p+':contacts_required')
            obs=logic.make_observation(initial,p)
            assert not {'persona','current_user','target'}&set(obs);checks.append(p+':private_identity_omitted')
        if usd:
            for path in sorted((folder/'scenes').glob('*.usda')):
                stage=Usd.Stage.Open(str(path));assert stage and not stage.GetCompositionErrors(),path
                assert UsdGeom.GetStageUpAxis(stage)=='Z' and UsdGeom.GetStageMetersPerUnit(stage)==1
                for layer in stage.GetUsedLayers():
                    if not layer.anonymous:assert Path(layer.realPath).exists(),layer.identifier
                if not path.name.endswith('_g1.usda') and path.stem==c['scene_name']:continue
                robot=stage.GetPrimAtPath('/World/Robot');assert robot
                assert sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))==43
                for n,o in c['objects'].items():assert stage.GetPrimAtPath(o['prim_path']).HasAPI(UsdPhysics.RigidBodyAPI),n
                for n,f in c['fixtures'].items():
                    j=stage.GetPrimAtPath(f['joint_path']);assert j.IsA(UsdPhysics.RevoluteJoint if f['type']=='revolute' else UsdPhysics.PrismaticJoint)
                    d=UsdPhysics.DriveAPI(j,'angular' if f['type']=='revolute' else 'linear')
                    assert d.GetStiffnessAttr().Get()==0,n
                for cam in ('Overview','TopDown'):assert stage.GetPrimAtPath('/World/Cameras/'+cam).IsA(UsdGeom.Camera)
                checks.extend([path.name+':composition',path.name+':43_G1_joints',path.name+':passive_fixtures',path.name+':cameras'])
        report=dict(status='passed',task=c['scene_name'],checks=checks,check_count=len(checks),usd_validated=usd,
                    preference_cases=len(logic.personas),synthetic_fixture_only=True,physical_completion_validated=False)
        (folder/'validation.json').write_text(json.dumps(report,indent=2)+'\n');records.append(report)
    report=dict(status='passed',tasks=len(records),preference_cases=sum(r['preference_cases'] for r in records),
                check_count=sum(r['check_count'] for r in records),usd_validated=usd,records=records)
    (ROOT/'docs/new_interactions/validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','tasks','preference_cases','check_count','usd_validated')}))
if __name__=='__main__':main()

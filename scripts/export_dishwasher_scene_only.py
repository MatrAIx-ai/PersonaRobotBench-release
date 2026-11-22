"""Export procedural task geometry without any observed robot trajectory."""
import argparse,hashlib,json
from pathlib import Path
from pxr import Usd,UsdPhysics
p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--validation',type=Path,nargs='+',required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
case=json.loads((a.scene/'case.json').read_text());stage=Usd.Stage.Open(Usd.Stage.Open(str(a.scene/'source_scene.usda')).Flatten())
for path in ['/World/Actors','/World/Robot']:stage.RemovePrim(path)
assert not any(v.HasAPI(UsdPhysics.ArticulationRootAPI) for v in stage.Traverse())
assert sum(v.IsA(UsdPhysics.Joint) for v in stage.Traverse())==3
stage.SetStartTimeCode(0);stage.SetEndTimeCode(0);usd=a.output/'task_scene.usdc';stage.GetRootLayer().Export(str(usd))
spec=case['object_scene_spec'];spec.update(scope='PROCEDURAL_APPLIANCE_MODEL_ONLY: supply an independently controlled mobile G1; no robot trajectory included',
    scene='task_scene.usdc',scene_sha256=hashlib.sha256(usd.read_bytes()).hexdigest(),source_motion_included=False,policy_success_validated=False,scene_repair=case['scene_fit'])
proof=[]
for path in a.validation:
    report=json.loads(path.read_text());assert report['status']=='PASS' and all(report['checks'].values())
    assert report['scene_sha256']==hashlib.sha256((a.scene/'source_scene.usda').read_bytes()).hexdigest()
    proof.append({'physics_hz':report['physics_hz'],'report_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'scope':report['scope']})
spec['appliance']['validation_status']='SOURCE_SCENE_MECHANICS_PASS; NOT_UNLOADING_SUCCESS';spec['scene_repair']['status']='MECHANICS_VALIDATED_ONLY';spec['component_validation']=proof
(a.output/'scene.json').write_text(json.dumps(spec,indent=2)+'\n');print('EXPORTED_PROCEDURAL_MODEL_ONLY',usd,flush=True)

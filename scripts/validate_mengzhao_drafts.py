"""Check new USD drafts without implying Isaac Sim execution."""
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
TASKS = ('breakfast_preparation','product_photography','xylophone_performance')

def main():
    checks = {}
    hashes = {}
    for name in TASKS:
        task = importlib.import_module('tasks.'+name+'.task_logic')
        for file in sorted((ROOT / "tasks" / name/'scenes').glob('*.usda')):
            key = name+'/'+file.name
            stage = Usd.Stage.Open(str(file))
            checks[key+'/loaded'] = bool(stage)
            checks[key+'/active_composition'] = not stage.GetCompositionErrors()
            checks[key+'/active_layers_local'] = all(Path(layer.realPath).is_file() for layer in stage.GetUsedLayers() if layer.realPath)
            checks[key+'/z_up'] = UsdGeom.GetStageUpAxis(stage) == 'Z'
            if file.stem != name:
                joints = [p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)]
                checks[key+'/g1_43_joints'] = len(joints) == 43
                sets = stage.GetPrimAtPath('/World/Robot').GetVariantSets()
                checks[key+'/three_finger_hands'] = all(sets.GetVariantSet(s).GetVariantSelection() == 'ThreeFinger' for s in ('left_hand','right_hand'))
            cache = UsdGeom.XformCache()
            state = {}
            for obj,cfg in task.CONFIG['objects'].items():
                prim=stage.GetPrimAtPath(cfg['prim_path'])
                checks[key+'/'+obj+'/rigid'] = prim.HasAPI(UsdPhysics.RigidBodyAPI)
                matrix=cache.GetLocalToWorldTransform(prim);q=matrix.ExtractRotationQuat()
                state[obj]={'position':list(matrix.ExtractTranslation()),'orientation_wxyz':[q.GetReal(),*q.GetImaginary()]}
            expected = task.reference_state(file.stem[-1]) if file.stem.startswith('goal_') else task.initial_state()
            checks[key+'/poses_match_config'] = all(task._logic.matches(state,n,p) for n,p in expected.items())
            # A preset pose alone must never impersonate physical execution evidence.
            checks[key+'/no_unsupported_success'] = not any(task.evaluate(state,p)['success'] for p in task.PERSONAS)
            hashes[key]=hashlib.sha256(file.read_bytes()).hexdigest()
    for pattern in ('test_mengzhao_drafts.py', 'test_breakfast_selection.py', 'test_camera_photography.py'):
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p',pattern,'-v'],cwd=ROOT,check=True)
    report={'scope':'offline USD composition and scoring only','checks':checks,'passed':sum(checks.values()),'scene_sha256':hashes,
            'asset_scope':'Active composed three-finger G1 layers only. Optional unselected robot variants are not vendored; OmniPBR.mdl needs Isaac Sim.',
            'isaac_sim':'NOT_RUN','policy_success':'NOT_EVALUATED'}
    (ROOT/'validation/mengzhao_drafts_report.json').write_text(json.dumps(report,indent=2)+'\n')
    failed=[k for k,v in checks.items() if not v]
    if failed: raise AssertionError(failed)
    print(f'Passed {len(checks)} draft scene checks; Isaac Sim NOT_RUN.')
if __name__=='__main__':main()

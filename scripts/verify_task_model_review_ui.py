"""Headless native Kit UI/API smoke tests; no desktop layout claim."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import osqp

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/task_models62';report=dict(status='FAIL',scope='Native Kit widget/API checks in headless app; desktop panel layout not visually verified',samples=[])
source=ROOT/'motion_player/success_criteria.json'
before=hashlib.sha256(source.read_bytes()).hexdigest()
for number in [101,120,605]:
    with (out/f'ui_prepare_{number}.log').open('w') as log:
        subprocess.run(['/home/myid/zl00705/envs/robobench-usd-audit/bin/python','scripts/review_task_model.py',
                        '--number',str(number),'--export-only','--loops','1'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','6'))
app=SimulationApp(dict(headless=True,width=1280,height=800,renderer='RaytracedLighting',multi_gpu=False,
                      active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=4,create_new_stage=False,
                      extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
try:
    import isaac_threshold_overlay
    Original=isaac_threshold_overlay.ThresholdOverlay
    calls=[]
    class Probe(Original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            path=next(k for k in self.models if k.endswith('peeled_min' if self.packet['number']==101 else 'volume_min_ml'))
            model=self.models[path];value=model.get_value_as_float()
            model.set_value(value*.9);self.update()
            assert path in self.body()['changes']
            model.set_value(value);self.update()
            assert path not in self.body()['changes']
            self.timeline.pause();assert not self.timeline.is_playing()
            calls.append(dict(number=self.packet['number'],numeric_fields=len(self.models),edited_field=path,
                              change_and_reset='PASS',pause='PASS',original_thresholds_unchanged=True))
    isaac_threshold_overlay.ThresholdOverlay=Probe
    models=json.loads((ROOT/'motion_player/task_models/index.json').read_text())
    input_root=ROOT/'outputs/recheck700_20261015/input/motion_player/bundles'
    for number in [101,120,605]:
        item=next(x for x in models['samples'] if x['number']==number)
        folder=ROOT/'outputs/task_model_ui'/f'{number:03d}'
        sys.argv=['scripts/local_motion_replay.py','--sample',item['key'],'--bundle',str(input_root/item['playback']['bundle']),
                  '--output',str(folder),'--task-model-dir',str(ROOT/item['scene']),
                  '--criteria',str(ROOT/'outputs/task_model_replay'/f'{number:03d}'/'criteria.json'),
                  '--graphics-api','vulkan','--loops','1','--gui']
        if number<600:sys.argv.append('--threshold-overlay')
        else:sys.argv+=['--standalone','--sample-metadata',item['playback']['metadata']]
        runpy.run_path(str(ROOT/'scripts/local_motion_replay.py'),init_globals={'_shared_simulation_app':app},run_name='__main__')
        result=json.loads((folder/'verification.json').read_text())
        assert result['isaac_replay']=='PASS' and result['completed_loops']==1
        import omni.usd
        from pxr import Usd,UsdPhysics
        stage=omni.usd.get_context().get_stage()
        assert all(UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get()
                   for p in Usd.PrimRange(stage.GetPrimAtPath('/World/TaskObjects')) if p.HasAPI(UsdPhysics.RigidBodyAPI))
        report['samples'].append(dict(number=number,play_to_end='PASS',source_pose_readback=result['animation_readback'],
                                      static_prop_review='PASS',threshold_controls='PASS' if number<600 else 'No upstream criteria; notice only'))
    assert len(calls)==2 and hashlib.sha256(source.read_bytes()).hexdigest()==before
    report.update(status='PASS',threshold_panels=calls,upstream_criteria_sha256_unchanged=before)
finally:
    (out/'ui_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    app.close()

"""Verify the imported whiteboard bridge against its pinned infra source; no simulation."""
import copy, hashlib, importlib, json, subprocess, sys, types
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2];sys.path[:0]=[str(root),str(root/'tasks')]
from tasks.whiteboard_reset._support.adapter import namespace, LAYOUT_STREAM
import tasks.whiteboard_reset._support.adapter as current_adapter
import persona_robot_bench.registry as registry
from persona_robot_bench.task_api import Task
from persona_robot_bench.calibration import extract_cameras
from persona_robot_bench.control.stations import extract_obstacles
source_text=subprocess.check_output(['git','show','fbd32b07a9e65dea54f246df106df6062c2078f1:whiteboard_reset/_support/adapter.py'],cwd=root).decode()
original=types.ModuleType('tasks.whiteboard_reset._support._checked_adapter')
original.__package__='tasks.whiteboard_reset._support'
exec(compile(source_text,'fbd32b07a9e65dea54f246df106df6062c2078f1:whiteboard_reset/_support/adapter.py','exec'),original.__dict__)
checked=original.namespace('whiteboard_reset');current=namespace('whiteboard_reset')
assert LAYOUT_STREAM==135
checks={}
for seed in range(100,110):
    assert checked['seeded_initial_state'](seed)==current['seeded_initial_state'](seed)
    checks[f'layout_{seed}']=True
for p in 'ABCD':
    assert checked['expert_plan'](p)==current['expert_plan'](p)
    assert checked['planner_context']()==current['planner_context']()
    assert checked['reference_state'](p)==current['reference_state'](p)
    for q in 'ABCD':
        state=current['reference_state'](p)
        result=current['evaluate'](state,q)
        assert result==checked['evaluate'](state,q)
        assert result['success']==(p==q),result
        checks[f'cross_{p}_{q}']=True
    fixture=current['reference_episode'](p)
    state=current['with_evidence'](fixture.meta['final_state'],fixture)
    assert state['_synthetic_fixture']
    assert current['evaluate'](state,p)['success']
    assert not current['evaluate'](state,p,require_contacts=True)['success']
    checks[f'synthetic_runtime_rejected_{p}']=True
    bad=copy.deepcopy(fixture); bad.arrays[current['TRACE_ARRAY']]=np.array([255],dtype=np.uint8)
    assert not current['evaluate'](current['with_evidence'](bad.meta['final_state'],bad),p)['success']
    checks[f'bad_trace_rejected_{p}']=True
    state=current['initial_state']()
    assert not current['evaluate'](state,p)['success']
    checks[f'no_history_rejected_{p}']=True
for rel in ['_support/benchmark_runtime.py','_support/geometry_check.py','_support/native_control.py','_support/runtime.py','_support/scene_state.py','_support/mechanics.py','_support/common.py','_support/fixtures.py']:
    raw=subprocess.check_output(['git','show',f'fbd32b07a9e65dea54f246df106df6062c2078f1:whiteboard_reset/{rel}'],cwd=root)
    assert raw.decode().replace('../assets/vendor', '../../shared_desk/assets/vendor')==(root/'tasks/whiteboard_reset'/rel).read_text(),rel
    checks[f'exact_source_{rel}']=True
scene=root/'tasks/whiteboard_reset/scenes/whiteboard_reset_g1.usda'
cameras=json.loads((root/'persona_robot_bench/data/cameras.json').read_text())['scenes']['tasks/whiteboard_reset/scenes/whiteboard_reset_g1.usda']
assert extract_cameras(scene)==cameras
checks['current_scene_camera_calibration']=True
obstacles=json.loads((root/'persona_robot_bench/data/scene_obstacles.json').read_text())['whiteboard_reset']
assert extract_obstacles(scene)==obstacles
checks['current_scene_obstacle_calibration']=True
# Load the new adapter through the real benchmark API even before root updates the registry.
original_entries=registry.TASKS
if not any(e.folder=='whiteboard_reset' for e in registry.TASKS):
    registry.TASKS+= (registry.TaskEntry(14,'whiteboard_reset','whiteboard_reset','Personalized Whiteboard Reset',layout_id=135),)
task=Task('whiteboard_reset')
assert task.persona_ids()==list('ABCD')
assert task.entry.layout_seed==135
assert set(task.native.skill_handlers)=={'wipe_region'}
checks['runtime_api_binding']=True
for entry in original_entries:
    if entry.folder!='whiteboard_reset':
        old=Task(entry.key)
        assert old.object_names
        for p in old.persona_ids():
            old.initial_state();old.reference_state(p)
        checks[f'existing_runtime_load_{entry.number}']=True
print(json.dumps({'passed':len(checks),'checks':checks,'source':subprocess.check_output(['git','rev-parse','fbd32b07a9e65dea54f246df106df6062c2078f1'],cwd=root).decode().strip()},indent=2))

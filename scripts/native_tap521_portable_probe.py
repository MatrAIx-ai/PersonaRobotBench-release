"""Fresh-process CPU proof of a relocated native521 job; never starts Isaac."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdPhysics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();job=args.job.resolve();sys.path.insert(0,str(job/'scripts'));sys.path.insert(0,str(job))
    import native_tap521_qualification as q
    import components_tap521_g1_astra as wrapper
    from v2d_autonomous_policy import AutonomousPlanner,run_loop
    from interaction_geometry import joint_graph
    from component_source_context import load_context,attach_context
    for module in (q,wrapper):
        if Path(module.__file__).resolve().parent != job/'scripts':raise ValueError('Probe imported a different producer')
    prepared=q.read(job/'prepared.json');value=q.validate_manifest(job/'native_tap521_qualification.json')
    q.verify_files(job,prepared['source_files']);core=wrapper.load_core(job)
    assert q.sha(job/'scripts/native_tap521_core.py')==value['producer']['worker_sha256']
    assert q.core_ast(job/'scripts/native_tap521_core.py')==value['producer']['core_ast_sha256']
    stage=Usd.Stage.Open(str(job/'candidate/candidate.usda'));b=q.read(job/'candidate/native_binding.json')
    names=list(b['initial_joint_positions_rad']);positions=np.array([b['initial_joint_positions_rad'][n]for n in names])
    limits={p.GetName():np.deg2rad([UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(),UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get()])for p in stage.Traverse()if p.IsA(UsdPhysics.RevoluteJoint)}
    scene=q.read(Path(value['controls'][0]['package'])/'positive01/scene.json')
    env=SimpleNamespace(scene=SimpleNamespace(stage=stage),spec=scene,names=names,command=positions.copy(),bounds=limits,
        graph=joint_graph(stage),robot=SimpleNamespace(get_joint_positions=lambda:positions[None]),dt=1/240,steps=240,time=1.,skills=core.NativeTap.skills)
    action=dict(skill='close',object='target',target='work',speed_scale=1.,grip_scale=1.,duration_s=1.)
    before=positions.copy();assert wrapper.preflight_action(env,action,core) is None
    env.steps=q.BUDGET['action_deadline_step'];rejection=wrapper.preflight_action(env,action,core)
    assert rejection['status']=='failed' and np.array_equal(positions,before)
    # Exercise the actual copied policy, not a current/global mock. No request
    # is created after the four accepted-decision budget is already consumed.
    planner=AutonomousPlanner(job/'probe_never_created',{}, {},max_decisions=4);planner.decisions=[{}]*4
    class NoActuation:
        def observe(self):return dict(time_s=1.)
        def execute(self,action):raise AssertionError('Budget proof must never actuate')
    loop=run_loop(NoActuation(),planner,max_actions=16,max_sim_seconds=q.BUDGET['action_deadline_step']/240.-1.)
    assert loop['status']=='decision_budget_exhausted' and not (job/'probe_never_created').exists()
    env.observe=lambda:dict(control='CPU check of source task binding only')
    task=attach_context(wrapper.task_contract(env),load_context(job,521))
    assert task['clip_id']==521 and task['source_sample']==q.SOURCE and task['source_user_id']=='P01'
    proof=dict(schema='native_tap521_portable_cpu.v1',status='EXACT_CORE_AND_RELOCATED_SCENE_CPU_VERIFIED',
        source_sample=q.SOURCE,model_calls=0,simulator_calls=0,sdk_builder_executed=False,
        qualification_sha256=q.sha(job/'native_tap521_qualification.json'),core_byte_sha256=q.sha(job/'scripts/native_tap521_core.py'),
        core_ast_sha256=q.core_ast(job/'scripts/native_tap521_core.py'),
        policy_sha256=q.sha(job/'scripts/v2d_autonomous_policy.py'),policy_module=str(Path(sys.modules['v2d_autonomous_policy'].__file__).resolve()),
        original_builder_class_bytes_preserved=True,relocation=q.read(job/'native_tap521_relocation.json'),
        model_budget=q.BUDGET,termination_contract=q.TERMINATION,real_frozen_policy_budget_result=loop,
        complete_close_guard_accepts=True,complete_overlong_close_rejected_without_motion=rejection,
        own_source_task_context_verified=True,source_persona='N/A',response_schema=wrapper.action_schema(),
        physics_environment=value['physics_environment'],files_rehashed=len(prepared['source_files']),
        implementation_sha256={n:q.sha(job/'scripts'/n)for n in q.EXTRAS},
        original_control_outcomes={r['role']:r['task_outcome']for r in value['controls']},
        scope='Fresh CPU portability and orchestration proof only. Original full SDK/PBD build was measured by all three controls; no model outcome or new physics is inferred.')
    q.write_new(args.out,proof);print(json.dumps(dict(status=proof['status'],model_calls=0,simulator_calls=0)))


if __name__=='__main__':main()

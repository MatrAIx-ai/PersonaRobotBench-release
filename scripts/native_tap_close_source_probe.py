"""Fresh CPU target/source/constructor/reset proof; no SDK, PBD or model execution."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();job=a.job.resolve();sys.path[:0]=[str(job/'scripts'),str(job)]
    import native_tap_close_source_equivalence as eq
    import native_tap521_qualification as q
    import components_tap521_g1_astra as wrapper
    from component_source_context import load_context,attach_context
    for module in (eq,q,wrapper):
        if Path(module.__file__).resolve().parent!=job/'scripts':raise ValueError('Target probe imported another producer')
    prepared=q.read(job/'prepared.json');value=q.validate_manifest(job/'native_tap521_qualification.json');q.verify_mechanics(job,value,prepared)
    source=prepared['source_sample'];eq.validate_catalog(source,job)
    core=eq.load_mechanics_core(job)
    import b01_physics
    original=core.make_spec(521);target=eq.bind_spec(original,source,job);rows=[]
    flat=q.flattened(job/'candidate/candidate.usda');binding=q.read(job/'candidate/native_binding.json')
    for spec in (original,target):
        signature=eq.constructor_signature(spec)
        rows.append(dict(source=spec['source_sample'],constructor_signature=signature,composed_candidate_sha256=hashlib.sha256(flat.encode()).hexdigest(),initial_native_joints_rad=binding['initial_joint_positions_rad'],response_schema=wrapper.action_schema()))
    if rows[0]['constructor_signature']!=rows[1]['constructor_signature']:raise ValueError('Own tap constructor/reset/criteria differ')
    # Public construction uses the actual shared wrapper methods with fake
    # read-only native accessors; no physics step or model request is possible.
    import numpy as np
    class NativeBase:
        def observe(self):return dict(time_s=1.,clip_id=source['number'],source_sample=source,persona=b01_physics.PERSONA)
    env=eq.environment_class(wrapper.model_environment(SimpleNamespace(NativeTap=NativeBase)),target)()
    env.spec=target;env.names=list(binding['initial_joint_positions_rad']);env.skills=['open','close','observe','done'];env.steps=240;env.dt=1/240;env.reservoir_fraction=1.;env.tool_index=0
    env.robot=SimpleNamespace(get_joint_positions=lambda:np.array([list(binding['initial_joint_positions_rad'].values())]));env.bodies=SimpleNamespace(get_world_poses=lambda:(np.zeros((1,3)),np.array([[1.,0.,0.,0.]])))
    public=dict(task=attach_context(eq.task_contract(wrapper,env,target),load_context(job,source['number'])),observation=env.observe(),checker_sample=target['config']['sample'])
    proof=dict(schema=eq.SCHEMA,status='CPU_EXPLICIT_TAP_TEMPLATE_EQUAL_NOT_TARGET_SUCCESS',source=source,mechanics_template_clip_id=521,
        anchor_actual_gate=eq.verify_anchor_actual(job),qualification_sha256=q.sha(job/'native_tap521_qualification.json'),core_byte_sha256=q.sha(job/'scripts/native_tap521_core.py'),
        rows=rows,public_contract=public,model_budget=q.BUDGET,termination_contract=q.TERMINATION,
        model_calls=0,simulator_calls=0,sdk_builder_executed=False,target_task_success=None,target_physical_quality=None,source_persona_success=None,
        implementation_sha256={'scripts/'+name:q.sha(job/'scripts'/name)for name in (*eq.HELPERS,*q.EXTRAS,'b01_tap.py','b01_particles.py','b01_physics.py','components_remaining.py')},
        scope='Full composed native candidate/reset plus exact original rigid and particle constructor inputs compared in a fresh CPU process. Original SDK/PBD physical build remains qualified521; target public binding changes source/checker metadata only. No target outcome, fluid realism or source-persona success inferred.')
    eq.validate_proof(proof,source,job,value);q.write_new(a.out,proof);print(json.dumps(dict(status=proof['status'],source=source,model_calls=0,simulator_calls=0)))


if __name__=='__main__':main()

"""Fresh own-source CPU geometry/reset/checker proof; no SDK/model execution."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import native_fridge_close_source_equivalence as eq


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();job=args.job.resolve();view=job/'mechanics512';eq.install_private_imports(job)
    import components_fridge_close_g1_astra as wrapper
    from native_fridge512_portable_probe import canonical_scene
    q=eq.anchor;prepared=q.read(job/'prepared.json');source=prepared['source_sample'];_,qualification=q.verify_job(view)
    q.verify_files(job,prepared['source_files']);eq.validate_catalog(source,job)
    native=wrapper.native
    if Path(native.__file__).resolve().parent!=view/'scripts' or native.fixture.ROOT!=view:
        raise ValueError('Private native512 input root differs')
    original=Path(qualification['producer']['root'])
    with tempfile.TemporaryDirectory(prefix='fridge_source_cpu_')as folder:
        folder=Path(folder);spec=native.fixture.make_spec(512);base=copy.deepcopy(spec)
        public_base=eq.bind_spec(base,source,job)
        native.fixture.build_scene(folder/'fixture512.usda',base)
        native.fixture.build_scene(folder/'fixture_target.usda',public_base)
        fixture_left,_=canonical_scene(folder/'fixture512.usda',view);fixture_right,_=canonical_scene(folder/'fixture_target.usda',view)
        if fixture_left!=fixture_right:raise ValueError('Own-source authored fixture geometry differs')
        native.build_native_scene(folder/'native.usda',spec)
        actual,attributes=canonical_scene(folder/'native.usda',view)
        expected,original_attributes=canonical_scene(original/'evidence/initial.usda',original)
        if actual!=expected or attributes!=original_attributes or len(attributes)!=49:
            raise ValueError('Own-source native mechanics/reset differs from qualified512')
        public=eq.bind_spec(spec,source,job)
    if q.normalized_scene(spec)!=q.normalized_scene(q.read(original/'evidence/scene.json')):
        raise ValueError('Fresh private512 specification changed')
    ignored={'number','source_sample','config','scope','source_clip_id','mechanics_template_clip_id','native_family','criteria_origin'}
    if {k:v for k,v in spec.items()if k not in ignored}!={k:v for k,v in public.items()if k not in ignored}:
        raise ValueError('Own-source binding changed physical properties')
    proof512=q.read(view/'native_fridge512_cpu_proof.json')
    if spec['native_g1']['initial_joint_positions_rad']!=proof512['initial_joint_positions_rad']:
        raise ValueError('Own-source native reset changed')
    class ObservationStub:
        def observe(self):return dict(clip_id=512,source_sample=q.SOURCE,persona=native.fixture.PERSONA,time_s=1.)
    env=eq.environment_class(ObservationStub,public)()
    observation=env.observe()
    task=eq.bind_public(dict(key=f"v2d_clip{source['number']}_articulated_components",instruction=source['action'],
        success_criteria=public['config'],persona=native.fixture.PERSONA,model_budget=q.BUDGET,termination_contract=q.TERMINATION),source)
    from component_source_context import load_context
    context=load_context(job,source['number'])
    value=dict(schema=eq.SCHEMA,status='OWN_SOURCE_SCENE_RESET_CHECKER_CPU_EQUAL_NOT_TARGET_SUCCESS',source=source,
        anchor_actual_gate=eq.verify_anchor_actual(job),
        mechanics_template_clip_id=512,qualification_sha256=q.sha(job/'native_fridge512_qualification.json'),
        private512_proof_sha256=q.sha(view/'native_fridge512_cpu_proof.json'),implementation_sha256=eq.implementation_hashes(job),
        fresh_native_scene_equal=True,native_reset_equal=True,fixture_geometry_equal=True,physical_spec_equal=True,own_checker_equal=True,
        composed_native_scene_sha256=hashlib.sha256(actual.encode()).hexdigest(),composed_fixture_sha256=hashlib.sha256(fixture_left.encode()).hexdigest(),
        original_control_initial_usd_sha256=q.sha(original/'evidence/initial.usda'),native_joint_count=43,
        initial_native_joints_rad=spec['native_g1']['initial_joint_positions_rad'],response_schema=wrapper.action_schema(),
        public_task=task,public_observation=observation,source_context_sha256=q.sha(job/'source_user.json'),
        model_budget=q.BUDGET,termination_contract=q.TERMINATION,model_calls=0,simulator_calls=0,
        target_task_success=None,target_physical_quality=None,source_persona_success=None,
        scope='Explicit own-source metadata/checker over unchanged private512 native build and reset; CPU equality only, no target physical outcome.')
    with args.out.open('x')as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=value['status'],source=source,model_calls=0,simulator_calls=0)))


if __name__=='__main__':main()

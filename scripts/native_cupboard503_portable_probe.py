"""Fresh CPU composed-scene/reset proof for exact503; no simulator/model calls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace


def canonical_scene(path,root):
    """Compare registered PhysX attributes without changing their name/type/value."""
    from pxr import Usd
    stage=Usd.Stage.Open(str(path));layer=stage.Flatten();layer.documentation='';attributes=[]
    for prim in stage.Traverse():
        attr=prim.GetAttribute('physxContactReport:threshold')
        if not attr:continue
        if str(attr.GetTypeName())!='float'or attr.Get()!=0.:
            raise ValueError('Unexpected contact-report threshold in503 CPU comparison')
        if 'PhysxContactReportAPI'not in str(prim.GetMetadata('apiSchemas')):
            raise ValueError('Contact threshold has no authored PhysX report API')
        # Standalone USD lacks the SDK's registered PhysX schema and authors
        # this exact API attribute as custom. Its SDK-authored peer is built-in.
        # Normalize only that bit in an in-memory flattened comparison copy.
        layer.GetAttributeAtPath(attr.GetPath()).custom=False;attributes.append(str(attr.GetPath()))
    return layer.ExportToString().replace(str(root),'QUALIFIED_JOB'),attributes


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();job=a.job.resolve();sys.path.insert(0,str(job/'scripts'))
    import components_cupboard_close_g1 as native
    import components_cupboard_close_g1_astra as wrapper
    import native_cupboard503_qualification as q
    from pxr import Usd
    from v2d_autonomous_policy import AutonomousPlanner,run_loop
    for module in (native,wrapper,q):
        if Path(module.__file__).resolve().parent!=job/'scripts':raise ValueError('Different503 producer imported')
    prepared=q.read(job/'prepared.json');qualification=q.read(job/'native_cupboard503_qualification.json')
    q.verify_files(job,prepared['source_files']);q.verify_files(job,qualification['producer']['source_files'])
    original=Path(qualification['producer']['root']);before=q.read(original/'evidence/scene.json')
    with tempfile.TemporaryDirectory(prefix='native503_scene_probe_')as folder:
        scene=Path(folder)/'initial.usda';spec=native.fixture.make_spec(503);native.build_native_scene(scene,spec)
        left,original_attrs=canonical_scene(original/'evidence/initial.usda',original);right,new_attrs=canonical_scene(scene,job)
        if original_attrs!=new_attrs or len(new_attrs)!=49:raise ValueError('503 contact-report inventory differs')
        if left!=right:raise ValueError('Fresh503 composed scene/reset differs from measured control')
        scene_sha=hashlib.sha256(right.encode()).hexdigest()
    if q.normalized_scene(spec)!=q.normalized_scene(before):raise ValueError('Fresh503 spec/criteria differ from measured control')
    planner=AutonomousPlanner.__new__(AutonomousPlanner);planner.decisions=[{} for _ in range(4)];planner.max_decisions=4;planner.pending=[]
    env=SimpleNamespace(observe=lambda:dict(time_s=1.),execute=lambda _:(_ for _ in ()).throw(AssertionError('No action permitted in budget fixture')),record=lambda _:None)
    budget=run_loop(env,planner,max_actions=16,max_sim_seconds=98.)
    if budget['status']!='decision_budget_exhausted':raise ValueError('Frozen model policy did not terminate normally at four decisions')
    value=dict(schema='native_cupboard503_portable_cpu.v1',status='FRESH_SCENE_RESET_AND_FROZEN_POLICY_CPU_VERIFIED',source_sample=q.SOURCE,
        qualification_sha256=q.sha(job/'native_cupboard503_qualification.json'),composed_scene_sha256=scene_sha,
        normalized_scene_equal=True,normalization='Root-layer documentation, exact qualified-job root prefix, and only the custom/built-in bit of49 declared PhysxContactReportAPI float threshold=0 attributes. All property names/types/values, schema applications, geometry and asset bytes remain compared.',
        contact_schema_custom_bit_normalized_paths=new_attrs,
        original_control_initial_usd_sha256=q.sha(original/'evidence/initial.usda'),original_task_config_sha256=q.sha(job/'task_config.json'),
        native_joint_count=spec['native_g1']['native_joint_count'],initial_joint_positions_rad=spec['native_g1']['initial_joint_positions_rad'],
        model_budget=q.BUDGET,termination_contract=q.TERMINATION,real_frozen_policy_budget_result=budget,response_schema=wrapper.action_schema(),
        implementation_sha256={'scripts/'+n:q.sha(job/'scripts'/n)for n in (*q.EXTRAS,'components_cupboard_close_g1.py','components_articulated_g1.py','components_g1_mounted_tool.py','v2d_autonomous_policy.py')},
        model_calls=0,simulator_calls=0,target_task_success=None,target_physical_quality=None)
    with a.out.open('x')as out:json.dump(value,out,indent=2,allow_nan=False);out.write('\n')
    print(json.dumps(dict(status=value['status'],native_joint_count=value['native_joint_count'],model_calls=0,simulator_calls=0)))


if __name__=='__main__':main()

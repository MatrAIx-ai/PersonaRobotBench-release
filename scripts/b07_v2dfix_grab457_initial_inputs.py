"""Independent exact pre-advance state comparison and frozen initialization gates.

Subsequent measured histories remain unequal; no tolerance or trace rewriting.
This review alone grants no data acceptance or hidden-state equivalence.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from pxr import Usd, UsdGeom


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prefix(p, count=480):
    arrays={}
    with zipfile.ZipFile(p) as z:
        for name in z.namelist():
            with z.open(name) as f:
                version=np.lib.format.read_magic(f)
                shape,order,dtype=np.lib.format._read_array_header(f,version)
                if dtype.hasobject:raise ValueError('Pickled array disallowed')
                if not np.issubdtype(dtype,np.number):continue
                if order or not shape or shape[0]<count:raise ValueError('Bad initialization array')
                length=count*int(np.prod(shape[1:]))*dtype.itemsize
                data=f.read(length)
                if len(data)!=length:raise ValueError('Truncated actual array')
                arrays[name[:-4]]=np.frombuffer(data,dtype=dtype).reshape((count,)+shape[1:]).copy()
    return arrays


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise ValueError('Fresh review output required')
    a.output.mkdir(parents=True)
    packet=a.root/'handoff/b07_20261108';fix=packet/'reports/v2d_fix_20261111_01'
    bundle=fix/'controls/grab457_wrong_goal_01';runtime=bundle/'runtime'
    sys.path[:0]=[str(runtime/'scripts'),str(runtime)]
    import v2d_laptop_episode as core
    if sha(core.__file__)!='7dabcfef487aa405941601a0bb2d0f41dd68d32c17bfb60a334fbd3ea3e0b10c':raise ValueError('Wrong frozen gate source')
    actual=bundle/'actual_wrong_goal_short_relocation'
    paths={'wrong_goal':actual,'positive':packet/'reports/native457_02/private/positive',
           'idle':packet/'reports/native457_02/private/idle'}
    reports={};records={};states={};episodes={}
    for role,p in paths.items():
        e=read(p/'episode.json');episodes[role]=e
        x=prefix(p/'measured_state.npz');states[role]=x
        geometry=dict(np.load(p/'private_geometry.npz',allow_pickle=False))
        stage=Usd.Stage.Open(str(p/'asset_scene.usdc'))
        expected=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Robot/pelvis'))).T.copy()
        destination=a.output/role;destination.mkdir()
        context=dict(trace=[{k:(v[i].item() if np.ndim(v[i])==0 else v[i])for k,v in x.items()}for i in range(480)],physics_dt=1/240,
            limits=np.asarray(e['joint_limits_rad']),contract=read(p/'frozen_contract.json'),
            provenance=e['provenance'],geometry=geometry,
            environment_filters=e['provenance']['contact_diagnostic_environment_paths'],
            initial_expected_root_pose=expected,out=destination)
        core.initial_placement_gate(context)
        gate=read(destination/'initial_placement_gate.json')
        if not gate['passed']or not all(gate['checks'].values()):raise ValueError('Frozen initial gate failed '+role)
        records[role]=read(p/'initial_backend_probe.private.json')['records']
        reports[role]=dict(episode_sha256=sha(p/'episode.json'),trace_sha256=sha(p/'measured_state.npz'),
            backend_probe_sha256=sha(p/'initial_backend_probe.private.json'),
            frozen_initial_gate_sha256=sha(destination/'initial_placement_gate.json'),
            frozen_initial_gate=gate)
    comparisons={}
    for role in ('positive','idle'):
        stages=[]
        for x,y in zip(records['wrong_goal'][:4],records[role][:4]):
            if x!=y:raise ValueError('Pre-recorded initial inputs differ '+role+'/'+x['label'])
            stages.append(dict(label=x['label'],all_recorded_fields_exact=True))
        if episodes[role]['source_scene_sha256']!=episodes['wrong_goal']['source_scene_sha256']or episodes[role]['dependency_sha256']!=episodes['wrong_goal']['dependency_sha256']:raise ValueError('Configuration differs')
        with (paths[role]/'frozen_contract.json').open('rb')as f:
            if f.read()!=(actual/'frozen_contract.json').read_bytes():raise ValueError('Contract differs')
        for key in ('time_s','root_position_m','root_quaternion_wxyz','root_velocity',
                    'joint_position_rad','joint_velocity_rad_s','commanded_joint_position_rad'):
            if not np.array_equal(states[role][key],states['wrong_goal'][key]):raise ValueError('Robot state history differs '+key)
        differences={k:float(np.max(np.abs(states[role][k]-states['wrong_goal'][k])))
            for k in states[role] if k in states['wrong_goal'] and not np.array_equal(states[role][k],states['wrong_goal'][k])}
        comparisons[role]=dict(pre_recorded_stages=stages,robot_clock_command_history_exact=True,
            subsequent_history_all_exact=not bool(differences),subsequent_field_max_absolute_differences=differences)
    result=dict(schema='b07_v2dfix_grab457_exact_inputs_frozen_initial_gates.v1',
        status='EXACT_MEASURED_PRE_ADVANCE_INPUTS_AND_ORIGINAL_INITIAL_PHYSICAL_GATES_VERIFIED',
        reports=reports,comparisons=comparisons,
        historical_strict_full480_exact_eligibility=False,strict_old_reports_preserved=True,
        numerical_equivalence_tolerance_added=False,
        interpretation='Measured inputs before recorded physics match exactly; subsequent object contact evolution differs and is fully quantified. All three episodes independently satisfy unchanged frozen physical initialization gates. Hidden contact-cache state remains UNKNOWN. No bit-identical simulated history or cause for divergence claimed.',
        independent_final_applicability_review_required=True,READY_added=0,
        SDK_started=False,physics_steps=0,model_calls=0,producer_sha256=sha(__file__))
    (a.output/'review.private.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],roles=3,strict_full480_history_exact=False,
        frozen_initial_gates_all_pass=True,review_sha256=sha(a.output/'review.private.json'),READY_added=0)))


if __name__=='__main__':main()

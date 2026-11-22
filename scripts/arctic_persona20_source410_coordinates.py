"""CPU evidence for original raw-object units and composed source410 state."""
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics
import arctic_persona_pilot as common
import arctic_persona20_source410 as primary


def prove(candidate, out):
    root=primary.RESOURCE
    manifest=json.loads((root/'manifests/arctic.json').read_text())
    row=next(x for x in manifest['samples'] if x['sample_id']=='s02/box_grab_01')
    raw=root/row['files']['articulated_object_motion']
    receipt_path=root/'data/isaac/arctic_authorized_pilot10/s02__box_grab_01/replay_evidence.json'
    receipt=json.loads(receipt_path.read_text());record=receipt['source_files'][0]
    parquet=root/('data/v2d/'+record['path'].split('/data/v2d/',1)[1])
    common.require(common.sha(parquet)==record['sha256']=='c3f3956fb92513c500eb4827bd972cd9b949e0d42f707c22d13042b59918096f','Exact independently delivered source406 reference required')
    source_record=next(x for x in row['provenance']['source_files'] if x.get('local_path')==row['files']['articulated_object_motion'])
    common.require(common.sha(raw)==source_record['sha256'],'Reference raw object changed before read')
    a=np.load(raw,allow_pickle=False)
    columns=['object_root_position','object_root_axis_angle','object_articulation']
    data=pq.ParquetFile(parquet).read(columns=columns,use_threads=False).to_pylist()
    common.require(len(data)==1 and a.ndim==2 and a.shape[1]==7,'Reference source schema differs')
    expected={'object_articulation':a[:,0],'object_root_axis_angle':a[:,1:4],'object_root_position':a[:,4:7]/1000.}
    comparisons={}
    for name,target in expected.items():
        actual=np.asarray(data[0][name]);common.require(actual.shape==target.shape,'Reference clock/shape differs')
        error=float(np.max(np.abs(actual-target)))
        common.require(np.array_equal(actual,target),'Original V2D reference differs from direct raw units/axis mapping')
        comparisons[name]={'shape':list(actual.shape),'maximum_absolute_difference':error,'array_equal':True}
    spec=json.loads((candidate/'g1_candidate.json').read_text());common.require(spec['number']==410,'Exact new410 candidate required')
    p=common.verify(spec['source']['native_binding']['raw_object']);raw410=np.load(p,allow_pickle=False)
    stage=Usd.Stage.Open(str(candidate/spec['scene']));cache=UsdGeom.XformCache()
    bottom=stage.GetPrimAtPath(spec['object_bodies'][0]);transform=np.asarray(cache.GetLocalToWorldTransform(bottom),float).T
    source=primary.object_state(raw410,spec['source']['native_binding']['object_joint_limits_rad'])
    position_error=float(np.max(np.abs(transform[:3,3]-source['object_position'])))
    orientation_error=float(Rotation.from_matrix(transform[:3,:3].T@Rotation.from_rotvec(source['object_axis_angle']).as_matrix()).magnitude())
    hinges=[p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Object')) if p.IsA(UsdPhysics.RevoluteJoint)]
    common.require(len(hinges)==1,'Exactly one composed source hinge required')
    hinge=hinges[0];angle_deg=hinge.GetAttribute('state:angular:physics:position').Get()
    common.require(angle_deg is not None,'Native USD first-state hinge attribute absent')
    angle=float(np.deg2rad(angle_deg));hinge_error=abs(angle-source['object_joint_rad'])
    # Only serialization precision; not a task/physical acceptance criterion.
    common.require(position_error<1e-7 and orientation_error<1e-6 and hinge_error<1e-7,'Composed source object/hinge does not retain primary first state')
    common.require(UsdGeom.GetStageMetersPerUnit(stage)==1. and UsdGeom.GetStageUpAxis(stage)=='Z','Composed native units/up-axis differ')
    proof={'schema':'arctic.persona20.primary410_coordinate_proof/1','status':'PASS_CPU_UNITS_AND_COMPOSED_INITIAL_STATE',
        'source410':common.artifact(p),'independent_other_recording':'s02/box_grab_01','reference_frames':len(a),
        'reference_full_array_equalities':comparisons,'mapping':{'hinge':'raw[:,0] radians','root_rotation':'raw[:,1:4] axis-angle radians','root_position':'raw[:,4:7] millimetres /1000'},
        'float_precision':'Original comparison uses the released float32 array division as in the V2D loader. New primary fixture converts the first row to float64 before /1000; this changes only floating-point serialization, not units/coordinates.',
        'source410_float64_vs_float32_translation_max_m':float(np.max(np.abs(np.asarray(source['object_position'])-(raw410[0,4:7]/1000.)))),
        'composed_object':{'body':str(bottom.GetPath()),'world_transform_column_vectors':transform.tolist(),'position_error_max_m':position_error,'rotation_error_rad':orientation_error},
        'composed_hinge':{'path':str(hinge.GetPath()),'axis':UsdPhysics.RevoluteJoint(hinge).GetAxisAttr().Get(),'initial_position_degrees':angle_deg,'initial_position_rad':angle,'source_position_rad':source['object_joint_rad'],'error_rad':hinge_error,
            'scope':'Actual composed PhysicsJointState angular initial-state attribute; runtime readback remains required before any qualification.'},
        'criteria_changed':False,'simulation_calls':0,'model_calls':0,
        'inputs':[common.artifact(x) for x in [raw,parquet,receipt_path,root/'manifests/arctic.json',candidate/'g1_candidate.json',candidate/spec['scene'],Path(primary.__file__),Path(__file__),common.REPO/'scripts/arctic_pilot10.py']]}
    common.write(out,proof);print(json.dumps({k:v for k,v in proof.items() if k not in ('inputs','composed_object')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();prove(a.candidate.resolve(),a.out.resolve())

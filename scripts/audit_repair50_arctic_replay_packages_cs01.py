"""Independently bind 47 native replay results to source arrays and shared meshes.

This closes only source morphology/object replay gates; physics/task/persona
success and actual Astra inference remain separate, unproven requirements.
"""
from pathlib import Path
import argparse,json,hashlib,numpy as np
from pxr import Usd,UsdGeom,UsdUtils,Sdf
from robotic_grounding.retarget.data_logger import ManoSharpaData

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
root=Path('/home/myid/zl00705/RoboBench_interaction_20261010');base=root/'outputs/repair50_20261019'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plan=json.loads((root/'data/private/arctic47_authorized_20261019/acquisition_plan.json').read_text());expected={x['id']:x for x in plan['samples']}
rows=[];seen=set();geometry={}
for path in sorted((base/'native_replay47_v1').glob('shard_*/report.json')):
    shard=json.loads(path.read_text());assert shard['status']=='PASS_ALL_NATIVE_REPLAY_GATES'
    for entry in shard['samples']:
        n=entry['id'];assert n in expected and n not in seen;seen.add(n)
        assert entry['status']=='PASS_ALL_FRAME_NATIVE_KINEMATIC_REPLAY'
        evidence=Path(entry['evidence']);assert sha(evidence)==entry['evidence_sha256'];native=json.loads(evidence.read_text())
        assert native['number']==n and native['key']=='arctic/'+expected[n]['sample_id']
        assert native['status']=='PASS_ISAAC_RENDER' and native['transform_readback_scope']=='ALL_NATIVE_FRAMES'
        assert native['frames']==native['source_timestamps_updated']==native['transform_readback_frames']
        assert native['max_matrix_error']<1e-6 and len(native['captures'])==3
        for capture in native['captures']:assert sha(evidence.parent/capture['path'])==capture['sha256'] and capture['image_std']>1
        folder=evidence.parents[2];package=folder/'input';card=json.loads((package/'package_report.json').read_text());assert card['id']==n
        audit_path=Path(card['source_audit']);audit=json.loads(audit_path.read_text())
        assert audit['status']=='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK' and audit['id']==n
        assert audit['preservation']['full_frame_count']==native['frames']
        for f in audit['processed_files']:assert sha(Path(f['path']))==f['sha256']
        processed=audit_path.parent.parent/'processed';d=ManoSharpaData.from_parquet(str(processed))
        bundle=next((package/'motion_player/bundles').iterdir());meta=json.loads((bundle/'sample.json').read_text())
        assert meta['mapping_audit_sha256']==sha(audit_path)
        assert meta['sample_id']==expected[n]['sample_id'] and meta['user_id']==expected[n]['user_id']
        inventory=json.loads((bundle/'checksums.json').read_text())['files'];listed=set()
        for item in inventory:
            f=(bundle/item['path']).resolve(strict=True);assert f.is_relative_to(bundle.resolve()) and not f.is_symlink()
            assert f.stat().st_size==item['bytes'] and sha(f)==item['sha256'];listed.add(f)
        assert listed=={f.resolve() for f in bundle.rglob('*') if f.is_file() and f.name!='checksums.json'}
        assert sha(bundle/'motion.npz')==native['motion_sha256'] and sha(bundle/'checksums.json')==native['bundle_checksums_sha256']
        with np.load(bundle/'motion.npz',allow_pickle=False) as z:
            assert np.array_equal(z['target_times_seconds'],np.arange(native['frames'],dtype=np.float64)/float(d.fps))
            for side in ('left','right'):
                known=getattr(d,side+'_robot_frame_names');poses=np.asarray(getattr(d,'robot_'+side+'_frames'))
                indices=[known.index(name) for name in z[side+'_link_names'].tolist()]
                assert np.array_equal(z[side+'_positions_m'],poses[:,indices,:3])
                assert np.array_equal(z[side+'_quaternions_wxyz'],poses[:,indices,3:])
            assert np.array_equal(z['object_positions_m'],np.asarray(d.object_body_position))
            assert np.array_equal(z['object_quaternions_wxyz'],np.asarray(d.object_body_wxyz))
        stage=Usd.Stage.Open(str(bundle/'scene.usdc'));assert not stage.GetCompositionErrors()
        layers,assets,unresolved=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(bundle/'scene.usdc')))
        assert not unresolved and not assets
        assert all(Path(layer.realPath).resolve()==(bundle/'scene.usdc').resolve() for layer in layers if layer.realPath)
        obj=meta['sample_id'].split('/')[1].split('_')[0];mesh_hashes={}
        for part in ('bottom','top'):
            mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/World/object/'+part+'/Geometry'));assert mesh
            payload=b''.join(np.asarray(attr.Get()).tobytes() for attr in [mesh.GetPointsAttr(),mesh.GetFaceVertexCountsAttr(),mesh.GetFaceVertexIndicesAttr()])
            mesh_hashes[part]=hashlib.sha256(payload).hexdigest()
        if obj in geometry:assert geometry[obj]==mesh_hashes,'Same object class has inconsistent mesh topology or dimensions'
        else:geometry[obj]=mesh_hashes
        rows.append({'id':n,'sample_id':meta['sample_id'],'user_id':meta['user_id'],'evidence_link':expected[n]['evidence_link'],
                     'owner':'current Codex task 01a0f426-f5da-7f01-95c0-3c322cbe6f02',
                     'status':'PASS_ORIGINAL_FRAME_MORPHOLOGY_OBJECT_PACKAGE_AND_NATIVE_REPLAY','frames':native['frames'],
                     'source_parameters_preserved':True,'all_frame_native_readback':True,'same_class_meshes_identical':True,
                     'native_evidence':str(evidence),'native_evidence_sha256':sha(evidence),
                     'source_mapping_audit':str(audit_path),'source_mapping_audit_sha256':sha(audit_path),
                     'native_timing_basis':'Original ordered frames / official nominal 30 Hz; no observed capture timestamps supplied',
                     'replay_input':str(package),'private_only':True,'physical_task_success':'NOT_VALIDATED',
                     'source_persona_success':'NOT_VALIDATED','astra_validation':'NOT_RUN'})
assert seen==set(expected)==set(range(454,501))
report={'status':'PASS_ALL_47_ORIGINAL_FRAME_PACKAGES_AND_NATIVE_REPLAYS','samples':sorted(rows,key=lambda x:x['id']),
        'count':len(rows),'geometry_by_object_class':geometry,'physical_task_success_count':0,'astra_trials':0,
        'scope':'REPLAY_AND_MAPPING_ONLY_NOT_END_TO_END_TASK_ACCEPTANCE','original_source_trajectory_or_timestamps_modified':False}
a.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('samples','geometry_by_object_class')}))

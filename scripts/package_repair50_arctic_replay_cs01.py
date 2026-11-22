"""Private original-frame Sharpa/object diagnostic replay for Isaac 5/6.

Embedded official mesh geometry; independently audited source poses. This USD
is a kinematic review artifact, not the separate dynamic manipulation scene.
"""
from pathlib import Path
import argparse,json,hashlib,shutil,xml.etree.ElementTree as ET
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdLux,UsdPhysics,Gf
from robotic_grounding.retarget.data_logger import ManoSharpaData

p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True);p.add_argument('--processed',type=Path,required=True)
p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
r=Path('/home/myid/zl00705/RoboBench_interaction_20261010');licensed=r/'data/private/arctic47_authorized_20261019'
audit=json.loads(a.audit.read_text());assert audit['id']==a.number and audit['status']=='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK'
for f in audit['processed_files']:assert hashlib.sha256(Path(f['path']).read_bytes()).hexdigest()==f['sha256']
d=ManoSharpaData.from_parquet(str(a.processed));assert d.sequence_id=='dataset_'+audit['sample_id'].replace('/','_')
assets=r/'work/v2d_runtime_8c778f9/robotic_grounding/source/robotic_grounding/robotic_grounding/assets'
a.output.mkdir(parents=True,exist_ok=False);bundle=a.output/'motion_player/bundles'/f'arctic_source_{a.number}'
bundle.mkdir(parents=True);stage=Usd.Stage.CreateNew(str(bundle/'scene.usdc'))
UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
stage.SetTimeCodesPerSecond(float(d.fps));stage.SetFramesPerSecond(float(d.fps))
n=len(d.mano_left_trans);stage.SetStartTimeCode(0);stage.SetEndTimeCode(n-1)
stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,'/World').GetPrim())
arrays={'target_times_seconds':np.arange(n,dtype=np.float64)/d.fps};paths={};mesh_sources=[]
def origin(node):
    m=np.eye(4)
    if node is not None:
        m[:3,3]=[float(x) for x in node.get('xyz','0 0 0').split()]
        m[:3,:3]=Rotation.from_euler('xyz',[float(x) for x in node.get('rpy','0 0 0').split()]).as_matrix()
    return m
def mesh(path,file,local,color,scale=None,collision=False):
    model=trimesh.load(file,force='mesh',process=False);v=np.asarray(model.vertices)*(np.ones(3) if scale is None else scale)
    v=v@local[:3,:3].T+local[:3,3];g=UsdGeom.Mesh.Define(stage,path)
    g.CreatePointsAttr([Gf.Vec3f(*map(float,x)) for x in v]);g.CreateFaceVertexCountsAttr([3]*len(model.faces))
    g.CreateFaceVertexIndicesAttr(np.asarray(model.faces).reshape(-1).tolist());g.CreateSubdivisionSchemeAttr('none')
    g.CreateDisplayColorAttr([Gf.Vec3f(*color)]);g.CreateDoubleSidedAttr(True)
    if collision:
        UsdPhysics.CollisionAPI.Apply(g.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
        UsdGeom.Imageable(g).CreatePurposeAttr('guide')
    mesh_sources.append({'source':str(file),'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'usd_path':path,'collision':collision})
def animate(actor,names,poses):
    assert poses.shape==(n,len(names),7)
    arrays[actor+'_link_names']=np.array(names);arrays[actor+'_positions_m']=poses[...,:3]
    arrays[actor+'_quaternions_wxyz']=poses[...,3:];paths[actor]={}
    matrices=np.broadcast_to(np.eye(4),(n,len(names),4,4)).copy()
    matrices[...,:3,3]=poses[...,:3]
    matrices[...,:3,:3]=Rotation.from_quat(poses[...,3:][...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(n,len(names),3,3)
    for j,name in enumerate(names):
        path=f'/World/{actor}/{name}';xf=UsdGeom.Xform.Define(stage,path);op=xf.AddTransformOp();paths[actor][name]=path
        for k in range(n):op.Set(Gf.Matrix4d(matrices[k,j].T.tolist()),Usd.TimeCode(k))
for side in ('left','right'):
    tree=ET.parse(assets/f'urdfs/sharpawave/{side}_sharpa_wave.urdf').getroot()
    known=getattr(d,side+'_robot_frame_names');saved=np.asarray(getattr(d,'robot_'+side+'_frames'))
    names=[node.get('name') for node in tree.findall('link') if node.get('name') in known]
    animate(side,names,saved[:,[known.index(name) for name in names]])
    parent={j.find('child').get('link'):(j.find('parent').get('link'),j.get('type'),origin(j.find('origin'))) for j in tree.findall('joint')}
    for node in tree.findall('link'):
        name=node.get('name');owner=name;offset=np.eye(4)
        while owner not in names:
            ancestor,kind,m=parent[owner];assert kind=='fixed';offset=m@offset;owner=ancestor
        for kind in ('visual','collision'):
            for i,item in enumerate(node.findall(kind)):
                entry=item.find('geometry/mesh');assert entry is not None,'Unexpected non-mesh robot geometry'
                suffix=entry.get('filename').replace('\\','/').split('meshes/',1)[1];file=assets/'meshes'/suffix
                assert file.is_file();scale=np.array([float(x) for x in entry.get('scale','1 1 1').split()])
                mesh(paths[side][owner]+f'/{name}_{kind}_{i}',file,offset@origin(item.find('origin')),
                     (.55,.6,.7),scale,kind=='collision')
object_names=list(d.object_body_names)
object_poses=np.concatenate([np.asarray(d.object_body_position),np.asarray(d.object_body_wxyz)],axis=-1)
animate('object',object_names,object_poses)
for name in object_names:
    file=licensed/f'human_motion_data/meta/object_vtemplates/{d.object_name}/{name}.obj'
    mesh(paths['object'][name]+'/Geometry',file,np.eye(4),(.3,.5,.7),np.full(3,.001))
    g=stage.GetPrimAtPath(paths['object'][name]+'/Geometry');UsdPhysics.CollisionAPI.Apply(g).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(g).CreateApproximationAttr('convexDecomposition')
light=UsdLux.DomeLight.Define(stage,'/World/Light');light.CreateIntensityAttr(1200)
points=np.concatenate([arrays[x+'_positions_m'].reshape(-1,3) for x in paths]);center=np.median(points,axis=0)
eye=center+np.array([1.1,-1.5,.9]);camera=UsdGeom.Camera.Define(stage,'/World/Camera');camera.CreateFocalLengthAttr(25)
camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,center)),Gf.Vec3d(0,0,1)).GetInverse())
stage.GetRootLayer().Save();assert not stage.GetCompositionErrors()
np.savez_compressed(bundle/'motion.npz',**arrays)
meta={'dataset':'arctic','sample_id':audit['sample_id'],'user_id':audit['sample_id'].split('/')[0],
      'frames':n,'fps':float(d.fps),'actors':list(paths),'actor_prim_paths':paths,'motion':'motion.npz','animated_scene':'scene.usdc',
      'source_timing':'Original ordered frames; official nominal 30 Hz; no observed capture timestamps supplied',
      'scope':'KINEMATIC_SOURCE_MORPHOLOGY_AND_OBJECT_REVIEW_ONLY','physics_evaluated':False,'task_success':'NOT_VALIDATED',
      'mapping_audit_sha256':hashlib.sha256(a.audit.read_bytes()).hexdigest(),'mesh_sources':mesh_sources}
(bundle/'sample.json').write_text(json.dumps(meta,indent=2))
checks=[{'path':f.name,'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in bundle.iterdir() if f.is_file()]
(bundle/'checksums.json').write_text(json.dumps({'files':checks},indent=2))
catalog={'samples':[{'number':a.number,'key':'arctic/'+audit['sample_id'],'dataset':'arctic','sample_id':audit['sample_id'],
    'user_id':meta['user_id'],'playback':{'kind':'standalone','bundle':bundle.name,'metadata':'sample.json'}}]}
(a.output/'motion_player/index.json').write_text(json.dumps(catalog,indent=2));(a.output/'scripts').mkdir()
shutil.copy2(r/'scripts/standalone_motion_reader.py',a.output/'scripts/standalone_motion_reader.py')
(a.output/'package_report.json').write_text(json.dumps({'id':a.number,'frames':n,'actors':list(paths),'mesh_count':len(mesh_sources),
    'scope':meta['scope'],'native_replay':'NOT_RUN','physical_success':'NOT_VALIDATED','source_audit':str(a.audit)},indent=2))
print('PACKAGED',a.number,n,len(mesh_sources),flush=True)

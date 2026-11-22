"""Read-only independent robot self-geometry audit of actual measured poses.

FCL tests convex reference collision meshes, not hidden PhysX cooked hulls.
Respect rigid-owner, disabled-adjacent-joint and USD filtered-pair exclusions.
Explicit time samples are diagnostic only; they do not certify a whole trace.
No physics, policy, trajectory adjustment or source-file write is performed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def candidate_pairs(bounds,transforms,allowed):
    """Conservative world AABBs; joint-filtered pairs never enter narrow phase."""
    bounds=np.asarray(bounds,float);transforms=np.asarray(transforms,float);allowed=np.asarray(allowed,bool)
    n=len(bounds)
    if bounds.shape!=(n,2,3) or transforms.shape!=(n,4,4) or allowed.shape!=(n,n) or not np.isfinite(bounds).all() or not np.isfinite(transforms).all():
        raise ValueError('Invalid reference bounds or transforms')
    if (bounds[:,1]<bounds[:,0]).any():raise ValueError('Reversed reference bounds')
    middle=bounds.mean(1);half=(bounds[:,1]-bounds[:,0])/2
    center=np.einsum('nij,nj->ni',transforms[:,:3,:3],middle)+transforms[:,:3,3]
    extent=np.einsum('nij,nj->ni',abs(transforms[:,:3,:3]),half)
    low,high=center-extent,center+extent
    overlap=np.all(low[:,None,:]<=high[None,:,:]+1e-6,axis=-1)&np.all(high[:,None,:]>=low[None,:,:]-1e-6,axis=-1)
    return list(zip(*np.nonzero(np.triu(overlap&allowed,1))))


def load_cooked_recipe(directory, *, scene_sha256, episode_sha256, trace_sha256,collision_scope_name='robot',stationary_kinematic_supports=()):
    """A same-SDK recook is separately bound; never silently fall back."""
    directory=Path(directory);report_path=directory/'report.json'
    report=json.loads(report_path.read_text());data=directory/'cooked_vertices.private.npz'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if (report.get('status')!='COOKED_RECIPE_AUDIT_COMPLETE' or report.get('all_robot_meshes_cooked') is not True
        or report.get('unsupported') or report.get('missing_cooked') or report.get('physics_steps')!=0
        or report.get('scene_sha256')!=scene_sha256 or report.get('episode_sha256')!=episode_sha256
        or report.get('trace_sha256')!=trace_sha256 or sha(data)!=report.get('private_vertices_sha256')
        or report.get('collision_scope','robot')!=collision_scope_name
        or (collision_scope_name=='world' and report.get('all_scoped_meshes_cooked') is not True)):
        raise ValueError('Incomplete or unbound cooked recipe; no reference fallback')
    rows=report['shapes'];mapping={r['path']:r for r in rows}
    if len(mapping)!=len(rows):raise ValueError('Duplicate cooked collision paths')
    with np.load(data,allow_pickle=False) as z:arrays={key:z[key] for key in z.files}
    return mapping,arrays,{'report_sha256':sha(report_path),'private_vertices_sha256':sha(data),
        'extractor_sha256':report['exporter_sha256'],'scope':'Same-SDK recook of executed USD; historical live cache not recovered'}


def audit(root,times=None,query_mode='manager',cooked_directory=None,*,collision_scope_name='robot',stationary_kinematic_supports=()):
    import time
    audit_started=time.perf_counter()
    from pxr import Usd,UsdGeom,UsdPhysics
    try:from .export_v2d_cooked_collision import collision_scope
    except ImportError:from export_v2d_cooked_collision import collision_scope
    import trimesh
    from trimesh.collision import CollisionManager,mesh_to_convex
    from scipy.spatial import ConvexHull
    import fcl
    import importlib.metadata
    root=Path(root).resolve(strict=True);metadata=root/'episode.json';d=json.loads(metadata.read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(root/'measured_state.npz')!=d['trace_sha256'] or sha(root/'asset_scene.usdc')!=d['asset_scene_sha256']:
        raise ValueError('Unbound measured geometry/trace')
    cooked=None;cooked_arrays={};cooked_evidence=None
    if cooked_directory is not None:
        cooked,cooked_arrays,cooked_evidence=load_cooked_recipe(cooked_directory,scene_sha256=d['asset_scene_sha256'],
            episode_sha256=sha(metadata),trace_sha256=d['trace_sha256'],collision_scope_name=collision_scope_name)
    if collision_scope_name=='world' and cooked is None:raise ValueError('World geometry requires an explicit complete same-SDK cook')
    # NpzFile is lazy: indexing it inside every collider/frame iteration
    # decompresses the entire array repeatedly. Materialize telemetry once.
    with np.load(root/'measured_state.npz',allow_pickle=False) as z:
        clock=z['time_s'];paths=z['body_paths'].tolist()
        body_positions=z['body_position_m'];body_quaternions=z['body_quaternion_wxyz']
    if (body_positions.shape!=(len(clock),len(paths),3) or body_quaternions.shape!=(len(clock),len(paths),4)
        or not np.isfinite(body_positions).all() or not np.isfinite(body_quaternions).all()
        or len(clock)<2 or not np.isfinite(clock).all() or (np.diff(clock)<=0).any()
        or np.max(abs(np.linalg.norm(body_quaternions,axis=-1)-1))>.001):raise ValueError('Incomplete measured body geometry')
    body_rotations=Rotation.from_quat(body_quaternions[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(clock),len(paths),3,3)
    class ConvexReferenceManager(CollisionManager):
        def _get_fcl_obj(self,mesh):return mesh.metadata.get('fcl_primitive') or mesh_to_convex(mesh)
    # Verify the actual query pipeline before interpreting an empty contact set.
    # One analytic box and one convex mesh must overlap by exactly 0.1 m,
    # then separate after a known translation. These are library checks only.
    sanity=ConvexReferenceManager();analytic=trimesh.creation.box(extents=[.2,.2,.2])
    analytic.metadata['fcl_primitive']=fcl.Box(.2,.2,.2)
    sanity.add_object('analytic',analytic)
    transform=np.eye(4);transform[0,3]=.1
    sanity.add_object('convex',trimesh.creation.box(extents=[.2,.2,.2]),transform)
    hit,known= sanity.in_collision_internal(return_data=True)
    known_depth=max([float(x.depth) for x in known] or [0.])
    if not hit or abs(known_depth-.1)>1e-6:raise ValueError('Reference geometry overlap sanity check failed')
    direct=fcl.CollisionResult();request=fcl.CollisionRequest(num_max_contacts=100000,enable_contact=True)
    fcl.collide(sanity._objs['analytic']['obj'],sanity._objs['convex']['obj'],request,direct)
    if not direct.contacts or abs(max(float(x.penetration_depth) for x in direct.contacts)-.1)>1e-6:raise ValueError('Filtered pair narrow-phase sanity check failed')
    transform[0,3]=.3;sanity.set_transform('convex',transform)
    if sanity.in_collision_internal():raise ValueError('Reference geometry separation sanity check failed')
    stage=Usd.Stage.Open(str(root/'asset_scene.usdc'));cache=UsdGeom.XformCache();manager=ConvexReferenceManager()
    shapes={};unsupported=[];adjacent=set();filtered=[]
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            j=UsdPhysics.Joint(prim);a=j.GetBody0Rel().GetTargets();b=j.GetBody1Rel().GetTargets()
            if a and b and not j.GetCollisionEnabledAttr().Get():adjacent.add(frozenset([str(a[0]),str(b[0])]))
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            filtered.extend((str(prim.GetPath()),str(q)) for q in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets())
    stationary_supports = set(stationary_kinematic_supports)
    unmeasured_supports = []
    def body_index(owner):
        body = str(owner.GetPath())
        if not owner.HasAPI(UsdPhysics.RigidBodyAPI):return None
        if body in paths:return paths.index(body)
        if body not in stationary_supports or not body.startswith('/World/Supports/'):
            raise ValueError('Unmeasured dynamic owner requires telemetry: '+body)
        api = UsdPhysics.RigidBodyAPI(owner)
        if api.GetKinematicEnabledAttr().Get() is not True:
            raise ValueError('Explicit stationary support must be kinematic: '+body)
        parent = owner
        while parent and not parent.IsPseudoRoot():
            if any(op.GetAttr().GetTimeSamples() for op in UsdGeom.Xformable(parent).GetOrderedXformOps()):
                raise ValueError('Animated support cannot use authored static transform: '+body)
            parent = parent.GetParent()
        if body not in unmeasured_supports:unmeasured_supports.append(body)
        return None
    static_poses={}
    for prim,owner in collision_scope(stage,collision_scope_name):
        body=str(owner.GetPath());index=body_index(owner)
        if index is None:
            static_pose=np.asarray(cache.GetLocalToWorldTransform(owner)).T.copy()
            if not np.allclose(static_pose[:3,:3].T@static_pose[:3,:3],np.eye(3),atol=1e-7) or np.linalg.det(static_pose[:3,:3])<=0:raise ValueError('Static world frame must be rigid')
            static_poses[body]=static_pose
        m=np.asarray(cache.ComputeRelativeTransform(prim,owner)[0]);local_pose=np.eye(4);name=str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh):
            pose=m.T.copy();scale=np.linalg.norm(pose[:3,:3],axis=0);rotation=pose[:3,:3]/scale
            if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6):raise ValueError('Sheared reference primitive')
            if np.linalg.det(rotation)<0:rotation[:,0]*=-1
            local_pose[:3,:3]=rotation;local_pose[:3,3]=pose[:3,3]
            if prim.IsA(UsdGeom.Cube):
                size=float(UsdGeom.Cube(prim).GetSizeAttr().Get())*scale;primitive=fcl.Box(*size);half=size/2
            elif prim.IsA(UsdGeom.Sphere) and np.allclose(scale,scale[0]):
                radius=float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())*scale[0];primitive=fcl.Sphere(radius);half=np.full(3,radius)
            elif prim.IsA(UsdGeom.Cylinder):
                cylinder=UsdGeom.Cylinder(prim);axis='XYZ'.index(cylinder.GetAxisAttr().Get());radial=[i for i in range(3) if i!=axis]
                if not np.allclose(scale[radial],scale[radial[0]]):raise ValueError('Elliptical reference cylinder')
                radius=float(cylinder.GetRadiusAttr().Get())*scale[radial[0]];height=float(cylinder.GetHeightAttr().Get())*scale[axis]
                primitive=fcl.Cylinder(radius,height);half=np.array([radius,radius,height/2])
                align=Rotation.from_rotvec([0,np.pi/2,0] if axis==0 else [-np.pi/2,0,0] if axis==1 else [0,0,0]).as_matrix()
                local_pose[:3,:3]=rotation@align
            else:unsupported.append(name);continue
            holder=trimesh.creation.box();holder.metadata['fcl_primitive']=primitive
            manager.add_object(name,holder);shapes[name]={'body':body,'index':index,'local_pose':local_pose,'bounds':np.array([-half,half])};continue
        approximation=UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        if approximation!='convexHull':unsupported.append(name+':'+str(approximation));continue
        vertices=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        if cooked is not None:
            row=cooked.get(name)
            if (not row or row['owner']!=body or row.get('status')!='SAME_SDK_COOKED_RECIPE_READ'
                or row.get('cooked_components')!=1):raise ValueError('Missing or compound cooked hull for '+name)
            prefix=row['private_array_prefix']
            if not np.array_equal(cooked_arrays[prefix+'_source_to_body'],m):raise ValueError('Cooked shape rigid-owner transform differs')
            vertices=cooked_arrays[prefix+'_cooked_0']
            if vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<4 or not np.isfinite(vertices).all():raise ValueError('Invalid cooked hull')
        points=vertices@m[:3,:3]+m[3,:3]
        hull=ConvexHull(points);selected=points[hull.vertices];mapping=np.full(len(points),-1,int);mapping[hull.vertices]=np.arange(len(selected))
        faces=mapping[hull.simplices].copy();normals=np.cross(selected[faces[:,1]]-selected[faces[:,0]],selected[faces[:,2]]-selected[faces[:,0]])
        flip=(normals*hull.equations[:,:3]).sum(1)<0;faces[flip]=faces[flip][:,[0,2,1]]
        # Keep QHull's closed topology. Automatic mesh cleanup can remove tiny
        # coplanar facets and leave holes in these reference collision solids.
        convex=trimesh.Trimesh(selected,faces,process=False);name=str(prim.GetPath())
        if not convex.is_watertight or not convex.is_winding_consistent or convex.volume<=0:
            raise ValueError('Invalid closed reference hull: '+name)
        manager.add_object(name,convex);shapes[name]={'body':body,'index':index,'local_pose':local_pose,'bounds':np.array([selected.min(0),selected.max(0)])}
    groups=[str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.CollisionGroup)]
    if cooked is not None and set(shapes)!=set(cooked):raise ValueError('Cooked/reference collision path sets differ')
    def within(path,scope):return path==scope or path.startswith(scope+'/')
    def excluded(a,b):
        aa,bb=shapes[a]['body'],shapes[b]['body']
        if shapes[a]['index'] is None and shapes[b]['index'] is None:return True
        if aa==bb or frozenset([aa,bb]) in adjacent:return True
        for owner,target in filtered:
            if (within(a,owner) and within(b,target)) or (within(b,owner) and within(a,target)):return True
        return False
    if query_mode not in ('manager','filtered'):raise ValueError('Unknown geometry query mode')
    names=list(shapes);bounds=np.asarray([shapes[n]['bounds'] for n in names]);allowed=np.array([[not excluded(a,b) for b in names] for a in names])
    indices=range(len(clock)) if times is None else sorted(set(int(np.abs(clock-t).argmin()) for t in times))
    maximum={};count=0;max_contacts=0;narrow_queries=0
    for frame in indices:
        transforms=[]
        for name,s in shapes.items():
            j=s['index']
            if j is None:m=static_poses[s['body']]
            else:
                m=np.eye(4);m[:3,:3]=body_rotations[frame,j];m[:3,3]=body_positions[frame,j]
            transform=m@s['local_pose'];manager.set_transform(name,transform);transforms.append(transform)
        if query_mode=='manager':
            _,raw=manager.in_collision_internal(return_data=True);contacts=[(*sorted(c.names),float(c.depth)) for c in raw]
        else:
            contacts=[]
            for i,j in candidate_pairs(bounds,transforms,allowed):
                a,b=names[i],names[j];result=fcl.CollisionResult()
                fcl.collide(manager._objs[a]['obj'],manager._objs[b]['obj'],request,result);narrow_queries+=1
                if len(result.contacts)>=100000:raise ValueError('FCL pair contact capacity reached')
                contacts.extend((a,b,float(c.penetration_depth)) for c in result.contacts)
        max_contacts=max(max_contacts,len(contacts))
        if len(contacts)>=100000:raise ValueError('FCL contact capacity reached')
        for a,b,depth in contacts:
            a,b=sorted((a,b))
            if excluded(a,b):continue
            if not np.isfinite(depth):raise ValueError('Nonfinite reference collision depth')
            key=(a,b)
            if key not in maximum or depth>maximum[key]['penetration_m']:
                maximum[key]={'colliders':[a,b],'bodies':[shapes[a]['body'],shapes[b]['body']],
                              'penetration_m':depth,'time_s':float(clock[frame]),'frame_index':int(frame)}
        count+=1
    tolerance=float(json.loads((root/'frozen_contract.json').read_text())['loaded_penetration_m'])
    collisions=sorted(maximum.values(),key=lambda r:-r['penetration_m']);bad=[r for r in collisions if r['penetration_m']>tolerance]
    result={'schema':'b07_robot_self_reference_geometry.v2','id':d['id'],'scope':'ALL_RECORDED_FRAMES' if times is None else 'EXPLICIT_DIAGNOSTIC_FRAMES',
            'stationary_kinematic_supports_using_authored_pose':unmeasured_supports,'stationary_support_pose_evidence':'AUTHORED_UNANIMATED_KINEMATIC_ASSUMPTION_NOT_MEASURED_RUNTIME_POSES','query_mode':query_mode,'narrow_phase_pair_queries':narrow_queries,'auditor_sha256':sha(Path(__file__)),
            'telemetry_loading':'Each measured pose array loaded once; no resampling or dropped frames',
            'audit_elapsed_seconds':time.perf_counter()-audit_started,
            'frame_count':count,'trace_frame_count':len(clock),'reference_collider_count':len(shapes),'unsupported_colliders':unsupported,
            'unmodeled_collision_groups':groups,'excluded_adjacent_pairs':len(adjacent),'explicit_filtered_pairs':len(filtered),
            'maximum_contacts_per_frame':max_contacts,'reference_penetration_tolerance_m':tolerance,
            'pairs_above_tolerance':bad,'observed_pairs':collisions,'requested_times_s':times,
            'trace_sha256':sha(root/'measured_state.npz'),'scene_sha256':sha(root/'asset_scene.usdc'),
            'trimesh_version':importlib.metadata.version('trimesh'),'python_fcl_version':importlib.metadata.version('python-fcl'),
            'library_sanity':{'known_overlap_m':known_depth,'separation_check':True,'scope':'Library-only known geometry; not task physical controls'},
            'physical_quality_acceptance':False,'limitations':['Reference convex meshes, not PhysX cooked geometry','Self geometry only; environment and actuator audits remain separate'],
            'new_physics_steps':0,'new_model_calls':0}
    if cooked_evidence is not None:
        result.update(schema='b07_robot_self_cooked_recipe_geometry.v1',collision_representation='same_sdk_cooked_recipe',cooked_recipe=cooked_evidence,
            limitations=['Same-SDK recook from executed USD; historical live cache not recovered','Self geometry only; environment and actuator audits remain separate'])
    result['collision_scope']=collision_scope_name
    if collision_scope_name=='world':
        result.update(schema='b07_world_cooked_recipe_geometry.v1',
            limitations=['Same-SDK recook from executed USD;historical live cache not recovered','All enabled robot/object/environment geometric overlap,including valid contacts;not isolated actuator effort or task/persona acceptance'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--times',nargs='+',type=float);p.add_argument('--query-mode',choices=('manager','filtered'),default='manager')
    p.add_argument('--cooked-directory',type=Path,help='Explicit bound SDK recipe export; invalid/missing data fail without reference fallback')
    p.add_argument('--scope',choices=('robot','world'),default='robot',help='Explicit complete world geometry requires matching world SDK cook;default robot-only audit preserved')
    p.add_argument('--stationary-kinematic-support',action='append',default=[],help='Explicit unmeasured support assumption;requires kinematic and no authored transform animation;never a dynamic fallback')
    a=p.parse_args();r=audit(a.input,a.times,a.query_mode,a.cooked_directory,collision_scope_name=a.scope,stationary_kinematic_supports=a.stationary_kinematic_support)
    with a.output.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps({k:r[k] for k in ('id','scope','frame_count','reference_collider_count','pairs_above_tolerance','unsupported_colliders')}))

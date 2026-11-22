"""Authored stationary support, conservative all-frame hand clearance audit.

ARCTIC starts with hands away from some objects. A missing table lets an object
fall before the source reaches it. This fits support geometry, not source poses.
"""
from pathlib import Path
import argparse,json,hashlib,numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from pxr import Usd,UsdGeom,UsdPhysics
from audit_initial_prop_overlaps import solid_points

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--scene-calibration',type=Path)
p.add_argument('--exact-convex-clearance',action='store_true',help='Refine broad-phase AABB overlaps using convex half-space feasibility, retaining the 1 mm support margin')
p.add_argument('--edge-counter-search',action='store_true',help='Try larger counters with the original object COM near an edge; source/object motion unchanged')
p.add_argument('--fixed-top-height-m',type=float,help='Audit an additional authored workbench; does not claim initial object support')
p.add_argument('--fixed-width-m',type=float)
p.add_argument('--fixed-depth-m',type=float)
p.add_argument('--perimeter-rail-height-m',type=float,default=0.,help='Authored removable lower-workbench safety rim; all four rails included in clearance audit')
a=p.parse_args()
assert all(v is None for v in [a.fixed_top_height_m,a.fixed_width_m,a.fixed_depth_m]) or all(v is not None for v in [a.fixed_top_height_m,a.fixed_width_m,a.fixed_depth_m])
if a.fixed_top_height_m is not None:
    assert .3<=a.fixed_top_height_m<=1.2 and .1<=a.fixed_width_m<=1.5 and .1<=a.fixed_depth_m<=1.5
    assert not a.edge_counter_search
assert 0<=a.perimeter_rail_height_m<=.08
assert not a.perimeter_rail_height_m or a.fixed_top_height_m is not None
bundle=next((a.input/'motion_player/bundles').iterdir());meta=json.loads((bundle/'sample.json').read_text())
with np.load(bundle/'motion.npz',allow_pickle=False) as z:source={k:z[k].copy() for k in z.files}
stage=Usd.Stage.Open(str(bundle/'scene.usdc'));cache=UsdGeom.XformCache(Usd.TimeCode(0));bounds=[];geometry=[];convex_tests=0
for side in ('left','right'):
    names=source[side+'_link_names'].tolist();q=source[side+'_quaternions_wxyz']
    rotations=Rotation.from_quat(q[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*q.shape[:2],3,3)
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/'+side)):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        owner=next((name for name,path in meta['actor_prim_paths'][side].items() if str(prim.GetPath()).startswith(path+'/')),None)
        assert owner;index=names.index(owner);world=solid_points(prim,cache)
        origin=source[side+'_positions_m'][:,index];rot=rotations[:,index]
        local=(world-origin[0])@rot[0];lo,hi=local.min(0),local.max(0)
        corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        animated=np.einsum('tij,vj->tvi',rot,corners)+origin[:,None,:]
        bounds.append((str(prim.GetPath()),animated.min(1),animated.max(1)))
        if a.exact_convex_clearance:
            geometry.append((ConvexHull(local).equations,rot,origin))
bottom=solid_points(stage.GetPrimAtPath('/World/object/bottom/Geometry'),cache)
object_scene_offset=np.zeros(3)
if a.scene_calibration:
    calibration=json.loads(a.scene_calibration.read_text());assert calibration['status']=='SOURCE_CONTACT_CALIBRATION_CANDIDATE'
    assert calibration['input_motion_sha256']==hashlib.sha256((bundle/'motion.npz').read_bytes()).hexdigest()
    object_scene_offset=np.array(calibration['scene_offset_m']);bottom+=object_scene_offset
center=(bottom.min(0)+bottom.max(0))/2;top=float(bottom[:,2].min())-.0002
support_center=center[:2].copy();com_provenance=None
if a.edge_counter_search:
    import xml.etree.ElementTree as ET
    root=Path(__file__).resolve().parents[1];kind=meta['sample_id'].split('/')[1].split('_')[0]
    author=root/f'data/private/arctic47_authorized_20261019/object_articulations/{kind}.urdf'
    tree=ET.parse(author).getroot();xyz=np.fromstring(next(link for link in tree.findall('link') if link.get('name')=='bottom').find('inertial/origin').get('xyz'),sep=' ')
    body=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/object/bottom'))).T
    com=body[:3,:3]@xyz+body[:3,3]+object_scene_offset;support_center=com[:2]
    com_provenance=dict(author_urdf_sha256=hashlib.sha256(author.read_bytes()).hexdigest(),initial_source_COM_world_m=com.tolist(),minimum_edge_inset_m=.025)
records=[]
sizes=[(.45,.35),(.32,.24),(.24,.18),(.20,.14),(.16,.12),(.12,.10),(.10,.08),(.08,.06),(.06,.06)]
if a.fixed_top_height_m is not None:
    top=a.fixed_top_height_m;sizes=[(a.fixed_width_m,a.fixed_depth_m)]
if a.edge_counter_search:sizes=[(.60,.45),(.45,.60),(.60,.60)]+sizes
for width,depth in sizes:
    offsets=[(0,0),(.025,0),(-.025,0),(0,.025),(0,-.025)]
    if a.fixed_top_height_m is not None:offsets=[(0,0)]
    if a.edge_counter_search:
        offsets += [(sign*(width/2-.025),0) for sign in [-1,1]]+[(0,sign*(depth/2-.025)) for sign in [-1,1]]
    for dx,dy in offsets:
        xy=support_center+[dx,dy];hits=[]
        pieces=[(np.r_[xy-[width/2,depth/2],top-.02],np.r_[xy+[width/2,depth/2],top]),
                (np.r_[xy-.02,0.],np.r_[xy+.02,top-.02]),
                (np.r_[xy-[.13,.12],0.],np.r_[xy+[.13,.12],.024])]
        if a.perimeter_rail_height_m:
            rail=a.perimeter_rail_height_m;thick=.01
            for sign in [-1,1]:
                cx=xy[0]+sign*(width-thick)/2
                pieces.append((np.array([cx-thick/2,xy[1]-depth/2,top]),np.array([cx+thick/2,xy[1]+depth/2,top+rail])))
                cy=xy[1]+sign*(depth-thick)/2
                pieces.append((np.array([xy[0]-width/2,cy-thick/2,top]),np.array([xy[0]+width/2,cy+thick/2,top+rail])))
        for shape_index,(path,lo,hi) in enumerate(bounds):
            for k,(pl,ph) in enumerate(pieces):
                intersects=(np.minimum(hi,ph+.001)-np.maximum(lo,pl-.001)>0).all(axis=-1)
                if a.exact_convex_clearance and intersects.any():
                    equations,rot,origin=geometry[shape_index]
                    for frame in np.flatnonzero(intersects):
                        normal=equations[:,:3]@rot[frame].T
                        plane_offset=equations[:,3]-normal@origin[frame]
                        # The complete hand convex hull against a support box
                        # expanded by 1 mm; an infeasible LP proves separation.
                        result=linprog(np.zeros(3),A_ub=normal,b_ub=-plane_offset,
                            bounds=list(zip(pl-.001,ph+.001)),method='highs')
                        convex_tests+=1
                        if result.status==2:intersects[frame]=False
                        elif result.status!=0:raise RuntimeError('Indeterminate convex support clearance: '+result.message)
                if intersects.any():hits.append({'path':path,'piece':k,'frames':int(intersects.sum()),'first':int(np.flatnonzero(intersects)[0])})
        records.append({'width_m':width,'depth_m':depth,'center_xy_m':xy.tolist(),'top_height_m':top,
                        'thickness_m':.02,'pedestal_width_m':.04,'perimeter_rail_height_m':a.perimeter_rail_height_m,
                        'perimeter_rail_thickness_m':.01 if a.perimeter_rail_height_m else 0.,
                        'conservative_hand_overlap_frames':sum(h['frames'] for h in hits),'hits':hits})
clear=[c for c in records if not c['hits']]
assert object_scene_offset.shape==(3,) and np.isfinite(object_scene_offset).all()
report={'status':'CLEAR_ALL_FRAME_SUPPORT_CANDIDATE' if clear else 'NO_CLEAR_SUPPORT_IN_BOUNDED_SEARCH',
        'source_geometry_sha256':hashlib.sha256((bundle/'motion.npz').read_bytes()).hexdigest(),
        'source_motion_changed':False,'support_initial_object_min_z_m':float(bottom[:,2].min()),
        'object_scene_offset_m':object_scene_offset.tolist(),
        'edge_counter_search':a.edge_counter_search,'source_COM_support_reference':com_provenance,
        'additional_workbench_audit':a.fixed_top_height_m is not None,
        'hand_clearance_method':('Animated collision convex hull/support half-space feasibility after AABB broad phase; all native frames, support expanded 1 mm' if a.exact_convex_clearance else 'Conservative animated mesh-local AABBs, all native frames, 1 mm margin'),
        'convex_feasibility_tests':convex_tests,
        'support_parts_checked':['tabletop','pedestal','floor_foot']+(['four_perimeter_rails'] if a.perimeter_rail_height_m else []),
        'support_provenance':'Authored stationary table; no object attachment or actuation; independently test initial stability and physical interaction',
        'candidate':clear[0] if clear else None,'candidates':records,'task_success':'NOT_VALIDATED'}
with a.output.open('x') as f:json.dump(report,f,indent=2)
print(json.dumps({k:report[k] for k in ('status','candidate')}))

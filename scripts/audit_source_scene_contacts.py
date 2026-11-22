"""Conservative native-mesh versus box scene clearance; read-only."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from pxr import Usd,UsdGeom,UsdPhysics
from source_pour_geometry import box_hull_gap
from audit_initial_prop_overlaps import solid_points
p=argparse.ArgumentParser();p.add_argument('--scenes',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--all-frames',action='store_true');a=p.parse_args();rows=[]
for row in json.loads((a.scenes/'scene_index.json').read_text()):
    folder=Path(row['scene']).parent;case=json.loads((folder/'case.json').read_text());stage=Usd.Stage.Open(row['scene']);boxes=[]
    for prim in stage.Traverse():
        if '/SourceSceneCandidate/' not in str(prim.GetPath()) or not (prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Cylinder)) or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        m=np.asarray(UsdGeom.XformCache(0).GetLocalToWorldTransform(prim)).T
        if prim.IsA(UsdGeom.Cube):local_half=np.repeat(float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2,3)
        else:
            obj=UsdGeom.Cylinder(prim);local_half=np.repeat(float(obj.GetRadiusAttr().Get()),3);local_half['XYZ'.index(str(obj.GetAxisAttr().Get()))]=float(obj.GetHeightAttr().Get())/2
        half=np.linalg.norm(m[:3,:3],axis=0)*local_half
        boxes.append({'path':str(prim.GetPath()),'center':m[:3,3],'rotation':m[:3,:3]/np.linalg.norm(m[:3,:3],axis=0),'half':half,'static':'/Objects/' not in str(prim.GetPath())})
    overlaps=[]
    for tc in (case['source_timestamps_s'] if a.all_frames else [case['source_timestamps_s'][0]]):
        cache=UsdGeom.XformCache(Usd.TimeCode(tc*case['fps']))
        for prim in stage.Traverse():
            if '/Actors/' not in str(prim.GetPath()) or not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()==False:continue
            v=solid_points(prim,cache)
            candidates=[b for b in boxes if (tc==case['source_timestamps_s'][0] or b['static']) and np.all(b['center']+abs(b['rotation'])@b['half']>=v.min(0)) and np.all(b['center']-abs(b['rotation'])@b['half']<=v.max(0))]
            if not candidates:continue
            h=ConvexHull(v);vv=v[h.vertices];axes=h.equations[:,:3];gap,_=box_hull_gap(vv,axes,(vv@axes.T).min(0),-h.equations[:,3],np.array([b['center'] for b in candidates]),np.array([b['rotation'] for b in candidates]),np.array([b['half'] for b in candidates]))
            for b,g in zip(candidates,gap):
                if g<-.0003:overlaps.append({'t':tc,'source_mesh':str(prim.GetPath()),'scene_shape':b['path'],'conservative_penetration_m':float(-g)})
    result={'number':row['number'],'case_id':row.get('case_id',str(row['number'])),'method':'Conservative convex mesh / OBB face-axis SAT; possible overlaps need exact narrow-phase or physical contact review','frames_checked':len(case['source_timestamps_s']) if a.all_frames else 1,'possible_overlaps':overlaps};rows.append(result);print(result['case_id'],'potential_overlaps',len(overlaps),'max',max([o['conservative_penetration_m'] for o in overlaps],default=0),flush=True)
a.output.write_text(json.dumps(rows,indent=2))

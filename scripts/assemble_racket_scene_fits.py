"""Assemble private prop-only fits and remove tiny initial ball/floor overlap."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Gf,Sdf
from fit_racket_scene_objects import fingerprint,matrix_pose
from audit_initial_prop_overlaps import solid_points

p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);rows=[]
for n in [609,610,627,628,629,630]:
    candidates=[root/f'{n:03d}' for root in a.inputs if (root/f'{n:03d}'/'fit.json').exists()]
    assert candidates,f'Missing fit {n}'
    src=candidates[0];record=json.loads((src/'fit.json').read_text());stage=Usd.Stage.Open(str(src/'initial.usdc'));before=fingerprint(stage);assert before==record['robot_prim_sha256_after']
    cache=UsdGeom.XformCache();floor_top=solid_points(stage.GetPrimAtPath('/World/Floor'),cache)[:,2].max();ball=stage.GetPrimAtPath('/World/Objects/tennis_ball');bottom=min(solid_points(v,cache)[:,2].min() for v in Usd.PrimRange(ball) if v.HasAPI(UsdPhysics.CollisionAPI) and v.IsA(UsdGeom.Boundable));matrix=np.asarray(cache.GetLocalToWorldTransform(ball)).T.copy();shift=max(0.,float(floor_top+.0002-bottom));matrix[2,3]+=shift;matrix_pose(ball,matrix)
    assert fingerprint(stage)==before
    dst=a.output/f'{n:03d}';dst.mkdir(exist_ok=True);stage.GetRootLayer().Export(str(dst/'initial.usdc'))
    # Compare identical equipment geometry independently of per-clip placement.
    geometry=Sdf.Layer.CreateAnonymous();Sdf.CopySpec(stage.Flatten(),'/World/Objects/tennis_racket',geometry,'/Racket');gstage=Usd.Stage.Open(geometry);matrix_pose(gstage.GetPrimAtPath('/Racket'),np.eye(4));record['shared_racket_geometry_sha256']=hashlib.sha256(geometry.ExportToString().encode()).hexdigest()
    props=Usd.Stage.CreateInMemory();props.DefinePrim('/World','Xform')
    flat=stage.Flatten()
    for name in ['Objects','Supports','Floor']:Sdf.CopySpec(flat,'/World/'+name,props.GetRootLayer(),'/World/'+name)
    props.OverridePrim('/World/Supports/equipment_stand').SetActive(False);props.GetRootLayer().Export(str(dst/'objects_only.usda'))
    record.update(ball_floor_clearance_correction_m=shift,source_candidate=str(src),scene_sha256=hashlib.sha256((dst/'initial.usdc').read_bytes()).hexdigest(),robot_prims_unchanged=True)
    (dst/'fit.json').write_text(json.dumps(record,indent=2)+'\n');rows.append(record)
assert len({r['shared_racket_geometry_sha256'] for r in rows})==1,'Same-task racket geometry differs'
(a.output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps([{'number':r['number'],'near_hand':r['possible_initial_hand_contact'],'geometry':r['shared_racket_geometry_sha256']} for r in rows]))

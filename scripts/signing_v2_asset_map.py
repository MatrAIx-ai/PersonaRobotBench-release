"""Reproducible USD geometry map. CPU only, no source motion or simulator."""
import json,hashlib
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics,Gf
ROOT=Path(__file__).resolve().parents[1]
def main():
 base=ROOT/'outputs/claims/signing_semantics_v2_20261019/asset_calibration';stage=Usd.Stage.Open(str(base/'assembly.usda'));cache=UsdGeom.XformCache();bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
 torso=next(p for p in stage.Traverse() if p.GetName()=='torso_link' and p.HasAPI(UsdPhysics.RigidBodyAPI));inv=cache.GetLocalToWorldTransform(torso).GetInverse();rows=[]
 for p in stage.Traverse():
  if p.GetName() in ['head_link','head_link_1'] or (p.GetName()=='torso_link' and not p.HasAPI(UsdPhysics.RigidBodyAPI)):
   box=bbox.ComputeWorldBound(p).ComputeAlignedRange();corners=[inv.Transform(Gf.Vec3d(x,y,z)) for x in [box.GetMin()[0],box.GetMax()[0]] for y in [box.GetMin()[1],box.GetMax()[1]] for z in [box.GetMin()[2],box.GetMax()[2]]]
   rows.append(dict(path=str(p.GetPath()),rigid_parent=str(torso.GetPath()),center_in_torso=list(inv.Transform((box.GetMin()+box.GetMax())/2)),bbox_corners_in_torso=[list(c) for c in corners],landmark_status='MESH_REGION_ONLY_NOT_FACE_FEATURE_ANNOTATION'))
 assets=ROOT/'examples/real_human/signing_humanoid_cohort24/shared/assets'
 result=dict(mesh_landmarks=rows,asset_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in assets.iterdir() if p.is_file()},body_axes='left minus right shoulder, orthogonalized pelvis to fixed head-mesh center, cross(left,up)=forward',finger_mapping='index/middle/ring/pinky PP->MP->DP->fingertip; thumb MC->PP->DP->fingertip',palm_plane='index_PP minus pinky_PP crossed with middle_PP minus hand_C_MC; sign MUST use independent flex calibration',uncertainties=['Fingertip virtual rigid origins have empty geometry bounds; distances are not surface contact.','No mouth/chin/eyebrow annotation. Head mesh fixed to torso, not independent head DOF.','Torso subtree bounding box includes hands; use torso visual mesh only.','Authored wrist identity mount not manufacturer-calibrated anatomical installation.'])
 (base/'landmarks.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()

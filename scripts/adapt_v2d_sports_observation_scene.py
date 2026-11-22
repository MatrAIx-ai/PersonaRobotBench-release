"""Align the static goal and virtual camera; preserve robot/ball physics and pose."""
import argparse
import hashlib
import json
from pathlib import Path


def adapt(scene,output):
    from pxr import Usd,UsdPhysics,UsdGeom
    try:from .build_v2d_sports_g1_scene import configure_policy_camera,align_goal_to_robot
    except ImportError:from build_v2d_sports_g1_scene import configure_policy_camera,align_goal_to_robot
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    scene=Path(scene).resolve(strict=True);report=json.loads((scene.parent/'build.json').read_text());assert sha(scene)==report['output_scene_sha256']
    stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten())
    def signature():
        rows=[]
        for p in stage.Traverse(Usd.TraverseInstanceProxies()):
            if p.IsA(UsdGeom.Camera):continue
            props=[(a.GetName(),str(a.Get())) for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx','state:','drive:'))
                   or (p.HasAPI(UsdPhysics.RigidBodyAPI) and not str(p.GetPath()).startswith('/World/Supports/') and a.GetName().startswith('xformOp'))]
            if props:rows.append((str(p.GetPath()),props))
        return rows
    config=json.loads((scene.parent/'object_success.json').read_text())
    before=signature();goal_alignment=align_goal_to_robot(stage,config);camera=configure_policy_camera(stage);assert signature()==before
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);target=out/'initial.usdc';stage.Export(str(target))
    assert sha(scene)==report['output_scene_sha256'];(out/'object_success.json').write_text(json.dumps(config,indent=2)+'\n')
    report.update(parent_scene=str(scene),parent_scene_sha256=sha(scene),output_scene_sha256=sha(target),policy_camera=camera,goal_alignment=goal_alignment,
                  criteria_sha256=sha(out/'object_success.json'),status='GOAL_AND_CAMERA_ALIGNED_VARIANT_NOT_ACCEPTED',robot_ball_physics_and_pose_preserved=True)
    (out/'build.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=adapt(a.scene,a.output);print(json.dumps({'status':r['status'],'camera':r['policy_camera']}))

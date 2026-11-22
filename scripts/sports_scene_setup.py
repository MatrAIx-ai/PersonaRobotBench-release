"""Initial source geometry and floor fitting; no controller or policy imports."""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics,Gf,Sdf
from interaction_geometry import joint_graph,forward_kinematics,author_pose
from audit_initial_prop_overlaps import solid_points

def initialize_source_scene(stage,source,spec):
    i=list(source['g1_link_names']).index('pelvis');m=np.eye(4);m[:3,3]=source['g1_positions_m'][0,i];m[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][0,i][[1,2,3,0]]).as_matrix();_,graph=joint_graph(stage);q={**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],source['joint_positions_rad'][0]))};author_pose(stage,forward_kinematics(m,graph,q));cache=UsdGeom.XformCache();soles=[]
    for side in ['left','right']:
        for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot/'+side+'_ankle_roll_link')):
            if v.HasAPI(UsdPhysics.CollisionAPI) and v.IsA(UsdGeom.Boundable):soles.append(solid_points(v,cache))
    floor=stage.GetPrimAtPath('/World/Floor');old_top=float(solid_points(floor,cache)[:,2].max());new_top=float(np.concatenate(soles)[:,2].min())-.0003;matrix=Gf.Matrix4d(cache.GetLocalToWorldTransform(floor));pos=matrix.ExtractTranslation();matrix.SetTranslateOnly(Gf.Vec3d(float(pos[0]),float(pos[1]),float(pos[2]+new_top-old_top)));UsdGeom.Xformable(floor).MakeMatrixXform().Set(matrix)
    for v in stage.Traverse():
        if v.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(v).CreateCollisionEnabledAttr(True);v.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.0005);v.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)
    return {'scope':'SCENE_INITIALIZATION_ONLY','floor_top_m':new_top,'floor_shift_m':new_top-old_top,'collision_shapes_enabled':True,'controller_or_policy_used':False,'source_motion_edited':False}

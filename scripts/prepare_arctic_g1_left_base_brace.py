"""Prepare an unexecuted native LEFT-hand BASE brace for the435 hook probe.

The real left-arm USD joint graph supplies FK/IK; no right-hand coordinates
are mirrored. Source object, fixture, reset, workers and task criteria stay
unchanged. The resulting native motor plans are engineering hypotheses until
their contact forces and passive object motion are physically measured.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

import arctic_g1_kinematics as ik
import arctic_g1_box_use_run as worker
import arctic_grasp_physx as native
import prepare_arctic_g1_box_positive as reference
import prepare_arctic_g1_sources as sources
import audit_arctic_g1_initial_collisions as audit
import analyze_arctic_g1_box_grab_geometry as geometry
from arctic_trace_io import iter_trace

VERSION="arctic.g1_left_base_brace_proposal/1"
LEFT_ARM=("left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint",
          "left_elbow_joint","left_wrist_roll_joint","left_wrist_pitch_joint","left_wrist_yaw_joint")
INDEX=("left_index_MCP_FE","left_index_MCP_AA","left_index_PIP","left_index_DIP")


def left_native_model(original, palm_body):
    rows=[]
    for _,_,joint,_ in original.order:
        row={k:v for k,v in joint.items() if k!="frame1_inverse"}
        row["frame1"]=np.linalg.inv(joint["frame1_inverse"]);rows.append(row)
    model=ik.NativeKinematics(base_body=original.base_body,world_from_base=original.world_from_base,
        joints=rows,limits=original.limits,arm_joints=LEFT_ARM,palm_body=palm_body)
    path_names=[row["name"] for row,_ in model.paths[palm_body]]
    if not all(name in path_names for name in LEFT_ARM) or any(name in path_names for name in ik.RIGHT_ARM):
        raise ValueError("The actual native left palm must descend from all seven left-arm DOFs")
    model.provenance={**original.provenance,"adjustable_chain":"Actual native left arm",
        "native_coordinates_mirrored":False,"native_frame1_reconstructed_from":"Exact inverse of retained native frame1_inverse"}
    return model


def verified_episode(episode, guard, candidate):
    episode=Path(episode).resolve(strict=True);report=worker.read(episode/"verification.json")
    g=reference.calibration.healthy_guard(guard);argv=g["command"]
    def option(name):
        if argv.count(name)!=1 or argv.index(name)+1>=len(argv): raise ValueError("Guard lacks an exact worker option")
        return argv[argv.index(name)+1]
    if option("--out")!=str(episode) or option("--job")!=str(Path(report["job"]["path"]).parent):
        raise ValueError("Healthy guard belongs to another job or episode")
    if report["job"]!=worker.base.artifact(report["job"]["path"]): raise ValueError("Original executed job changed")
    job,spec,_=worker.load_job(Path(report["job"]["path"]).parent,verify_live_sources=False)
    if spec!=candidate or report.get("number")!=435 or report.get("model_calls")!=0 or report.get("status")!="PHYSICAL_CONTROL_COMPLETED":
        raise ValueError("Require the same complete435 candidate and a healthy zero-model physical episode")
    if report.get("force_sign_calibrated") is not True: raise ValueError("Actual contact force sign must be independently calibrated")
    trace=episode/report["trace_file"]
    if worker.base.digest(trace)!=report["trace_sha256"]: raise ValueError("Actual measured trace hash changed")
    return report,{"report":worker.base.artifact(episode/"verification.json"),"guard":worker.base.artifact(guard),
        "trace":worker.base.artifact(trace),"job":report["job"]}


def hook_load(trace, moving_body):
    best=None
    for frame in iter_trace(trace):
        if not frame.get("valid"): raise ValueError("Invalid physical force frame")
        force=np.zeros(3);count=0
        for contact in frame["contacts"]:
            if contact["object_body"]==moving_body and "/right_index_" in contact["robot_body"]:
                if contact.get("valid") is not True or contact.get("force_reference")!="force_on_object_world":
                    raise ValueError("Force needs the calibrated actual world/object reference")
                value=np.asarray(contact["force_world_N"],dtype=float)
                if value.shape!=(3,) or not np.isfinite(value).all(): raise ValueError("Nonfinite actual contact force")
                force+=value;count+=1
        norm=float(np.linalg.norm(force))
        if best is None or norm>best["force_norm_N"]:
            best={"callback_index":frame["callback_index"],"t":frame["t"],"force_on_top_world_N":force.tolist(),
                "force_norm_N":norm,"summed_normal_and_friction_patch_count":count}
    if best is None or best["force_norm_N"]<1.: raise ValueError("No measured right-index hook load to oppose")
    best["direction_world"]=(np.asarray(best["force_on_top_world_N"])/best["force_norm_N"]).tolist()
    return best


def native_feature(stage,spec):
    path=spec["hand_links"]["left"]["left_index_elastomer"]
    local=native.owned_collision_vertices(stage,stage.GetPrimAtPath("/World/Robot/LeftHand"),spec["hand_links"]["left"].values())
    vertices=np.asarray(local[path],dtype=float);normal=np.array([0.,-1.,0.]);d=vertices@normal
    if len(vertices)<4 or not np.isfinite(vertices).all(): raise ValueError("Actual native left elastomer geometry is required")
    return {"body":path,"point_body_m":vertices[d>=d.max()-.0001].mean(0).tolist(),
        "outward_normal_body":normal.tolist(),"native_vertices":len(vertices),
        "basis":"Native left collision-mesh support vertices; real left joint frames, no coordinate mirror"}


def measured_scene(candidate,stage,baseline):
    from pxr import UsdGeom
    _,colliders,disabled,unsupported,_=audit.inventory(candidate)
    if unsupported or len(colliders)!=91: raise ValueError("Require all91 supported enabled native colliders")
    cache=UsdGeom.XformCache();scene=[]
    for row in colliders:
        if row["role"]=="table": scene.append(row)
        elif row["role"]=="object":
            pose=baseline["object_bodies"][row["owner"]]
            measured=ik.pose_matrix(pose["position_m"],pose["quaternion_wxyz"])
            authored=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(row["owner"])),dtype=float).T
            scene.append(geometry.transformed(row,measured@np.linalg.inv(authored)))
    return colliders,scene


def planned_gate(model,spec,q,colliders,scene):
    initial=model.poses(spec["initial_joint_positions_rad"]);desired=model.poses(q)
    robot=[geometry.transformed(row,desired[row["owner"]]@np.linalg.inv(initial[row["owner"]])) for row in colliders if row["role"]=="robot"]
    return geometry.compare(robot,scene)


def fit_left_feature(model,spec,feature,point,normal,colliders,scene):
    q=dict(spec["initial_joint_positions_rad"])
    # Actual left native thumb coordinate; this retracts its finite collider
    # from the TOP. Unused fingers stay at their own source-candidate zeros.
    q["left_thumb_CMC_AA"]=-.3
    names=[*LEFT_ARM,*INDEX];low=np.array([model.limits[n][0]for n in names]);high=np.array([model.limits[n][1]for n in names])
    starts=[np.array([q[n]for n in names]),(low+high)/2,low+.3*(high-low),low+.7*(high-low)]
    attempts=[]
    for seed_index,start in enumerate(starts):
        def evaluate(x):
            current={**q,**dict(zip(names,x))};matrix=model.forward(current,feature["body"])
            return matrix[:3,:3]@feature["point_body_m"]+matrix[:3,3],matrix[:3,:3]@feature["outward_normal_body"],current
        def residual(x):
            p,n,_=evaluate(x);return np.r_[p-point,.03*(n+normal),1e-5*(x-start)]
        fit=least_squares(residual,start,bounds=(low,high),max_nfev=600,xtol=1e-10,ftol=1e-10,gtol=1e-10)
        p,n,current=evaluate(fit.x);position_error=float(np.linalg.norm(p-point));angle_error=float(np.arccos(np.clip(-n@normal,-1.,1.)))
        gate=planned_gate(model,spec,current,colliders,scene)
        result={"seed_index":seed_index,"position_error_m":position_error,"normal_error_rad":angle_error,
            "solver_evaluations":fit.nfev,"joint_targets_rad":current,"geometry":gate}
        attempts.append(result)
        if position_error<.001 and angle_error<.05 and not gate["certified_overlaps"] and not gate["touch_or_unresolved"]:
            return result,attempts
    raise ValueError("No collision-screened native left-arm/index fit was found")


def left_commands(q):
    result={n:float(v) for n,v in q.items() if n in LEFT_ARM or (n.startswith("left_") and n not in ("left_hip_pitch_joint","left_hip_roll_joint","left_hip_yaw_joint","left_knee_joint","left_ankle_pitch_joint","left_ankle_roll_joint"))}
    if set(result)&set(ik.RIGHT_ARM): raise ValueError("Left brace may not replace right hook commands")
    return result


def combine_with_hook(left_steps,hook_plan,candidate):
    for step in left_steps:
        if not step["joint_targets_rad"] or any(not n.startswith("left_") for n in step["joint_targets_rad"]):
            raise ValueError("Brace stages command native left joints only")
    for step in hook_plan["steps"]:
        if not step["joint_targets_rad"] or any(n not in ik.RIGHT_ARM for n in step["joint_targets_rad"]):
            raise ValueError("Preserve the independently frozen right-arm hook plan")
    result={"schema_version":"arctic.g1_joint_motor_plan/1","steps":copy.deepcopy(left_steps)+copy.deepcopy(hook_plan["steps"])}
    worker.validate_plan(result,candidate)
    return result


def prepare(reference_job,measured_episode,measured_guard,contact_episode,contact_guard,output):
    from pxr import Usd,UsdGeom,UsdPhysics
    job,spec,_=worker.load_job(reference_job,verify_live_sources=False)
    candidate=Path(job["candidate_directory"]).resolve(strict=True)
    if spec["number"]!=435 or job["mode"]!="sensor_calibration": raise ValueError("This is a prospective435 engineering hook proposal")
    _,baseline_binding=verified_episode(measured_episode,measured_guard,spec)
    measured=reference.baseline(measured_episode,measured_guard)
    _,contact_binding=verified_episode(contact_episode,contact_guard,spec)
    load=hook_load(contact_binding["trace"]["path"],spec["object_bodies"][1])
    with sources.source_preflight_dispatch(): original,_=ik.load_candidate(candidate)
    model=left_native_model(original,spec["hand_mounts"]["left"]["palm_body"])
    stage=Usd.Stage.Open(str(candidate/spec["scene"]));feature=native_feature(stage,spec)
    colliders,scene=measured_scene(candidate,stage,measured)
    local=native.owned_collision_vertices(stage,stage.GetPrimAtPath("/World/Object"),spec["object_bodies"])
    fixed=spec["object_bodies"][0];pose=measured["object_bodies"][fixed];matrix=ik.pose_matrix(pose["position_m"],pose["quaternion_wxyz"])
    vertices=np.asarray(local[fixed])@matrix[:3,:3].T+matrix[:3,3];hull=ConvexHull(vertices)
    first=next(row for row,_ in model.paths[model.palm_body] if row["name"]==LEFT_ARM[0])
    shoulder=model.forward(spec["initial_joint_positions_rad"],first["body0"])@first["frame0"]
    faces=[]
    for index,(triangle,plane) in enumerate(zip(hull.simplices,hull.equations)):
        if plane[:3]@load["direction_world"]>.95 and abs(plane[2])<.3:
            point=vertices[triangle].mean(0);faces.append((float(np.linalg.norm(point-shoulder[:3,3])),index,point,plane[:3]))
    if not faces: raise ValueError("No native BASE side face opposes the actual hook load")
    _,facet,point,normal=min(faces,key=lambda row:row[0])
    fit,attempts=fit_left_feature(model,spec,feature,point+normal*.003,normal,colliders,scene)
    seed=fit["joint_targets_rad"].copy();closed=model.forward(seed);waypoints=[];steps=[]
    for offset,raise_z,duration in ((.08,.08,4.),(.03,.03,3.),(.003,0.,2.),(-.001,0.,2.)):
        target=closed.copy();target[:3,3]+=(offset-.003)*normal;target[2,3]+=raise_z
        solved=model.solve(seed,target[:3,3],ik.matrix_pose(target)["orientation_wxyz"],max_nfev=600,restarts=8,position_tolerance_m=.0002,orientation_tolerance_rad=.003)
        if not solved["success"]: raise ValueError("Native left arm cannot reach the safe brace approach")
        seed.update(solved["joint_targets_rad"]);gate=planned_gate(model,spec,seed,colliders,scene)
        unexpected=[r for r in gate["certified_overlaps"] if not(offset<0 and r["robot_owner"]==feature["body"] and r["scene_owner"]==fixed)]
        if unexpected or gate["touch_or_unresolved"]: raise ValueError("Brace approach crosses unintended native geometry")
        waypoints.append({"offset_from_base_surface_m":offset,"raise_z_m":raise_z,"fit":solved,"joint_targets_rad":seed.copy(),"geometry":gate})
        steps.append({"joint_targets_rad":left_commands(seed),"duration_s":duration})
    steps.append({"joint_targets_rad":left_commands(seed),"duration_s":1.})
    samples=[];previous=dict(spec["initial_joint_positions_rad"])
    for index,waypoint in enumerate(waypoints):
        target=waypoint["joint_targets_rad"]
        for fraction in np.linspace(0.,1.,7)[1:]:
            q={n:previous[n]*(1-fraction)+target[n]*fraction for n in previous};gate=planned_gate(model,spec,q,colliders,scene)
            unexpected=[r for r in gate["certified_overlaps"] if not(index==3 and r["robot_owner"]==feature["body"] and r["scene_owner"]==fixed)]
            if unexpected or gate["touch_or_unresolved"]: raise ValueError("Sampled joint interpolation crosses unintended geometry")
            samples.append({"segment":index,"fraction":float(fraction),"geometry":gate})
        previous=target
    complete=audit.audit(candidate)
    if complete["status"]!="NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP" or complete["ignored_enabled_geometry_count"]!=0:
        raise ValueError("Original source-initial complete collision gate is not clear")
    combined=combine_with_hook(steps,job["motor_plan"],spec)
    brace={"schema_version":"arctic.g1_joint_motor_plan/1","steps":copy.deepcopy(steps)};worker.validate_plan(brace,spec)
    # Source-only G1 candidates retain the schema's canonical /World/Table
    # fixture but do not have the grasp-candidate support_body metadata key.
    support=stage.GetPrimAtPath(spec.get("support_body","/World/Table"));cache=UsdGeom.XformCache();cube=UsdGeom.Cube(support)
    if not cube or UsdPhysics.RigidBodyAPI(support).GetKinematicEnabledAttr().Get() is not True:
        raise ValueError("Require the actual authored static cube support")
    support_transform=np.asarray(cache.GetLocalToWorldTransform(support),dtype=float).T
    corners=np.array([[x,y,z]for x in(-.5,.5)for y in(-.5,.5)for z in(-.5,.5)])*cube.GetSizeAttr().Get();corners=corners@support_transform[:3,:3].T+support_transform[:3,3]
    mass_rows=[(v["mass_kg"],np.asarray(v["center_of_mass_world_m"]))for v in measured["object_bodies"].values()]
    com=sum(m*p for m,p in mass_rows)/sum(m for m,_ in mass_rows);low,high=corners.min(0),corners.max(0)
    output=Path(output).absolute();output.mkdir(parents=True,exist_ok=False)
    worker.base.save(output/"brace_only_motor_plan.json",brace);worker.base.save(output/"combined_hook_motor_plan.json",combined)
    worker.base.save(output/"complete_initial_collision_audit.json",complete);shutil.copyfile(__file__,output/"producer_snapshot.py")
    sources_used=[__file__,ik.__file__,geometry.__file__,audit.__file__,reference.__file__,sources.__file__,native.__file__,
        worker.__file__,reference.calibration.__file__,Path(__file__).parent/"arctic_trace_io.py"]
    report={"schema_version":VERSION,"number":435,"status":"CPU_NATIVE_LEFT_BASE_BRACE_PROPOSAL_NOT_EXECUTED",
        "candidate":worker.base.artifact(candidate/"g1_candidate.json"),"candidate_source_fixture_reset_or_criteria_modified":False,
        "native_fk_bodies":len(model.bodies),"native_left_path":[r["name"]for r,_ in model.paths[model.palm_body]],
        "left_coordinates_mirrored":False,"actual_hook_evidence":contact_binding,"measured_hook_load":load,
        "measured_passive_baseline":measured,"baseline_binding":baseline_binding,"native_skin_feature":feature,
        "base_surface_feature":{"native_hull_facet":facet,"point_world_m":point.tolist(),"outward_normal_world":normal.tolist(),
            "predicted_brace_force_direction_world":(-normal).tolist(),"opposes_actual_hook_cosine":float(normal@load["direction_world"])},
        "fit_attempts":attempts,"selected_fit":fit,"waypoints":waypoints,"sampled_interpolation_geometry":samples,
        "geometry_scope":"All88 native robot colliders vs actual measured BASE/TOP and authored table.24 interpolation samples are not a continuous swept/self-collision/cooked or runtime guarantee. Only the final commanded selected-pad/BASE compression is allowed in the target geometry.",
        "support":{"unchanged":True,"authored_cube_low_world_m":low.tolist(),"authored_cube_high_world_m":high.tolist(),
            "actual_combined_object_com_world_m":com.tolist(),"com_polygon_margins_m":np.r_[com[:2]-low[:2],high[:2]-com[:2]].tolist()},
        "reference_hook_job":worker.base.artifact(Path(reference_job)/"job.json"),"right_hook_steps_preserved_exactly":True,
        "prospective_left_kinematic_preload_m":.001,"preload_force_or_stabilization":"NOT_MEASURED",
        "brace_only_plan":worker.base.artifact(output/"brace_only_motor_plan.json"),"combined_hook_plan":worker.base.artifact(output/"combined_hook_motor_plan.json"),
        "code_sources":[worker.base.artifact(p)for p in sources_used],"producer_snapshot":worker.base.artifact(output/"producer_snapshot.py"),
        "new_simulations":0,"new_model_calls":0,"task_outcome":"NOT_EVALUATED","source_persona_outcome":"NOT_EVALUATED"}
    worker.base.save(output/"left_brace_proposal.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("reference-job","measured-episode","measured-guard","contact-episode","contact-guard","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args();r=prepare(a.reference_job,a.measured_episode,a.measured_guard,a.contact_episode,a.contact_guard,a.out)
    print(json.dumps({"number":435,"status":r["status"],"native_fk_bodies":r["native_fk_bodies"],"hook_force_N":r["measured_hook_load"]["force_norm_N"]}))


if __name__=="__main__":main()

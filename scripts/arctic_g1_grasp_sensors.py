"""Measured fixed-pair contact binding for complete-G1 ARCTIC grasp controls."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import arctic_grab_registry as registry
import arctic_grasp_physx as native
from arctic_grasp_measurements import SCHEMA_V2, evaluate
from arctic_grasp_quality import QUALITY_CONTRACT, check_quality


def occupied_contact_buffer(data):
    """Retain every occupied PhysX entry and its original index, not padding."""
    import numpy as np
    force, points, normals, separations, counts, starts = data
    if counts.shape != starts.shape or len(force) != len(points) or len(normals) != len(points) or len(separations) != len(points):
        raise RuntimeError("Actual raw contact buffer shapes disagree")
    occupied = set()
    for count, start in zip(counts.ravel(), starts.ravel()):
        n, offset = int(count), int(start)
        if n < 0 or n != count or (n and (offset != start or offset < 0 or offset + n > len(force))):
            raise RuntimeError("Raw contact slice exceeds its measured buffer")
        if n: occupied.update(range(offset, offset + n))
    ids = np.asarray(sorted(occupied), dtype=np.int64)
    return {"raw_contact_buffer_capacity": len(force), "raw_contact_buffer_indices": ids.tolist(),
            "raw_contact_force_N": force[ids].tolist(), "raw_contact_points_m": points[ids].tolist(),
            "raw_contact_normals": normals[ids].tolist(), "raw_contact_separations_m": separations[ids].tolist(),
            "raw_contact_start_indices": starts.tolist(),
            "raw_contact_buffer_storage": "All occupied original indices retained; unused allocation padding omitted"}


def sensor_spec(stage, candidate, *, selected="right_index_PP", opposing="right_thumb_elastomer", part="base"):
    """Bind actual G1 wrist-mounted bodies while keeping original rule values."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    number = candidate["number"]
    identity = registry.entry(number)
    if not identity["candidate"] or candidate["source"]["source_sha256"] != identity["source_sha256"]:
        raise ValueError("A complete-G1 grasp requires an admitted exact native source")
    original = candidate.get("original_checker")
    if not isinstance(original, dict) or native.sha(original["path"]) != registry.CONFIG_SHA256[number]:
        raise ValueError("Original stable-grasp checker must be unchanged")
    config = json.loads(Path(original["path"]).read_text())
    if config.get("sample") != {"dataset": "arctic", "sample_id": identity["sample_id"]} or config.get("task_rules", {}).get("require_lift") is not False:
        raise ValueError("Wrong source/require_lift contract")
    hands = candidate["hand_links"]["right"]
    if selected not in hands or opposing not in hands or selected == opposing or part not in ("base", "top"):
        raise ValueError("Declare distinct actual native hand patches and base/top object part")
    bodies = candidate["object_bodies"]
    if len(bodies) != 2 or not bodies[0].endswith("/bottom") or not bodies[1].endswith("/top"):
        raise ValueError("Expected exact native two-part passive object")
    for body in [*hands.values(), *bodies]:
        prim = stage.GetPrimAtPath(body)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI) or UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get():
            raise ValueError("Every sensor body must be an actual dynamic rigid body")
    table_prim = stage.GetPrimAtPath("/World/Table")
    table_box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(table_prim).ComputeAlignedRange()
    top = float(table_box.GetMax()[2])
    if not math.isfinite(top):
        raise ValueError("Invalid exact authored support table")
    table = native.authored_static_table_geometry(stage, top)
    geometry = native.owned_collision_vertices(stage, stage.GetPrimAtPath("/World/Object"), bodies)
    if set(geometry) != set(bodies) or not all(geometry.values()):
        raise ValueError("Every passive object part needs actual collider geometry")
    return {"schema_version": "arctic.g1_grasp_sensor_binding/1", "number": number,
        "scope": "AUTHORED_FIXED_BASE_G1_NATIVE_SHARPA_TABLE_SUPPORTED_STABLE_GRASP",
        "object_family": identity["object_family"], "hand_links": dict(hands),
        "palm_body": hands["right_hand_C_MC"], "contact_body": hands[selected], "thumb_contact_body": hands[opposing],
        "grasp_object_part": part, "grasp_object_body": bodies[0 if part == "base" else 1],
        "object_bodies": list(bodies), "support_body": "/World/Table", "table_top_m": top,
        "authored_table_geometry": table, "object_collider_points_body": geometry,
        "config": original["path"], "config_sha256": original["sha256"],
        "physical_quality_contract": copy.deepcopy(QUALITY_CONTRACT),
        "selected_contact_link": selected, "opposing_contact_link": opposing,
        "original_numeric_task_thresholds_changed": False, "source_persona_outcome": "NOT_VALIDATED"}


class ContactReader:
    """Real experimental-prims contacts/COM/velocities; instantiate after SDK."""

    def __init__(self, spec):
        from isaacsim.core.experimental.prims import RigidPrim
        self.spec = spec
        self.paths = [*spec["hand_links"].values(), *spec["object_bodies"]]
        self.bodies = RigidPrim(self.paths, reset_xform_op_properties=False)
        self.filters, self.hand_indices = native.hand_contact_filters(spec["hand_links"].values(),
            spec["contact_body"], spec["support_body"], spec["palm_body"], spec["thumb_contact_body"])
        self.contacts = RigidPrim(spec["object_bodies"], reset_xform_op_properties=False,
                                 contact_filter_paths=self.filters, max_contact_count=8192)
        self.contacts.set_enabled_contact_tracking([True], threshold=0.)

    def frame(self, t, phase):
        import numpy as np
        import omni.usd, omni.physx
        from scipy.spatial.transform import Rotation
        from pxr import PhysicsSchemaTools, Sdf
        positions, quats = [v.numpy() for v in self.bodies.get_world_poses()]
        velocities = native.velocity_matrix(self.bodies.get_velocities())
        local_com = self.bodies.get_coms()[0].numpy()
        com = native.world_centers_of_mass(positions, quats, local_com)
        data = [v.numpy() for v in self.contacts.get_contact_force_data(dt=native.DT)]
        force, points, normals, separations, counts, starts = data
        if int(counts.sum()) > 0 and int(counts.sum()) >= len(force):
            raise RuntimeError("Contact buffer may be saturated; no truncated measurements may be scored")
        matrix = self.contacts.get_contact_force_matrix(dt=native.DT).numpy()
        patches = native.measured_object_hand_patches(data, matrix, self.spec["object_bodies"],
                                                     self.hand_indices, self.paths, com, velocities)
        selected = patches[self.spec["grasp_object_body"]][self.spec["contact_body"]]
        opposing = patches[self.spec["grasp_object_body"]][self.spec["thumb_contact_body"]]
        physics = omni.physx.get_physx_simulation_interface()
        stage_id = omni.usd.get_context().get_stage_id()
        sleeping = {path: bool(physics.is_sleeping(stage_id, PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))))
                    for path in self.spec["object_bodies"]}
        valid = not any(sleeping.values())
        supports = {}
        for body, vertices in self.spec["object_collider_points_body"].items():
            index = self.paths.index(body)
            points = Rotation.from_quat(quats[index], scalar_first=True).apply(vertices) + positions[index]
            row = self.spec["object_bodies"].index(body)
            supports[body] = {"contact_force_N": float(np.linalg.norm(matrix[row, 1])),
                "clearance_m": float(points[:, 2].min()) - self.spec["table_top_m"],
                "body_pair": [body, self.spec["support_body"]], "valid": not sleeping[body]}
        for body_patches in patches.values():
            for patch in body_patches.values():
                patch["valid"] = valid
        if not np.isfinite(np.r_[positions.ravel(), quats.ravel(), velocities.ravel(), matrix.ravel()]).all():
            raise RuntimeError("Nonfinite measured physical state")
        return {"t": t, "phase": phase, "contact_measurements_valid": valid, "object_sleep_states": sleeping,
            "bodies": {path: {"position_m": p.tolist(), "quaternion_wxyz": q.tolist(), "velocity": v.tolist(),
                        "center_of_mass_local_m": lc.tolist(), "center_of_mass_world_m": wc.tolist(),
                        "velocity_reference": "world_linear_velocity_at_COM_and_world_angular_velocity"}
                       for path, p, q, v, lc, wc in zip(self.paths, positions, quats, velocities, local_com, com)},
            "hand_contact_force_N": selected["normal_force_N"], "contact_slip_speed_m_s": selected["slip_speed_m_s"],
            "selected_contact_patch": selected, "thumb_contact_patch": opposing,
            "contact_separations_m": selected["separations_m"],
            "support_contact_force_N": math.fsum(row["contact_force_N"] for row in supports.values()),
            "support_clearance_m": min(row["clearance_m"] for row in supports.values()),
            "support_object_part_measurements": supports,
            "explicit_hand_body_other_part_contact_patches": patches,
            "contact_force_matrix_N": matrix.tolist(), "pair_contacts_count": counts.tolist(),
            **occupied_contact_buffer(data),
            "measurement_source": "Actual PhysX object-by-native-hand contact reports and COM velocity readback"}


def score_trace(spec, initial, trace, *, run_id):
    """Original unchanged checker and additional fixed-tail quality separately."""
    final = native.completion_window(trace.tail)
    binding = native.fixed_grasp_binding(spec)
    config = json.loads(Path(spec["config"]).read_text())
    if native.sha(spec["config"]) != spec["config_sha256"]:
        raise ValueError("Original checker changed")
    telemetry = {"schema_version": SCHEMA_V2, "sample": config["sample"],
        "provenance": {"kind": "robot_execution", "run_id": run_id,
                       "producer": "arctic_g1_actual_contact_worker_v1", "clock": "measured"},
        "control": {"actuation": "joint_motor_targets", "object_motion": "dynamic_contact",
                    "direct_state_writes": False, "audit_scope": "after_declared_reset_boundary",
                    "teleportation": False, "kinematic_state_replay": False, "object_kinematic": False},
        "initial": native.export_telemetry_frame(initial, binding),
        "final_window": [native.export_telemetry_frame(frame, binding) for frame in final]}
    original = evaluate(config, telemetry, binding)
    quality = check_quality(final, {"selected_body": spec["contact_body"], "opposing_body": spec["thumb_contact_body"],
                                    "object_body": spec["grasp_object_body"], "object_bodies": spec["object_bodies"]})
    no_overlap = trace.initial_penetration_max <= .002
    return {"strict_task_outcome": original["task_outcome"] if no_overlap else "NOT_EVALUABLE",
            "unchanged_checker_outcome": original["task_outcome"], "checker": original,
            "physical_quality": quality, "binding": binding, "telemetry": telemetry,
            "initial_contact_penetration_max_m": trace.initial_penetration_max,
            "initial_overlap_guard_pass": no_overlap, "source_persona_outcome": "NOT_VALIDATED",
            "designed_persona_outcome": "N/A", "final_tail_rows": len(final)}

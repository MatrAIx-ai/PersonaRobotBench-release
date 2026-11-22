"""CPU features of actual PhysX-cooked convex faces, not an assumed pad axis."""
from __future__ import annotations

import math
import numpy as np


def convex_faces(collider):
    """Return body-local outward normals and area centroids of native polygons.

    No face is synthesized. The supplied actual native cooking receipt still
    needs independent asset/runtime authentication by its caller.
    """
    if collider.get("valid") is not True or not collider.get("convexes"):
        raise ValueError("A valid actual native cooking result is required")
    matrix = np.asarray(collider["mesh_to_body_row_matrix"], dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[:, 3], [0, 0, 0, 1], atol=1e-12, rtol=0):
        raise ValueError("Finite affine mesh-to-body row transform required")
    result = []
    for convex_index, convex in enumerate(collider["convexes"]):
        mesh = np.asarray(convex["vertices_mesh_m"], dtype=float)
        if mesh.ndim != 2 or mesh.shape[1] != 3 or len(mesh) < 4 or not np.isfinite(mesh).all():
            raise ValueError("Finite native convex vertices required")
        points = (np.c_[mesh, np.ones(len(mesh))] @ matrix)[:, :3]
        interior = points.mean(axis=0)
        indices = convex["indices"]
        for polygon_index, polygon in enumerate(convex["polygons"]):
            start, count = polygon["index_base"], polygon["num_vertices"]
            if type(start) is not int or type(count) is not int or count < 3 or start < 0 or start + count > len(indices):
                raise ValueError("Invalid native polygon index slice")
            ids = indices[start:start + count]
            if any(type(i) is not int or not 0 <= i < len(points) for i in ids) or len(set(ids)) != len(ids):
                raise ValueError("Invalid native polygon vertex indices")
            vertices = points[ids]
            cross = np.cross(vertices[1:-1] - vertices[0], vertices[2:] - vertices[0])
            twice_areas = np.linalg.norm(cross, axis=1)
            total = float(twice_areas.sum())
            normal = cross.sum(axis=0)
            norm = float(np.linalg.norm(normal))
            if not math.isfinite(total) or total <= 1e-12 or norm <= 1e-12:
                raise ValueError("Degenerate native polygon")
            normal /= norm
            center = ((vertices[0] + vertices[1:-1] + vertices[2:]) * twice_areas[:, None]).sum(axis=0) / (3 * total)
            if float(normal @ (center - interior)) < 0:
                normal = -normal
            planarity_error = float(np.max(abs((vertices - center) @ normal)))
            support_error = float(np.max((points - center) @ normal))
            result.append(dict(convex_index=convex_index, polygon_index=polygon_index, native_vertex_indices=ids,
                point_body_m=center.tolist(), outward_normal_body=normal.tolist(), area_m2=total / 2,
                native_vertices=len(points), native_polygon_vertices_body_m=vertices.tolist(),
                polygon_planarity_error_m=planarity_error, convex_support_error_m=support_error,
                exact_plane_reconstruction_valid=planarity_error <= 1e-6 and support_error <= 1e-6))
    return result


def closest_face(collider, normal_body):
    direction = np.asarray(normal_body, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) <= 0:
        raise ValueError("Finite nonzero observed contact direction required")
    direction /= np.linalg.norm(direction)
    faces = convex_faces(collider)
    for face in faces:
        face["observed_normal_angle_rad"] = float(np.arccos(np.clip(np.dot(face["outward_normal_body"], direction), -1., 1.)))
    chosen = min(faces, key=lambda f: (f["observed_normal_angle_rad"], f["convex_index"], f["polygon_index"]))
    # Some SDK-merged polygons are not exactly planar. Do not silently change
    # their plane, or select another face merely to pass this geometry check.
    if not chosen["exact_plane_reconstruction_valid"]:
        raise ValueError("The nearest observed native face needs its exact SDK plane readback")
    return chosen

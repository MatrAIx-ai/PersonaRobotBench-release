#!/usr/bin/env python3
"""Make bounded convex collision approximations without changing source assets.

These are simulation approximations, not measured geometry or contact labels.
An explicit error/volume gate prevents treating a concave container as one solid
convex hull. The diagnostic samples cannot prove a global Hausdorff bound.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
import trimesh


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threshold-m', type=float, default=.001)
    parser.add_argument('--max-parts', type=int, default=48)
    args = parser.parse_args()
    if not 0 < args.threshold_m <= .002:
        parser.error('Diagnostic geometry requires a threshold in (0, 2mm]')
    if not 1 <= args.max_parts <= 128:
        parser.error('Use 1 to 128 convex parts per source collider')
    report = json.loads(args.replay_evidence.read_text())
    ref = report['urdfs']['object']
    urdf = Path(ref['path'])
    if sha(urdf) != ref['sha256']:
        raise ValueError('Object URDF hash mismatch')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {'status': 'RUNNING', 'original_urdf': ref,
              'accepted_replay': {'path': str(args.replay_evidence.resolve()), 'sha256': sha(args.replay_evidence)},
              'method': 'CoACD convex decomposition of original collision elements',
              'model_parameters_measured': False, 'source_modified': False,
              'parts': [], 'limitations': ['Convex parts are derived simulation approximations, not released collision ground truth.',
              'Validation uses vertices and triangle centroids, not exhaustive surface/interior coverage.',
              'Passing a geometry approximation gate is not a grasp or physics success.']}
    started = time.monotonic()
    try:
        import coacd
        coacd.set_log_level('warn')
        options = dict(threshold=args.threshold_m, real_metric=True, max_convex_hull=args.max_parts,
                       preprocess_mode='off', resolution=2000, mcts_nodes=20,
                       mcts_iterations=60, mcts_max_depth=3, seed=42, merge=True,
                       decimate=False, extrude=False)
        result.update(coacd_version=importlib.metadata.version('coacd'), options=options)
        tree = ET.parse(urdf)
        for link in tree.getroot().findall('link'):
            for index, collision in enumerate(link.findall('collision')):
                geometry = collision.find('geometry')
                if len(geometry) != 1 or geometry[0].tag != 'mesh':
                    raise ValueError('This bounded pilot expects mesh collision elements')
                node = geometry[0]
                path = (urdf.parent / node.attrib['filename']).resolve()
                scale = np.fromstring(node.get('scale', '1 1 1'), sep=' ')
                if scale.shape != (3,) or np.any(scale <= 0):
                    raise ValueError('Invalid mesh scale')
                mesh = trimesh.load(path, force='mesh', process=True)
                mesh.apply_scale(scale)
                if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
                    raise ValueError('Require original watertight positive-volume collider; no mesh repair is hidden')
                pieces = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), **options)
                query = trimesh.proximity.ProximityQuery(mesh)
                item = {'link': link.get('name'), 'collision_index': index, 'source_mesh': str(path),
                        'source_mesh_sha256': sha(path), 'source_scale': scale.tolist(),
                        'source_volume_m3': float(mesh.volume),
                        'single_hull_volume_ratio': float(mesh.convex_hull.volume/mesh.volume),
                        'collision_origin_xml': (ET.tostring(collision.find('origin'), encoding='unicode')
                                                 if collision.find('origin') is not None else None), 'convex_parts': []}
                total_volume = max_outside = 0.
                for j, (vertices, faces) in enumerate(pieces):
                    part = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
                    if not part.is_watertight or part.volume <= 0 or not part.is_convex:
                        raise ValueError('Decomposition returned an invalid convex part')
                    name = f'{link.get("name")}_{index:02d}_{j:03d}.obj'
                    part.export(out/name)
                    probes = np.concatenate((part.vertices, part.triangles_center))
                    signed = query.signed_distance(probes)  # positive inside original
                    outside = float(np.maximum(-signed, 0).max())
                    max_outside = max(max_outside, outside)
                    total_volume += part.volume
                    item['convex_parts'].append({'path': str(out/name), 'sha256': sha(out/name),
                        'vertices': len(part.vertices), 'faces': len(part.faces), 'volume_m3': float(part.volume),
                        'max_sampled_added_surface_distance_m': outside})
                item.update(parts_volume_sum_to_original_ratio=float(total_volume/mesh.volume),
                            max_sampled_added_surface_distance_m=max_outside)
                item['geometry_gate'] = ('PASS_APPROXIMATION_DIAGNOSTIC' if
                    .97 <= total_volume/mesh.volume <= 1.08 and max_outside <= .003 else 'FAIL_APPROXIMATION_DIAGNOSTIC')
                result['parts'].append(item)
                print(json.dumps({k:item[k] for k in ['link', 'parts_volume_sum_to_original_ratio',
                    'max_sampled_added_surface_distance_m', 'geometry_gate']}), flush=True)
        if not result['parts']:
            raise ValueError('Object has no collision elements')
        result['status'] = ('PASS_CONVEX_APPROXIMATION_DIAGNOSTIC' if all(
            x['geometry_gate'].startswith('PASS') for x in result['parts']) else 'FAIL_GEOMETRY_GATE')
    except Exception as e:
        result.update(status='FAIL', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        result['wall_seconds'] = time.monotonic()-started
        (out/'collision_evidence.json').write_text(json.dumps(result, indent=2)+'\n')
    return 0 if result['status'].startswith('PASS') else 1


if __name__ == '__main__':
    raise SystemExit(main())

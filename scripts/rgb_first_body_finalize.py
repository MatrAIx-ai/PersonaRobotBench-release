#!/usr/bin/env python3
"""Recover exact final MHR joint frames after the upstream hand fusion pass.

V2D's SAM3D estimator keeps pred_global_rots from before its last hand-fusion
forward pass. Re-evaluate the bundled official MHR from each saved final model
parameter vector and check the resulting vertices against the exported mesh.
"""
import argparse
import json
from pathlib import Path

from rgb_first_body import ROOT, REVISION, sha256
from rgb_source import frame_timestamps


def run(source, output, weights):
    import numpy as np
    import roma
    import torch
    torch.set_num_threads(4)
    result = json.loads((source / 'result.json').read_text())
    if output.exists():
        raise FileExistsError(f'Preserving {output}')
    output.mkdir(parents=True)
    model_file = weights / 'assets/mhr_model.pt'
    if sha256(model_file) != result['model']['files']['assets/mhr_model.pt']:
        raise ValueError('MHR model differs from reconstruction')
    mhr = torch.jit.load(str(model_file), map_location='cuda').eval()
    basis = np.diag([1., -1., -1.]).astype(np.float32)
    rows = []
    for row in result['frames']:
        index = row['local_frame_zero_based']
        file = source / row['frame_file']
        if sha256(file) != row['sha256']:
            raise ValueError(f'Changed source prediction {index}')
        prediction = np.load(file, allow_pickle=False)
        values = [torch.as_tensor(prediction[key], dtype=torch.float32, device='cuda')[None]
                  for key in ['shape_params', 'mhr_model_params', 'expr_params']]
        with torch.inference_mode():
            vertices, state = mhr(*values)
            rotation = roma.unitquat_to_rotmat(state[..., 3:7])[0].cpu().numpy()
        vertices = vertices[0].cpu().numpy() / 100
        joints = state[0, :, :3].cpu().numpy() / 100
        vertices_camera = vertices @ basis + prediction['pred_cam_t']
        vertex_error = float(np.abs(vertices_camera - prediction['vertices_camera_m']).max())
        joint_error = float(np.abs(joints @ basis - prediction['pred_joint_coords']).max())
        if max(vertex_error, joint_error) > 1e-5:
            raise ValueError(f'Final MHR forward differs at {index}: {vertex_error}, {joint_error}')
        camera_rots = basis @ rotation
        det = np.linalg.det(camera_rots)
        ortho_error = float(np.abs(camera_rots.swapaxes(-1, -2) @ camera_rots - np.eye(3)).max())
        if abs(det - 1).max() > 1e-4 or ortho_error > 1e-4:
            raise ValueError('Nonrigid joint frames')
        target = output / f'{index:06d}.npz'
        np.savez_compressed(target,
            final_joint_coords_mhr_m=joints,
            final_joint_coords_camera_m=joints @ basis + prediction['pred_cam_t'],
            final_joint_global_rots_mhr=rotation,
            final_joint_global_rots_camera=camera_rots,
            mhr_to_camera_basis=basis,
            **frame_timestamps(prediction),
        )
        rows.append({'local_frame_zero_based': index, 'source_prediction_sha256': row['sha256'],
                     'final_frame_file': target.name, 'sha256': sha256(target),
                     'max_vertex_agreement_error_m': vertex_error,
                     'max_joint_agreement_error_m': joint_error,
                     'max_rotation_orthogonality_error': ortho_error,
                     'max_before_after_fusion_rotation_difference': float(np.abs(rotation - prediction['pred_global_rots']).max())})
    report = {'status': 'PASS_EXACT_FINAL_MHR_JOINT_FRAMES', 'source': str(source),
              'source_result_sha256': sha256(source / 'result.json'), 'model_sha256': sha256(model_file),
              'joint_count': 127, 'frames': rows,
              'convention': 'rotation maps unchanged MHR local joint axes into stated global axes. Camera rotation = diag(1,-1,-1) @ MHR rotation. Camera position = diag(1,-1,-1) @ MHR position + pred_cam_t. Units metres.',
              'reason': 'External V2D estimator pred_global_rots remains from before final hand fusion. These rotations are re-evaluated from the final exported MHR parameters with exact mesh agreement checked.'}
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'frames': len(rows),
                      'max_vertex_agreement_error_m': max(r['max_vertex_agreement_error_m'] for r in rows),
                      'max_joint_agreement_error_m': max(r['max_joint_agreement_error_m'] for r in rows)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=Path.home() / '.cache/huggingface/hub/models--facebook--sam-3d-body-dinov3/snapshots' / REVISION)
    args = parser.parse_args()
    run(args.source, args.output, args.weights)

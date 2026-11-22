"""CPU-only readback of every archived pose and clock in derived USD scenes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom


def audit(scene):
    scene = Path(scene)
    case = json.loads((scene.parent/'case.json').read_text())
    motion = Path(case['motion_path'])
    before = hashlib.sha256(motion.read_bytes()).hexdigest()
    stage = Usd.Stage.Open(str(scene))
    if stage is None:
        raise ValueError('Cannot open derived scene')
    maximum = 0.0
    checks = 0
    with np.load(motion, allow_pickle=False) as arrays:
        times = arrays['target_times_seconds']
        clock_matches = times.tolist() == case['source_timestamps_s']
        for actor in case['actors']:
            positions = arrays[actor+'_positions_m']
            quaternions = arrays[actor+'_quaternions_wxyz']
            rotations = Rotation.from_quat(
                quaternions[..., [1, 2, 3, 0]].reshape(-1, 4)
            ).as_matrix().reshape(*positions.shape[:-1], 3, 3)
            for index, name in enumerate(arrays[actor+'_link_names'].tolist()):
                prim = stage.GetPrimAtPath(case['actor_prim_paths'][actor][name])
                if not prim:
                    raise ValueError('Missing original link: '+name)
                xf = UsdGeom.Xformable(prim)
                for frame, t in enumerate(times):
                    expected = np.eye(4)
                    expected[:3, :3] = rotations[frame, index]
                    expected[:3, 3] = positions[frame, index]
                    actual = np.asarray(xf.ComputeLocalToWorldTransform(
                        Usd.TimeCode(float(t*case['fps'])))).T
                    if not np.isfinite(actual).all():
                        raise ValueError('Nonfinite source pose: '+name)
                    maximum = max(maximum, float(np.max(abs(actual-expected))))
                    checks += 1
    after = hashlib.sha256(motion.read_bytes()).hexdigest()
    passed = before == after == case['motion_sha256'] and clock_matches and maximum < 1e-6
    return {'number': case['number'], 'source_sha256': before,
            'source_file_unchanged': before == after,
            'source_hash_matches_case': before == case['motion_sha256'],
            'original_timestamps_unchanged': clock_matches,
            'native_frames': len(times), 'all_link_frame_checks': checks,
            'maximum_world_matrix_error': maximum,
            'scope': 'CPU USD native-keyframe readback only; no physics success claim',
            'status': 'PASS' if passed else 'FAIL'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--numbers', type=int, nargs='+')
    args = parser.parse_args()
    results = []
    for row in json.loads((args.scenes/'scene_index.json').read_text()):
        if args.numbers and row['number'] not in args.numbers:
            continue
        result = audit(row['scene'])
        results.append(result)
        print(result['number'], result['status'], result['all_link_frame_checks'], flush=True)
    if not results:
        raise ValueError('No selected scenes; refusing an empty audit')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    if any(r['status'] != 'PASS' for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

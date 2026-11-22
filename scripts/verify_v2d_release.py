"""CPU verification and rescoring of packaged authored contact references."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys


def read(path):
    if path.exists():
        return json.loads(path.read_bytes())
    return json.loads(gzip.decompress(Path(str(path)+'.gz').read_bytes()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    a = p.parse_args()
    root = a.root.resolve()
    sys.path.insert(0, str(root/'scripts'))
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdPhysics
    from interaction_scoring import score, signal, circle_overlap
    from jar_clearance import lid_gap_m
    from object_state_conditions import augment, packet_config
    release = read(root/'motion_player/interaction/release_index.json')
    results = []
    for row in release['rows']:
        folder = root/row['scene']
        spec = read(folder/'scene.json')
        stage = Usd.Stage.Open(str(folder/'initial.usda'))
        assert stage and not stage.GetCompositionErrors(), row['number']
        assert stage.GetMetadata('upAxis') == 'Z' and stage.GetMetadata('metersPerUnit') == 1
        for obj in spec['objects'].values():
            prim = stage.GetPrimAtPath(obj['path'])
            assert prim and prim.HasAPI(UsdPhysics.RigidBodyAPI)
            assert any(c.HasAPI(UsdPhysics.CollisionAPI) for c in Usd.PrimRange(prim))
        outcomes = []
        for tag, expected in [(row['tag'], 'PASS'), (row['negative_tag'], 'FAIL')]:
            assert tag, 'Every published reference must include its negative control'
            record_folder = root/row['output_root']/tag
            record = read(record_folder/'verification.json')
            assert record['scene_sha256'] == hashlib.sha256((folder/'initial.usda').read_bytes()).hexdigest()
            trace = read(record_folder/'trace.json')
            frames = read(record_folder/'measurements.json')
            initial = frames['initial'] if isinstance(frames, dict) else frames[0]
            packet = read(folder/'criteria.json')
            if row['kind'] == 'jar':
                wall = stage.GetPrimAtPath('/World/Objects/jar/Part0')
                radius = float(wall.GetAttribute('xformOp:translate').Get()[0])-float(wall.GetAttribute('xformOp:scale').Get()[0])/2
                lid_radius = float(stage.GetPrimAtPath('/World/Objects/lid/Shape').GetAttribute('radius').Get())
                thread = read(record_folder/'thread.json')
                assert len(trace) == len(thread)
                frames = []
                for f, state in zip(trace, thread):
                    assert abs(f['t']-state['t']) < 1e-6
                    jar, lid = f['objects']['jar'], f['objects']['lid']
                    q = jar['quaternion_wxyz']
                    local = Rotation.from_quat([*q[1:], q[0]]).inv().apply(np.array(lid['position'])-jar['position'])
                    aperture = max(0, 1-circle_overlap(radius, lid_radius, np.linalg.norm(local[:2]))/(math.pi*radius**2))
                    frames.append({'t': f['t'], 'measurements': {
                        'thread_engaged': signal(state['engaged'], '1'),
                        'lid_gap': signal(lid_gap_m(spec,jar,lid), 'm'),
                        'aperture_fraction': signal(float(aperture), '1')}})
            frames, initial = augment(spec, frames, trace, initial)
            packet = packet_config(packet, spec)
            outcome = score(spec, packet['record']['config'], initial, frames)[0]
            assert outcome['outcome'] == expected, (row['number'], tag, outcome)
            outcomes.append({'tag': tag, 'outcome': outcome['outcome']})
        if row['number'] >= 600:
            assert not (folder/'motion.npz').exists(), 'NTU source retarget must remain local'
        results.append({'number': row['number'], 'scene_composition': 'PASS', 'scores': outcomes})
        print('VERIFIED', row['number'], 'positive PASS / no-action FAIL', flush=True)
    assert len(results) == 17 and 154 not in release['published_numbers']
    result = {'status': 'PASS', 'scope': 'CPU composition and unchanged object_state_v1 rescoring of historical measured executions; no new policy/physics execution', 'rows': results}
    output = root/'outputs/v2d_release_verification.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('RELEASE_VERIFIED: 17 authored references', flush=True)


if __name__ == '__main__':
    main()

"""Deliver B10 stepping-in-place (原地踏步) runs into data/isaac/gait3d_b10_stepping.

Layout (everything a reviewer needs to reload, re-score and replay a run):

  assets/G1/                     complete G1 USD set incl. the sensor payload, with provenance and SHA256
  <sample_id>/<attempt>/
    scene.usda                   the run's harness scene; G1 referenced relative to assets/G1
    rest.json                    settled rest pose (joint positions, link poses), leg length, drives, harness
    motion.npz + motion.json     measured joint positions, every link pose, feet and phase per 60 Hz sample
    verification.json ...        task/persona outcomes, events, protocol, bound checker config
    inference/                   Astra requests, responses, receipts and the provenance audit
    replay.mp4, contact_sheet.jpg, render_manifest.json
    checksums.json
  index.json                     per-ID runs and outcomes

Saved evidence is converted, never rerun or rescored. Source Gait3D data is not copied.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT/'shared_desk/assets/vendor'
G1_DIR = VENDOR/'Isaac/Robots/Unitree/G1'
SENSOR = 'configuration/g1_29dof_with_hand_rev_1_0_sensor.usd'
SENSOR_URL = 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Robots/Unitree/G1/'+SENSOR
SENSOR_SHA256 = '6fe3ecff8ef0694ad98abe2640f7bb2cf20ab261d512e14dd5e59059e2c71878'
EPISODE_FILES = ('verification.json', 'autonomous_events.json', 'bound_config.json', 'scorer_input.json', 'scene.json')
RUN_FILES = ('protocol.json', 'execution.json', 'inference_audit.json')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def deliver_assets(out, sensor_file):
    target = out/'assets/G1'
    target.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((VENDOR/'provenance.json').read_text())
    files = []
    for entry in provenance['files']:
        if '/Unitree/G1/' not in entry['path']:
            continue
        relative = entry['path'].split('Unitree/G1/', 1)[1]
        source = G1_DIR/relative
        if sha256(source) != entry['sha256']:
            raise ValueError(f'Vendor G1 file changed: {relative}')
        (target/relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target/relative)
        files.append({'path': relative, 'url': entry['url'], 'sha256': entry['sha256']})
    if sha256(sensor_file) != SENSOR_SHA256:
        raise ValueError('Sensor payload hash differs from the verified download')
    (target/SENSOR).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sensor_file, target/SENSOR)
    files.append({'path': SENSOR, 'url': SENSOR_URL, 'sha256': SENSOR_SHA256,
                  'note': 'Payload referenced by g1.usd but absent from the repository vendor cache; fetched from the same public Isaac 6.0 asset server.'})
    (target/'provenance.json').write_text(json.dumps({'source': provenance['source'], 'license_files': ['shared_desk/assets/vendor/LICENSE.unitree'],
                                                       'entrypoint': 'g1.usd', 'files': files}, indent=2)+'\n')
    shutil.copyfile(VENDOR/'LICENSE.unitree', target/'LICENSE.unitree')
    return target


def motion_arrays(trace):
    bodies = sorted(trace[0]['bodies'])
    phases = sorted({f['phase'] for f in trace})
    return {'t': np.asarray([f['t'] for f in trace], np.float64),
            'phase': np.asarray([phases.index(f['phase']) for f in trace], np.int16),
            'joint_positions_rad': np.asarray([f['joint_positions_rad'] for f in trace], np.float32),
            'link_positions_m': np.asarray([[f['bodies'][b]['position'] for b in bodies] for f in trace], np.float32),
            'link_quaternions_wxyz': np.asarray([[f['bodies'][b]['quaternion_wxyz'] for b in bodies] for f in trace], np.float32),
            'feet_in_pelvis_frame_m': np.asarray([[f['feet']['left'], f['feet']['right']] for f in trace], np.float32)}, bodies, phases


def deliver_run(run, out, asset_dir):
    # Astra trials keep the episode in run/episode; scripted controls are the episode itself.
    episode = run/'episode' if (run/'episode').is_dir() else run
    verification = json.loads((episode/'verification.json').read_text())
    trace = json.loads((episode/'trace.json').read_text())
    target = out/verification['source_sample']['sample_id']/run.name
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    scene = (episode/'initial.usda').read_text()
    reference = os.path.relpath(asset_dir/'g1.usd', target)
    lines = [l for l in scene.splitlines() if 'g1.usd@' in l]
    if len(lines) != 1:
        raise ValueError('Expected exactly one G1 reference in the scene')
    old = lines[0].split('@')[1]
    (target/'scene.usda').write_text(scene.replace('@'+old+'@', '@'+reference+'@'))
    arrays, bodies, phases = motion_arrays(trace)
    np.savez_compressed(target/'motion.npz', **arrays)
    names = verification.get('joint_names', [])
    (target/'motion.json').write_text(json.dumps({'sample_rate_hz': 60, 'physics_rate_hz': 240, 'joint_names': names, 'link_paths': bodies,
                                                  'phases': phases, 'frames': len(trace), 'arrays': {k: list(v.shape) for k, v in arrays.items()},
                                                  'frame': 'world; feet in the measured pelvis frame (x forward, y left, z up)',
                                                  'source_trace_sha256': sha256(episode/'trace.json')}, indent=2)+'\n')
    rest = next(f for f in reversed(trace) if f['phase'] == 'initial_settle')
    spec = json.loads((episode/'scene.json').read_text())
    (target/'rest.json').write_text(json.dumps({
        'definition': 'Measured state after the 1 s initial settle with all joint targets at zero (G1 neutral rest), before any action',
        't': rest['t'], 'joint_names': names, 'joint_positions_rad': rest['joint_positions_rad'],
        'joint_position_targets_rad': [0.]*len(names), 'link_poses': rest['bodies'], 'feet_in_pelvis_frame_m': rest['feet'],
        'measured_leg_length_m': verification.get('measured_leg_length_m'), 'harness': spec['harness'],
        'drive_damping': spec['drive_damping'], 'asset': 'assets/G1/g1.usd'}, indent=2)+'\n')
    for name in EPISODE_FILES:
        if (episode/name).is_file():
            shutil.copyfile(episode/name, target/name)
    for name in RUN_FILES:
        if (run/name).is_file():
            shutil.copyfile(run/name, target/name)
    inference = target/'inference'
    for path in sorted((run/'spool').glob('*/*/*.json')):
        if path.parent.name in ('requests', 'responses'):
            dest = inference/path.parent.name/path.name
            dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, dest)
    for path in sorted((run/'inference').glob('*/invocation.json')):
        dest = inference/'invocations'/(path.parent.name+'.json')
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, dest)
    replay = next((d for d in (run/'replay_pt', run/'replay', Path(str(run)+'_replay')) if (d/'replay.mp4').is_file()), None)
    if replay:
        for name in ('replay.mp4', 'contact_sheet.jpg', 'render_manifest.json'):
            shutil.copyfile(replay/name, target/name)
    checksums = {str(p.relative_to(target)): sha256(p) for p in sorted(target.rglob('*')) if p.is_file()}
    (target/'checksums.json').write_text(json.dumps(checksums, indent=2)+'\n')
    persona = verification.get('persona') or {}
    return {'video_id': verification['clip_id'], 'sample_id': verification['source_sample']['sample_id'], 'attempt': run.name,
            'path': os.path.relpath(target, out), 'persona': verification['parameters']['persona'],
            'persona_kind': 'source_history' if verification['parameters']['persona'] == 'S' else 'designed_not_source',
            'mode': verification['parameters']['mode'], 'astra': verification['parameters']['mode'] == 'astra',
            'task': verification.get('task_outcome'), 'persona_outcome': persona.get('outcome'),
            'persona_distance': persona.get('distance'), 'subtask': verification.get('subtask', 'stepping_in_place'),
            'replay': bool(replay), 'inference_audit': json.loads((run/'inference_audit.json').read_text())['status'] if (run/'inference_audit.json').is_file() else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, nargs='+', required=True, help='Attempt folders holding episode/ (and spool/, inference/, replay*/)')
    p.add_argument('--sensor-payload', type=Path, required=True, help='Verified download of '+SENSOR)
    p.add_argument('--out', type=Path, default=ROOT/'data/isaac/gait3d_b10_stepping')
    a = p.parse_args()
    asset_dir = deliver_assets(a.out, a.sensor_payload)
    index_path = a.out/'index.json'
    index = json.loads(index_path.read_text()) if index_path.is_file() else {'runs': []}
    delivered = [deliver_run(r.resolve(), a.out, asset_dir) for r in a.runs
                 if (r/'episode/trace.json').is_file() or (r/'trace.json').is_file()]
    keep = [r for r in index['runs'] if (r['sample_id'], r['attempt']) not in {(d['sample_id'], d['attempt']) for d in delivered}]
    index = {'subtask': 'stepping_in_place', 'label': 'Stepping in place (原地踏步) on a fixed-pelvis harness; not free walking',
             'asset': 'assets/G1/g1.usd', 'runs': sorted(keep+delivered, key=lambda r: (r['video_id'], r['attempt']))}
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({'delivered': len(delivered), 'total': len(index['runs'])}))


if __name__ == '__main__':
    main()

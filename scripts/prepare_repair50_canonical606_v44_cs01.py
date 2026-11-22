"""Package canonical-size geometry and two explicit finger-inference adapters.

No source arrays, body keys, wrist keys, category labels or clocks are edited.
Physical trials must wait for complete both-hand substep geometry audits.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
from pxr import Usd, UsdGeom, UsdPhysics
import numpy as np

root = Path(__file__).resolve().parents[1]
ram = Path('/dev/shm/robobench_repair50_resume_20261020')
old = Path('/dev/shm/robobench_repair50_20261019')
output = ram / 'canonical606_preparation_v44'
output.mkdir(exist_ok=False)
(output / 'pipeline_snapshot.py').write_bytes(Path(__file__).read_bytes())
cpu = '/home/myid/zl00705/envs/robobench-usd-audit/bin/python'
geometry = ram / 'ball606_canonical_continuation_v39/seed_9'
fit_report = json.loads((geometry / 'report.json').read_text())
assert fit_report['status'] == 'CLEAR_FOUR_SURFACE_GEOMETRY_CANDIDATE'
assert fit_report['is_canonical_radius'] and abs(fit_report['radius_m']-.105) < 1e-10
baseline_path = old / 'bimanual606_inferred_thumb_window_vector_v16/finger_adapter.json'
baseline = json.loads(baseline_path.read_text())
initial = geometry / 'finger_adapter.json'
carry = output / 'carry_derivation'
gap = output / 'gap_derivation'
subprocess.run([cpu, str(root/'scripts/derive_repair50_category_fingers_cs01.py'),
                '--number', '606', '--initial-adapter', str(initial), '--output', str(carry)], check=True)
subprocess.run([cpu, str(root/'scripts/derive_repair50_category_gap_fingers_cs01.py'),
                '--number', '606', '--initial-adapter', str(initial),
                '--preserve-other-fingers', str(baseline_path), '--output', str(gap)], check=True)
adapters = {}
for label, folder in [('carry', carry), ('gap', gap)]:
    adapter = json.loads((folder/'finger_adapter.json').read_text())
    for name, series in baseline['finger_positions_rad'].items():
        if name.startswith('left_'):
            adapter['finger_positions_rad'][name] = series
    assert all(adapter['finger_positions_rad'][name] == series
               for name, series in baseline['finger_positions_rad'].items() if name.startswith('left_'))
    if label == 'gap':
        adapter['categorical_source']['missing_policy'] = 'Offline endpoint interpolation in unobserved right-category gaps; other fingers preserved'
    adapter.update(finger_drive_gain_units='SI_RADIANS', finger_drive_stiffness=50.,
                   finger_drive_damping=.15, articulated_physical_hand=True,
                   dynamic_finger_hands=['right'],
                   authored_finger_contact_material=dict(static_friction=.9, dynamic_friction=.81),
                   mechanical_assumptions='Shared authored G1 hand profile, uncalibrated; 1.4 Nm cap must be supplied to physical runner',
                   source_left_native_references_preserved=True,
                   preserved_left_parent_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                   parent_clearance_is_historical_new_geometry_audit_required=True,
                   physical_success='NOT_VALIDATED')
    path = output / ('physical_' + label + '_fingers.json')
    path.write_text(json.dumps(adapter, indent=2))
    adapters[label] = path
row = next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==606)
scene = output / 'scene/606'
scene.mkdir(parents=True)
stage = Usd.Stage.Open(Usd.Stage.Open(str(geometry/'private_adapted_initial.usdc')).Flatten())
stand = stage.GetPrimAtPath('/World/Supports/equipment_stand')
if stand:
    stand.SetActive(False)  # Ball starts in hand; no hidden holding support.
ball = stage.GetPrimAtPath('/World/Objects/basketball')
sphere = next(p for p in Usd.PrimRange(ball) if p.IsA(UsdGeom.Sphere))
assert abs(float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get())-.105) < 1e-8
assert abs(float(UsdPhysics.MassAPI(ball).GetMassAttr().Get())-.6) < 1e-6
center = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(ball)).T[:3,3]
stage.GetRootLayer().Export(str(scene/'initial.usdc'))
config = root / row['scene'] / 'object_success.json'
assert abs(json.loads(config.read_text())['ball_radius_m']-.105) < 1e-8
shutil.copy2(config, scene/'private_scoring_config.json')
(scene/'fit.json').write_text(json.dumps(dict(number=606,
    objects=[dict(path='/World/Objects/basketball', position_m=center.tolist())],
    numerical_continuation_restored_canonical_size=True, original_radius_m=.105,
    original_mass_kg=.6, source_motion_or_clock_modified=False,
    initial_object_only_fitted=True, hand_adapter_required=True,
    physical_success='NOT_VALIDATED'), indent=2))
wrists = old / 'bimanual606_continuous_wrist_31_35_v20/wrist_adapter.json'
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', LD_LIBRARY_PATH=
           str(root/'work/repair50_sharpa_ik_env/lib/python3.11/site-packages/cmeel.prefix/lib')+
           ':/home/myid/zl00705/envs/sonic-isaac/lib/python3.11/site-packages/cmeel.prefix/lib:/home/myid/zl00705/envs/sonic-isaac/lib')
jobs = []
for label, adapter in adapters.items():
    destination = output / ('geometry_' + label)
    command = [str(root/'work/repair50_sharpa_ik_env/bin/python'),
               str(root/'scripts/audit_repair50_both_hand_substeps_v2_cs01.py'),
               '--number', '606', '--prior', str(wrists), '--warm-start', str(wrists),
               '--fingers', str(adapter), '--output', str(destination)]
    with (output/('geometry_'+label+'.log')).open('wb') as log:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    jobs.append(dict(label=label, pid=process.pid, command=command))
(output/'launch.json').write_text(json.dumps(dict(status='GEOMETRY_AUDITS_RUNNING_NOT_PHYSICAL_ACCEPTANCE',
    source_body_or_wrist_or_clock_modified=False, canonical_radius_and_mass_restored=True, jobs=jobs), indent=2))
print(json.dumps(jobs), flush=True)

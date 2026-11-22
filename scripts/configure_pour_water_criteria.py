"""Correct source/target ownership without modifying any upstream thresholds."""
import json
from pathlib import Path
from pour_water_scoring import bound_water_config
ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'motion_player/task_models/groups/pour_water'
spec=json.loads((folder/'scene.json').read_text())
model=dict(schema_version='pour_water_measurement_v1',particle_count=spec['material_model']['count'],
           particle_volume_ml=spec['material_model']['particle_volume_ml'],initial_amount_ml=200.,
           particle_identity='Stable authored particle index; particle creation/destruction forbidden',
           calibration='Equal-volume declared PBD mass/volume; geometric counting validated separately',
           vessels={n:dict(wall_count=24,inner_apothem_m=r,inner_bottom_z_m=.006,rim_z_m=h)
                    for n,r,h in [('pitcher',.072,.21),('receiving_cup',.044,.12)]})
(folder/'water_measurement.json').write_text(json.dumps(model,indent=2)+'\n',newline='\n')
for number in [120,159]:
    file=ROOT/f'motion_player/task_models/clips/{number}/criteria_binding.json'
    binding=json.loads(file.read_text());config=bound_water_config(binding)
    binding.update(bound_config=config,status='OBJECT_SCORER_AVAILABLE',
                   evaluator='scripts/pour_water_scoring.py',thresholds_unchanged=True,
                   measurement_model='motion_player/task_models/groups/pour_water/water_measurement.json',
                   physical_source_paths=['/World/Objects/pitcher'],
                   binding_fix='Source pitcher_volume now owned by pitcher; cup signals owned by receiving_cup; spill owned by water_inventory',
                   task_outcome='NOT_EVALUABLE')
    source_fixture=folder/'source_locked'/str(number)/'fixture.json'
    if source_fixture.exists():
        binding.update(source_locked_fixture=source_fixture.relative_to(ROOT).as_posix(),
                       source_locked_target_paths=['/World/SourceSceneCandidate/Objects/receiving_cup'],
                       source_locked_source_paths=['/World/SourceSceneCandidate/Objects/pitcher'],
                       source_locked_evidence='reports/source_pour_20261017/summary.json',
                       source_locked_scope='Original-motion kinematic contact fixture; autonomous and shared-scene persona success unvalidated')
    file.write_text(json.dumps(binding,indent=2)+'\n',newline='\n')
    (folder/f'object_success_{number}.json').write_text(json.dumps(config,indent=2)+'\n',newline='\n')
print('Pour water owners corrected for 120 and 159; thresholds unchanged')
path=ROOT/'motion_player/task_models/criteria_bindings.json'
bindings=json.loads(path.read_text())
for row in bindings['bindings']:
    if row['number'] in [120,159]:row['status']='OBJECT_SCORER_AVAILABLE'
path.write_text(json.dumps(bindings,indent=2)+'\n',newline='\n')
index_path=ROOT/'motion_player/task_models/index.json'
if index_path.exists():
    index=json.loads(index_path.read_text())
    for row in index['samples']:
        if row['number'] in [120,159] and (folder/'source_locked'/str(row['number'])/'fixture.json').exists():
            row.update(source_locked_fixture=f"motion_player/task_models/groups/pour_water/source_locked/{row['number']}/fixture.json",
                       source_locked_evidence='reports/source_pour_20261017/summary.json',
                       source_locked_scope='Clip-specific original-motion kinematic contact fixture')
    for group in index['groups']:
        if group['task_group']=='pour_water':group['source_locked_variant_numbers']=[120,159]
    index_path.write_text(json.dumps(index,indent=2)+'\n',newline='\n')

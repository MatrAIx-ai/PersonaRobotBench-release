"""Freeze an opt-in experiment without changing a driver used by live batches."""
from pathlib import Path
import difflib,hashlib,json

root=Path(__file__).resolve().parents[1]
source=root/'scripts/measure_repair50_arctic_contact_isaac.py'
target=root/'scripts/measure_repair50_arctic_passive_brake_experiment_isaac.py'
text=source.read_text();original=text
anchor='a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)'
assert text.count(anchor)==1
text=text.replace(anchor,"p.add_argument('--passive-gravity-brake',action='store_true',help='Separate authored passive hinge variant, not captured-object calibration')\n"+anchor+"\nassert not a.passive_gravity_brake or (a.author_object_dynamics and a.passive_hinge_friction is None and not a.laptop_grip_rail_mm)")
anchor='        if a.passive_hinge_friction is not None:'
assert text.count(anchor)==1
insert="""        if a.passive_gravity_brake:
            from repair50_passive_hinge_brake import configure as configure_passive_brake
            brake=configure_passive_brake(joint,author_links['top'],float(author_joint.find('limit').get('effort')))
            helper=Path(__file__).with_name('repair50_passive_hinge_brake.py')
            (a.output/'passive_hinge_helper_snapshot.py').write_bytes(helper.read_bytes())
            report['authored_passive_hinge_brake']=brake
"""
text=text.replace(anchor,insert+anchor)
assert hashlib.sha256(source.read_bytes()).hexdigest()==hashlib.sha256(original.encode()).hexdigest()
assert not target.exists();target.write_text(text)
report=root/'reports/repair50_20261019/passive_hinge_experiment_generation.json'
report.write_text(json.dumps(dict(baseline_driver=str(source),baseline_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    experiment_driver=str(target),experiment_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    baseline_modified=False,robot_reference_edits=False,source_arrays_or_clocks_edited=False,
    mandatory_playback_opt_in_argument='--passive-gravity-brake'),indent=2))
report.with_suffix('.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile=source.name,tofile=target.name)))
print(target)

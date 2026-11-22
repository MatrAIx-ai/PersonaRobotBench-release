"""Derive an opt-in object-mechanics experiment, retaining the source driver."""
from pathlib import Path
import argparse,hashlib,json,ast,difflib

p=argparse.ArgumentParser();p.add_argument('--scripts',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
base=a.scripts/'measure_repair50_arctic_contact_v4_isaac.py'
target=a.scripts/'measure_repair50_arctic_return_hinge_isaac.py'
assert not target.exists() and not a.output.exists()
original=base.read_text();text=original
needle='a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)'
assert text.count(needle)==1
text=text.replace(needle,"p.add_argument('--passive-return-hinge',action='store_true',help='Separate authored passive zero-rest spring, not captured-object calibration')\n"+needle+"\nassert not a.passive_return_hinge or (a.author_object_dynamics and a.passive_hinge_friction is None and not a.laptop_grip_rail_mm)")
needle='        if a.passive_hinge_friction is not None:'
assert text.count(needle)==1
block="""        if a.passive_return_hinge:
            assert object_class=='laptop','First experiment is explicitly limited to laptop variants'
            from arctic_passive_return_hinge import configure as configure_return_hinge
            report['authored_passive_return_hinge']=configure_return_hinge(joint,author_links['top'],float(author_joint.find('limit').get('effort')))
            helper=Path(__file__).with_name('arctic_passive_return_hinge.py')
            (a.output/'passive_return_hinge_helper_snapshot.py').write_bytes(helper.read_bytes())
            report['author_object_dynamics'].update(passive_damping_only=False,passive_spring_and_damping=True)
"""
text=text.replace(needle,block+needle)
ast.parse(text);target.write_text(text)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
patch=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile=base.name,tofile=target.name))
a.output.write_text(json.dumps(dict(base_sha256=sha(base),derived_sha256=sha(target),patch=patch,
    source_driver_unchanged=True,source_arrays_or_timestamps_modified=False),indent=2))
print(json.dumps(dict(status='DERIVED_OPT_IN_PASSIVE_OBJECT_VARIANT',driver=str(target),sha256=sha(target))))

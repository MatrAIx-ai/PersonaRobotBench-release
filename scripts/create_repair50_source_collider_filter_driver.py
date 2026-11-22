"""Generate a collider-scoped source-model parity experiment."""
from pathlib import Path
import argparse,json,hashlib,ast,difflib
p=argparse.ArgumentParser();p.add_argument('--scripts',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
base=a.scripts/'measure_repair50_arctic_contact_v4_isaac.py';target=a.scripts/'measure_repair50_arctic_source_colliders_isaac.py'
assert not target.exists() and not a.output.exists()
original=base.read_text();text=original
needle='a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)'
assert text.count(needle)==1
text=text.replace(needle,"p.add_argument('--source-hand-collider-filters',action='store_true',help='Pinned source body pairs mapped only to owned collider prims')\n"+needle+"\nassert not a.source_hand_collider_filters or a.articulated_source_fingers")
needle='    controlled_paths=list(wrist_proxies) if wrist_proxies else [path for path in paths if path not in finger_paths]'
assert text.count(needle)==1
block="""    if a.source_hand_collider_filters:
        from arctic_source_hand_collider_filters import configure as configure_source_colliders
        report['source_hand_collider_filters']=configure_source_colliders(stage,metadata,r)
        for filename in ('arctic_source_hand_collider_filters.py','arctic_source_hand_pair_filters.py'):
            helper=Path(__file__).with_name(filename)
            (a.output/(filename+'.snapshot')).write_bytes(helper.read_bytes())
"""
text=text.replace(needle,block+needle);ast.parse(text);target.write_text(text)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a.output.write_text(json.dumps(dict(base_sha256=sha(base),derived_sha256=sha(target),source_driver_unchanged=True,
 patch=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile=base.name,tofile=target.name))),indent=2))
print(json.dumps(dict(status='DERIVED_COLLIDER_SCOPED_SOURCE_FILTER_ADAPTER',sha256=sha(target))))

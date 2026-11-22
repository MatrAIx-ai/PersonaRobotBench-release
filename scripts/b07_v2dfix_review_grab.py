"""Re-run frozen465/457 CPU reviews into a fresh file, preserving all originals.

Only the review output destination is redirected. Frozen scoring, data inputs,
initialization diagnostics and every acceptance decision remain unchanged.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--id',type=int,choices=(457,465),required=True)
    p.add_argument('--kind',choices=('measurement','triple'),required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    receipt=a.output.with_name(a.output.name+'.routing.json')
    if a.output.exists()or receipt.exists():raise ValueError('Fresh output and routing receipt required')
    if a.kind=='triple':name=f'b07_v2dfix_grab{a.id}_triple.py';expected='scoped_physical_triple_review.private.json'
    else:
        name='b07_v2dfix_control_grab457_assess.py'if a.id==457 else'b07_v2dfix_grab465_assess.py'
        expected='frozen_measurement_review.private.json'
    source=root/'scripts'/name;before=sha(source)
    spec=importlib.util.spec_from_file_location('b07_frozen_review_redirect',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    original_save=module.c.save;writes=[]
    def save(path,value):
        if Path(path).name!=expected or writes:raise ValueError('Unexpected frozen helper output')
        if Path(path).resolve()==a.output.resolve():raise ValueError('Cannot overwrite original review')
        a.output.parent.mkdir(parents=True,exist_ok=True)
        original_save(a.output,value);writes.append(str(path))
    module.c.save=save
    try:module.main()
    finally:module.c.save=original_save
    if len(writes)!=1 or sha(source)!=before:raise ValueError('Review/source routing incomplete')
    receipt.write_text(json.dumps(dict(schema='b07_v2dfix_frozen_review_output_redirect.v1',id=a.id,kind=a.kind,
        source_helper_sha256=before,original_destination_preserved=writes[0],fresh_output=str(a.output),
        fresh_output_sha256=sha(a.output),only_output_destination_redirected=True,
        SDK_started=False,model_calls=0,physics_steps=0,producer_sha256=sha(__file__)),indent=2)+'\n')
    print(json.dumps(dict(fresh_output=str(a.output),sha256=sha(a.output),SDK_started=False)))


if __name__=='__main__':main()

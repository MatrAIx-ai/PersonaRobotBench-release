"""Strict own-source template gate before the unchanged raw tap measurement audit."""
import argparse
import json
from pathlib import Path
import native_tap_close_source_equivalence as eq
from audit_native_tap521 import audit_measurements


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--clip',type=int,choices=eq.TARGETS,required=True)
    a=p.parse_args();job=a.evidence.resolve().parent;prepared,_=eq.verify_job(job,number=a.clip)
    result=audit_measurements(a.evidence,eq.source_for(a.clip),eq.FAMILY,521)
    with a.out.open('x')as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')
    print(json.dumps(dict(status=result['status'],checks=result['checks'])))


if __name__=='__main__':main()

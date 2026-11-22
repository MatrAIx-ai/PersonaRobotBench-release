#!/usr/bin/env python3
"""Run one zero-model ARCTIC control under memory and wall limits; write its receipt.

Haodi's guard wrapper and the candidate 183 plan exist only on his machine, so B05
uses this reimplementation and inherits no evidence from them. The receipt carries
the fields arctic_astra_run.verify_controls checks. A clean exit here is process
health only; outcomes come from the unchanged checker and quality gate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
GIB=1024**3


def meminfo_available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable is unavailable')


def group_rss(pgid):
    total=0
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit():continue
        try:
            fields=(folder/'stat').read_text().rsplit(')',1)[1].split()
            if int(fields[2])!=pgid or fields[0]=='Z':continue
            total+=next(int(s.split()[1])*1024 for s in (folder/'status').read_text().splitlines() if s.startswith('VmRSS:'))
        except (OSError,ValueError,StopIteration,IndexError):
            continue  # Raced a process exit.
    return total


def stop_group(pgid,grace=5.):
    for sig,wait in ((signal.SIGTERM,grace),(signal.SIGKILL,2.)):
        try:os.killpg(pgid,sig)
        except ProcessLookupError:return
        end=time.monotonic()+wait
        while time.monotonic()<end:
            if not group_rss(pgid):return
            time.sleep(.1)


def run(command,*,receipt,wall_s,max_group_rss_bytes,admit_available_bytes,min_available_bytes,poll_s=.25,log=None):
    receipt=Path(receipt)
    if receipt.exists():raise SystemExit('Use a fresh receipt path: '+str(receipt))
    if not command:raise SystemExit('A child command is required')
    limits=dict(admit_available_bytes=admit_available_bytes,min_available_bytes=min_available_bytes,
                max_group_rss_bytes=max_group_rss_bytes,wall_s=wall_s)
    result=dict(schema_version='arctic.b05_control_guard/1',status='refused',child_exit_code=None,stop_reason=None,
                model_calls_allowed=0,limits=limits,peak_group_rss_bytes=0,min_available_bytes_seen=None,wall_s=0.,
                command=[str(c) for c in command],started_at_utc=datetime.now(timezone.utc).isoformat(),
                implementation='B05 reimplementation; no evidence inherited from any other guard')
    free=meminfo_available()
    result['min_available_bytes_seen']=free
    if free<admit_available_bytes:
        result['stop_reason']='host_available_below_admission'
    else:
        start=time.monotonic()
        output=open(log,'x') if log else None
        try:
            child=subprocess.Popen(result['command'],stdout=output,stderr=subprocess.STDOUT if output else None,start_new_session=True)
            while child.poll() is None:
                free=meminfo_available();rss=group_rss(child.pid);elapsed=time.monotonic()-start
                result['peak_group_rss_bytes']=max(result['peak_group_rss_bytes'],rss)
                result['min_available_bytes_seen']=min(result['min_available_bytes_seen'],free)
                reason=('host_available_below_floor' if free<min_available_bytes else
                        'group_rss_above_cap' if rss>max_group_rss_bytes else
                        'wall_timeout' if elapsed>=wall_s else None)
                if reason:
                    result['stop_reason']=reason
                    stop_group(child.pid)
                    break
                time.sleep(poll_s)
            child.wait()
            stop_group(child.pid,grace=2.)  # Any surviving descendants of an exited worker.
            result.update(status='exited' if result['stop_reason'] is None else 'stopped',
                          child_exit_code=child.returncode,wall_s=time.monotonic()-start)
        finally:
            if output:output.close()
    result['finished_at_utc']=datetime.now(timezone.utc).isoformat()
    with receipt.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--log',type=Path)
    p.add_argument('--wall-s',type=float,default=600.)
    p.add_argument('--max-group-rss-gib',type=float,default=3.)
    p.add_argument('--admit-available-gib',type=float,default=4.5)
    p.add_argument('--min-available-gib',type=float,default=1.5)
    p.add_argument('command',nargs=argparse.REMAINDER)
    args=p.parse_args()
    command=args.command[1:] if args.command[:1]==['--'] else args.command
    result=run(command,receipt=args.receipt,wall_s=args.wall_s,max_group_rss_bytes=int(args.max_group_rss_gib*GIB),
               admit_available_bytes=int(args.admit_available_gib*GIB),min_available_bytes=int(args.min_available_gib*GIB),
               log=args.log)
    print(json.dumps({k:result[k] for k in ('status','child_exit_code','stop_reason','peak_group_rss_bytes','wall_s')}))
    return 0 if result['status']=='exited' and result['child_exit_code']==0 else 1


if __name__=='__main__':raise SystemExit(main())

"""Atomic master state updates, serialized independently from GPU ownership."""
import json,fcntl,os
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/full_plan_20261022'
def write(path,value):
 path=Path(path);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False));tmp.replace(path)
def update(**fields):
 with (BASE/'state.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);p=BASE/'progress.json';d=json.loads(p.read_text());d.update(fields,heartbeatUTC=datetime.now(timezone.utc).isoformat(),terminal_status=False);write(p,d)
def record(number,**fields):
 with (BASE/'state.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);p=BASE/'ledger.json';d=json.loads(p.read_text());d['records'][str(number)].update(fields);write(p,d)

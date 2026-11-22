"""Run one simulator process with measured host-memory guards; label precedes the command."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
label=sys.argv[1];cmd=sys.argv[2:]
out=root/'outputs/repair_integration_20261017';out.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env.update(MALLOC_ARENA_MAX='2',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
def rss_tree(pid):
    try:
        status=dict(line.split(':',1) for line in Path(f'/proc/{pid}/status').read_text().splitlines() if ':' in line)
        own=int(status.get('VmRSS','0 kB').split()[0])*1024
        children=Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
        return own+sum(rss_tree(int(p)) for p in children)
    except (OSError,ValueError):return 0
max_rss=int(6.5*1024**3);min_available=3*1024**3;peak=0;min_seen=10**20;reason=None
started=time.time()
with (out/f'{label}.log').open('w') as log:
    process=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    while process.poll() is None:
        rss=rss_tree(process.pid);peak=max(peak,rss)
        mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
        available=mem['MemAvailable'];min_seen=min(min_seen,available)
        if rss>max_rss:reason='process_tree_rss_limit'
        elif available<min_available:reason='host_available_memory_limit'
        elif time.time()-started>900:reason='wall_time_limit'
        if reason:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            break
        time.sleep(.1)
    code=process.wait()
report={'command':cmd,'returncode':code,'stop_reason':reason,'peak_rss_bytes':peak,'min_host_available_bytes':min_seen,'max_rss_bytes':max_rss,'min_host_available_bytes_limit':min_available,'wall_time_s':round(time.time()-started,2)}
(out/f'{label}.resources.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
raise SystemExit(75 if reason else code)

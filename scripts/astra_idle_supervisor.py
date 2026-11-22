"""Record an explicit OS pause of an idle API worker during slow rendering.

This supervisor never reads/writes actions, sensor arrays, simulator state or
scoring inputs. It resumes the same worker once the recorder writes its next
request. The original worker then processes that request normally. This is an
operator scheduling workaround, not a change to policy or simulated time.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('run', type=Path)
p.add_argument('--parent-pid', type=int, required=True)
p.add_argument('--next-index', type=int, default=2)
a = p.parse_args()
run = a.run.resolve()
exchange = run / 'exchange'
target = exchange / f'request_{a.next_index:03d}.json'
log = run / 'operator_scheduling.json'
if log.exists():
    raise SystemExit('Choose an unsupervised recording')
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
record = {'scope': 'Explicit OS scheduling only; same original live worker, requests, sensor inputs and physics.',
          'supervisor_sha256': sha(__file__), 'parent_pid': a.parent_pid,
          'next_request': target.name, 'events': []}
pid = None
paused = False
identity = None

def event(kind, **fields):
    record['events'].append({'event': kind, 'utc': datetime.now(timezone.utc).isoformat(),
                             'monotonic_s': time.monotonic(), **fields})
    temporary = log.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(log)
    print(kind, flush=True)

def same_worker():
    try:
        return Path(f'/proc/{pid}/stat').read_text().split()[21] == identity
    except FileNotFoundError:
        return False

try:
    event('supervisor_started')
    deadline = time.monotonic() + 7200
    while not target.exists():
        if not Path(f'/proc/{a.parent_pid}').exists() or time.monotonic() >= deadline:
            raise RuntimeError('Recorder ended or scheduling guard exceeded two hours')
        if pid is None:
            children = Path(f'/proc/{a.parent_pid}/task/{a.parent_pid}/children').read_text().split()
            for candidate in children:
                try:
                    argv = Path(f'/proc/{candidate}/cmdline').read_bytes().split(b'\0')
                    if any(x.endswith(b'/astra_manipulation_worker.py') for x in argv) and str(exchange).encode() in argv:
                        pid = int(candidate)
                        identity = Path(f'/proc/{pid}/stat').read_text().split()[21]
                        record['worker_pid'] = pid
                        record['worker_start_ticks'] = identity
                        record['worker_argv'] = [x.decode() for x in argv if x]
                        break
                except FileNotFoundError:
                    continue
        if pid is not None and not same_worker():
            raise RuntimeError('Original worker exited')
        state_path = exchange / 'worker_status.json'
        if pid is not None and not paused and state_path.exists():
            state = json.loads(state_path.read_text())
            channel = Path(f'/proc/{pid}/wchan').read_text().strip()
            previous = exchange / f'response_{a.next_index - 1:03d}.json'
            if state.get('status') == 'waiting' and state.get('completed_inferences') == a.next_index and previous.exists() and channel == 'hrtimer_nanosleep':
                event('idle_polling_confirmed', worker_status=state, wait_channel=channel,
                      previous_response_sha256=sha(previous))
                # Verify the polling sleep again immediately before the signal.
                if Path(f'/proc/{pid}/wchan').read_text().strip() != 'hrtimer_nanosleep':
                    continue
                os.kill(pid, signal.SIGSTOP)
                paused = True
                event('worker_sigstop', signal='SIGSTOP')
        time.sleep(.2)
    if paused:
        request = json.loads(target.read_text())
        observation = Path(request['observation_npz'])
        event('recorder_request_ready', request_sha256=sha(target), observation_sha256=sha(observation),
              sensor_directory=str(observation.parent.relative_to(run)),
              registered_depth_sha256=sha(observation.parent / 'depth_m.npy'),
              camera_calibration_sha256=sha(observation.parent / 'camera.json'))
        if not same_worker():
            raise RuntimeError('Original worker exited before resume')
        os.kill(pid, signal.SIGCONT)
        paused = False
        event('worker_sigcont', signal='SIGCONT')
    else:
        event('next_request_arrived_without_pause')
except Exception as error:
    event('supervisor_error', error_type=type(error).__name__, message=str(error))
    raise
finally:
    if paused and same_worker():
        os.kill(pid, signal.SIGCONT)
        event('cleanup_sigcont', signal='SIGCONT')

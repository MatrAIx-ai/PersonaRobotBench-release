"""Bounded network retries and immutable atomic policy-packet publication.

Only SSH/SCP file operations retry. Model inference and physics never do.
Authentication/host-key errors and differing retained payloads fail closed.
"""
import subprocess
import sys
import time
from pathlib import Path


class RelayTransportUnavailable(RuntimeError):
    pass


def run_transport(args,*,timeout=30,retry_seconds=180):
    if not args or Path(str(args[0])).name.lower() not in ('ssh','ssh.exe','scp','scp.exe'):
        raise ValueError('Only SSH/SCP transport operations may retry')
    deadline=time.monotonic()+retry_seconds;attempt=0
    network=('could not resolve hostname','connection timed out','connection reset',
        'connection closed','connection refused','no route to host','network is unreachable',
        'broken pipe','lost connection','connection aborted')
    while True:
        error=None
        try:
            result=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)
            message=(result.stderr or '').lower()
            # Never retry an authentication/trust rejection, even if accompanied
            # by a generic "connection closed" footer.
            fatal=any(v in message for v in ('permission denied','host key verification failed',
                'remote host identification has changed','authentication failed'))
            if result.returncode==0 or fatal or not any(v in message for v in network):return result
        except subprocess.TimeoutExpired as exc:
            error=exc
        remaining=deadline-time.monotonic()
        if remaining<=0:
            raise RelayTransportUnavailable('SSH/SCP network retry budget exhausted; retain calls and inspect existing episode') from error
        attempt+=1;delay=min(10.,2.**min(attempt-1,4),remaining)
        print(f'SSH/SCP transport retry {attempt} in {delay:g}s; model/physics not restarted',file=sys.stderr,flush=True)
        time.sleep(delay)


def atomic_finalize_code(temporary,destination,digest):
    """Recognize a successful rename whose SSH reply was lost, without changes."""
    return ('import hashlib,os\nfrom pathlib import Path\n'
        +f'temporary=Path({str(temporary)!r});destination=Path({str(destination)!r});expected={digest!r}\n'
        +'sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()\n'
        +'if temporary.is_symlink() or destination.is_symlink():raise RuntimeError("Relay symlink refused")\n'
        +'if destination.exists() and sha(destination)!=expected:raise RuntimeError("Existing relay payload differs")\n'
        +'if temporary.exists():\n'
        +' if sha(temporary)!=expected:raise RuntimeError("Temporary relay payload differs")\n'
        +' os.replace(temporary,destination)\n'
        +'elif not destination.is_file() or sha(destination)!=expected:raise RuntimeError("Relay payload missing")\n')

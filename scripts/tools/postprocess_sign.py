"""Audit the Astra episode's inference provenance, then render its measured replay (frozen job scripts).

usage: postprocess_sign.py <run dir> [label] [--current-renderer]
--current-renderer renders with the worktree's scripts/components_sign_humanoid_render.py instead of the job's frozen copy
(display only: the renderer records its own sha256 in render_manifest.json; the audit always uses the frozen scripts).
"""
from pathlib import Path
import subprocess, sys, json, os
# Resolve a caller-supplied relative run before switching to the checkout root.
_root = Path(__file__).resolve().parents[2]
_run_args = [i for i, value in enumerate(sys.argv[1:], 1) if value != '--current-renderer']
if not _run_args:
    raise SystemExit('usage: postprocess_sign.py <run dir> [label] [--current-renderer]')
sys.argv[_run_args[0]] = str(Path(sys.argv[_run_args[0]]).resolve())
os.chdir(_root)
sys.path.insert(0, str(Path.cwd() / 'scripts'))
from components_runtime import resolve_runtime
current = '--current-renderer' in sys.argv
args = [x for x in sys.argv[1:] if x != '--current-renderer']
run = Path(args[0]).resolve()
label = args[1] if len(args) > 1 else 'G1 + Sharpa WLASL YES components; full ASL and source persona are unvalidated.'
job = run / 'job'
renderer = Path.cwd() / 'scripts/components_sign_humanoid_render.py' if current else job / 'scripts/components_sign_humanoid_render.py'
runtime = resolve_runtime(Path.cwd())
environment = runtime.environment(job)
audit = subprocess.run([str(runtime.python), str(job / 'scripts/audit_component_inference.py'),
    '--report', str(run / 'episode/verification.json'), '--events', str(run / 'episode/autonomous_events.json'),
    '--spool', str(run / 'spool'), '--inference', str(run / 'inference'), '--out', str(run / 'full_inference_audit.json')],
    env=environment)
print('audit exit', audit.returncode, flush=True)
with runtime.lock():
    render = subprocess.run(runtime.command([str(renderer), '--run', str(run / 'episode'),
        '--out', str(run / 'render_humanoid'), '--label', label]),
        env=environment)
# The renderer's exit status alone is not trusted: a render is done only when it wrote its manifest (an Isaac fast shutdown
# once reported exit 0 after an error and left an empty replay).
manifest = run / 'render_humanoid' / 'render_manifest.json'
rendered = manifest.exists() and json.loads(manifest.read_text()).get('status') == 'PASS'
print('render exit', render.returncode, '| manifest', 'PASS' if rendered else 'missing: render failed', flush=True)
sys.exit(audit.returncode or render.returncode or (0 if rendered else 1))

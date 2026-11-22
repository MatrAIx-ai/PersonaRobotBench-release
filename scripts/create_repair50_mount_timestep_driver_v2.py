"""Frozen timestep convergence probe, preserving original native references."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
base=root/'scripts/validate_repair50_mount_convergence_v1_isaac.py'
target=root/'scripts/validate_repair50_mount_timestep_v2_isaac.py'
text=base.read_text(encoding='utf-8')
changes=[("a=p.parse_args();","p.add_argument('--physics-hz',type=int,choices=[240,960],default=240);a=p.parse_args();"),
    ('   dt=1/240;world=World(', '   dt=1/a.physics_hz;world=World('),
    ("scope='Numerical convergence diagnostic; targets, drive gains and object unchanged'", "scope='Numerical timestep/iteration convergence diagnostic; source keys and timestamps, targets, drive gains and object unchanged',physics_hz=a.physics_hz")]
for old,new in changes:
    assert text.count(old)==1,(old,text.count(old));text=text.replace(old,new)
compile(text,str(target),'exec');target.write_text(text,encoding='utf-8',newline='\n')
print(json.dumps(dict(baseline_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),derived_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_edits=False,changes=['optional smaller physical substep preserving native keys/clocks','record physics_hz']),indent=2))

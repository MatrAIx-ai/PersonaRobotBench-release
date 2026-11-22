"""Opt-in numerical convergence probes through unchanged source keyframes."""
from pathlib import Path
import argparse,json,hashlib,ast,difflib
p=argparse.ArgumentParser();p.add_argument('--scripts',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
base=a.scripts/'measure_repair50_arctic_runtime_dofs_isaac.py'
target=a.scripts/'measure_repair50_arctic_solver_probe_isaac.py'
assert not target.exists() and not a.output.exists()
original=base.read_text();text=original
needle='a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)'
assert text.count(needle)==1
arguments="""p.add_argument('--physics-hz',type=int,choices=[240,480,960],default=240)
p.add_argument('--solver-position-iterations',type=int)
p.add_argument('--solver-velocity-iterations',type=int)
"""
text=text.replace(needle,arguments+needle+"\nassert (a.solver_position_iterations is None)==(a.solver_velocity_iterations is None)\nassert a.solver_position_iterations is None or (16<=a.solver_position_iterations<=128 and 4<=a.solver_velocity_iterations<=64)")
assert text.count('World(physics_dt=1/240,')==1
text=text.replace('World(physics_dt=1/240,','World(physics_dt=1/a.physics_hz,')
assert text.count('step=min(1/240,end-clock)')==1
text=text.replace('step=min(1/240,end-clock)','step=min(1/a.physics_hz,end-clock)')
needle="    stage.Flatten().Export(str(a.output/'private_physical_initial.usdc'))"
assert text.count(needle)==1
block="""    report['numerical_solver_probe']={'physics_hz':a.physics_hz,'source_keyframes_and_native_times_unchanged':True,
        'position_iterations':a.solver_position_iterations,'velocity_iterations':a.solver_velocity_iterations,
        'scope':'Numerical settings only; original references, mass, gains and torque limits retained'}
    if a.solver_position_iterations is not None:
        roots=[]
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                api=PhysxSchema.PhysxArticulationAPI.Apply(prim)
                api.CreateSolverPositionIterationCountAttr(a.solver_position_iterations)
                api.CreateSolverVelocityIterationCountAttr(a.solver_velocity_iterations)
                roots.append(str(prim.GetPath()))
        assert len(roots)==3
        report['numerical_solver_probe']['modified_articulation_roots']=roots
"""
text=text.replace(needle,block+needle);ast.parse(text);target.write_text(text)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a.output.write_text(json.dumps(dict(base_sha256=sha(base),derived_sha256=sha(target),
    source_arrays_or_timestamps_modified=False,default_numerical_settings_unchanged=True,
    patch=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile=base.name,tofile=target.name))),indent=2))
print(json.dumps(dict(status='NUMERICAL_CONVERGENCE_PROBE_DERIVED',sha256=sha(target))))

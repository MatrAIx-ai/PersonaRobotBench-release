"""Read-only signed patch/force balance and limited measured-budget diagnostic."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog

ram=Path('/dev/shm/robobench_repair50_20261019');rows=[]
for control in ['source','held']:
    d=ram/f'grip607_contact_patches240_{control}_v4'
    result=json.loads((d/'report.json').read_text())['samples'][0]
    trace_path=d/'607/private_object_trace.npz';patch_path=d/'607/private_contact_patches.json'
    z=np.load(trace_path,allow_pickle=False);patches=json.loads(patch_path.read_text())
    baseline=np.load(ram/f'grip607_downstroke_cap14_k50_{control}_v1/607/private_object_trace.npz',allow_pickle=False)
    assert len(patches['frames'])==len(z['time'])
    dyn=result['initial_object_dynamics']['basketball'];mass=float(dyn['runtime_mass_kg'][0]);inertia=np.array(dyn['runtime_inertia_tensor'][0]).reshape(3,3)
    assert np.allclose(inertia,np.eye(3)*inertia[0,0])
    t=z['time'];dt=np.diff(t,prepend=0.)
    initial_v=np.array(dyn['linear_velocity_m_s']);initial_w=np.array(dyn['angular_velocity_rad_s'])
    v=z['linear_velocity'][:,0];omega=z['angular_velocity'][:,0]
    required_force=mass*(np.diff(v,axis=0,prepend=initial_v[None,:])/dt[:,None]+[0,0,9.81])
    required_torque=inertia[0,0]*np.diff(omega,axis=0,prepend=initial_w[None,:])/dt[:,None]
    force_errors=[];torque_errors=[];normal_errors=[];snapshots=[]
    selected={int(np.argmin(abs(t-target))) for target in [.25,.2958333,.3,.3041667,.3083333,.3125,.3166667,.3291667,.3333333,.3416667,.35]}
    for i,frame in enumerate(patches['frames']):
        obj=frame['objects']['basketball'];normal_sum=np.zeros(3);friction_sum=np.zeros(3);torque=np.zeros(3);center=z['position'][i,0];contacts=[]
        matrix=np.array(obj['force_matrix_world_N']);reconstructed=np.zeros_like(matrix)
        for patch in obj['patches']:
            nf=np.array(patch['normal_force_N']);n=np.array(patch['normal_world']).reshape(-1,3);point=np.array(patch['point_world_m']).reshape(-1,3)
            normal=n*nf[:,None];ff=np.array(patch['friction_force_world_N']).reshape(-1,3);fp=np.array(patch['friction_point_world_m']).reshape(-1,3)
            reconstructed[patch['sensor_row'],patch['filter_index']]+=normal.sum(0)
            normal_sum+=normal.sum(0);friction_sum+=ff.sum(0)
            torque+=np.cross(point-center,normal).sum(0)+np.cross(fp-center,ff).sum(0)
            for force,direction,p in zip(nf,n,point):
                if abs(force)>1e-5:contacts.append((float(abs(force)),direction*np.sign(force),p))
        normal_errors.append(float(np.linalg.norm(matrix-reconstructed)))
        force_errors.append(float(np.linalg.norm(normal_sum+friction_sum-required_force[i])))
        torque_errors.append(float(np.linalg.norm(torque-required_torque[i])))
        if i not in selected:continue
        # Coulomb polygon at actual normal load; not drive-limited feasibility.
        columns=[];owners=[]
        for j,(budget,n,p) in enumerate(contacts):
            u=np.cross(n,np.eye(3)[np.argmin(abs(n))]);u/=np.linalg.norm(u);vv=np.cross(n,u)
            for theta in np.linspace(0,2*np.pi,16,endpoint=False):
                f=n+.81*(np.cos(theta)*u+np.sin(theta)*vv)
                columns.append(np.r_[f,np.cross(p-center,f)/.06]);owners.append(j)
        budget_result='NO_LOADED_CONTACT'
        if contacts:
            c=np.array(columns).T;upper=np.array([[float(owner==j) for owner in owners] for j in range(len(contacts))])
            target=np.r_[required_force[i],required_torque[i]/.06]
            fit=linprog(np.ones(len(columns)),A_eq=c,b_eq=target,A_ub=upper,b_ub=np.array([x[0] for x in contacts]),bounds=(0,None),method='highs')
            budget_result='FEASIBLE_CURRENT_ACTUAL_WRENCH_WITH_MEASURED_NORMAL_BUDGET' if fit.success else 'INFEASIBLE_POLYGONAL_MEASURED_NORMAL_BUDGET'
        snapshots.append(dict(time_s=float(t[i]),normal_force_world_N=normal_sum.tolist(),friction_force_world_N=friction_sum.tolist(),newton_required_contact_force_N=required_force[i].tolist(),contact_torque_world_Nm=torque.tolist(),newton_required_contact_torque_Nm=required_torque[i].tolist(),force_balance_residual_N=force_errors[-1],torque_balance_residual_Nm=torque_errors[-1],normal_force_matrix_residual_N=normal_errors[-1],loaded_point_contacts=len(contacts),measured_budget_coulomb_polygon=budget_result))
    rows.append(dict(control=control,trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),patch_sha256=hashlib.sha256(patch_path.read_bytes()).hexdigest(),observer_prior_states_bit_identical={k:bool(np.array_equal(z[k],baseline[k])) for k in ['time','position','quaternion_wxyz','dynamic_finger_positions_m']},runtime_mass_kg=mass,runtime_inertia_tensor=inertia.tolist(),maximum_normal_patch_to_sensor_residual_N=max(normal_errors),maximum_newton_force_residual_N=max(force_errors),maximum_newton_torque_residual_Nm=max(torque_errors),snapshots=snapshots))
report=dict(scope='Actual signed normal+friction wrench diagnostic only; measured normal-budget polygon is not motor-cap feasibility, force closure, source-motion following, or task acceptance',source_edits=False,task_acceptances=0,samples=rows)
out=ram/'sports607_actual_contact_wrench_v1.json';out.write_text(json.dumps(report,indent=2)+'\n')
for row in rows:print(row['control'],row['maximum_normal_patch_to_sensor_residual_N'],row['maximum_newton_force_residual_N'],row['maximum_newton_torque_residual_Nm']);print(json.dumps(row['snapshots'][2:5]))

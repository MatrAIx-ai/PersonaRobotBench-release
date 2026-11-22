import copy,unittest
from native_actuation_audit import validate_calibration

def valid_report():
    backend=dict(kit_build='test',solver_type='TGS',tensor_device_ordinal=-1)
    report=dict(status='CALIBRATION_PASS',schema='b07_native_drive_limit_calibration.v2',backend=backend,articulation_iterations=[128,8],physics_binaries_sha256={'libphysx.so':'a'*64,'libtensor.so':'b'*64},cases=[])
    for mode in ('force','acceleration'):
        for hz in (240,480):
            for sign in (-1,1):
                report['cases'].append(dict(mode=mode,physics_hz=hz,sign=sign,native_cap_readback_Nm=.2,maximum_torque_cap_error_Nm=0.,maximum_inverse_inertia_error=0.,maximum_explicit_effort_Nm=0.,force_semantics_pass=True,runtime_drive_type={'force':1,'acceleration':2}[mode],samples=[dict(inverse_joint_mass=400.,inferred_native_motor_torque_Nm=sign*.2,explicit_actuation_readback_Nm=0.,velocity_before=0.,velocity_after=.01)]*round(.1*hz)))
    return report,backend

class NativeAuditTests(unittest.TestCase):
    def test_signed_units_inertia_and_backend_complete(self):
        r,b=valid_report();self.assertTrue(validate_calibration(r,b))
    def test_configuration_numbers_alone_are_not_calibration(self):
        r,b=valid_report();r['cases'][0]['samples'][0]=dict(r['cases'][0]['samples'][0],inferred_native_motor_torque_Nm=0.)
        with self.assertRaises(ValueError):validate_calibration(r,b)
    def test_missing_signed_case_or_duplicate_rejected(self):
        for edit in ('missing','duplicate'):
            r,b=valid_report();r['cases'].pop()
            if edit=='duplicate':r['cases'].append(copy.deepcopy(r['cases'][0]))
            with self.assertRaises(ValueError):validate_calibration(r,b)
    def test_unknown_binary_build_or_cap_semantics_rejected(self):
        for edit in ('binary','backend','cap','inertia','explicit','nan'):
            r,b=valid_report()
            if edit=='binary':r['physics_binaries_sha256']={}
            elif edit=='backend':b={**b,'kit_build':'other'}
            elif edit=='cap':r['cases'][0]['native_cap_readback_Nm']=48.
            elif edit=='inertia':r['cases'][0]['maximum_inverse_inertia_error']=1.
            elif edit=='explicit':r['cases'][0]['maximum_explicit_effort_Nm']=.2
            else:r['cases'][0]['samples'][0]=dict(r['cases'][0]['samples'][0],velocity_after=float('nan'))
            with self.subTest(edit=edit),self.assertRaises(ValueError):validate_calibration(r,b)

if __name__=='__main__':unittest.main()

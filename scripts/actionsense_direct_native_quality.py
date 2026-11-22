"""Keep native finger fit uncertainty separate from technical replay success."""
import json
from pathlib import Path
from actionsense_repair_motion import artifact


def quality_summary(source_path):
    source_path=Path(source_path)
    report=json.loads(source_path.read_text())
    if report.get('schema')!='actionsense_direct_native_hands_v1':
        raise ValueError('Require direct-native hand evidence')
    sides={}
    for side in ('left','right'):
        row=report['hands'].get(side,{})
        sides[side]={key:row.get(key) for key in ('status','finger_direction_median_error_deg','finger_direction_max_error_deg')}
        sides[side].update(finger_regularization_max_deviation_rad=row.get('finger_regularization',{}).get('max_target_deviation'),
            finger_regularization_rms_deviation_rad=row.get('finger_regularization',{}).get('rms_target_deviation'),
            palm_regularization_max_orientation_deviation_rad=row.get('palm_regularization',{}).get('max_target_orientation_deviation_rad'),
            derived_continuity=row.get('derived_continuity'))
    return {'status':'PARTIAL_NATIVE_FINGER_FIDELITY_UNVALIDATED', 'source_evidence':artifact(source_path),
        'sample_id':report['sample_id'],'user_id':report['user_id'],'hands':sides,
        'finger_direction_error_scope':'Robot direction IK before bounded temporal regularization; not final post-regularization anatomical accuracy',
        'regularization_deviation_scope':'Change from raw derived robot joint solution, not measured human joint angles',
        'raw_native_anomalies_preserved':True,
        'limitation':'Palm/arm target fit, continuity and rendered FK can pass while finger fidelity is poor. No semantic or contact success is inferred.'}

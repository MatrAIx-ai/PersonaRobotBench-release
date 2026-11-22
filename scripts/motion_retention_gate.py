"""Engineering retention gate; similarity never substitutes for task success."""
import math

POLICY={
    'version':'body_retention_v1','agreement_within_10deg_min_percent':90.,
    'upper_body_rmse_max_deg':10.,'wrist_rms_max_cm':5.,'duration_ratio_min':.9,
    'duration_ratio_max':1.1,'original_clock_upper_body_rmse_max_deg':10.,
    'scope':'17 shared G1 waist/arm joints; engineering triage, not validated semantic or finger similarity',
    'alignment':'Normalized progress plus original elapsed-clock guard; no DTW for acceptance',
    'source_archives_immutable':True,'task_success_separate_required':True,
    'policy_success_validated':False}

def evaluate(row):
    if row.get('status')!='COMPARED':return {'decision':'NOT_MEASURED','checks':{}}
    upper=row['normalized_phase']['upper_body'];wrist=row['normalized_phase']['wrist_fk']
    tests={
        'agreement':(upper['within_10deg_percent'],lambda x:x>=POLICY['agreement_within_10deg_min_percent']),
        'pose_rmse':(upper['rmse_deg'],lambda x:x<=POLICY['upper_body_rmse_max_deg']),
        'wrist_rms':(wrist['rms_distance_cm'],lambda x:x<=POLICY['wrist_rms_max_cm']),
        'duration':(row['duration_ratio'],lambda x:POLICY['duration_ratio_min']<=x<=POLICY['duration_ratio_max']),
        'original_clock':(row['original_clock_overlap']['upper_body']['rmse_deg'],lambda x:x<=POLICY['original_clock_upper_body_rmse_max_deg'])}
    checks={k:math.isfinite(v) and f(v) for k,(v,f) in tests.items()}
    return {'decision':'KEEP_BODY_MOTION' if all(checks.values()) else 'BELOW_RETENTION_GATE',
            'checks':checks,'finger_similarity':'NOT_MEASURED',
            'task_success_required_separately':True}

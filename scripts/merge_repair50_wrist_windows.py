"""Merge explicitly inferred wrist windows, with immutable source provenance.

Merging is not acceptance: joining intervals and full runtime geometry require
an independent replay-substep audit after composition.
"""
from pathlib import Path
import argparse,copy,hashlib,json
import numpy as np
from inferred_wrist_adapter import NAMES,load_adapter

def merge_records(baseline,fragments,number):
    times=np.asarray(baseline['times_seconds']);parent=np.array([baseline['wrist_positions_rad'][n] for n in NAMES]).T
    output=parent.copy();occupied=set();receipts=[];finger_hashes=set()
    for adapter,report in fragments:
        assert adapter['schema']==baseline['schema']=='inferred-g1-wrists-native-times-v1'
        assert adapter['number']==baseline['number']==report['number']==number
        assert adapter['observed'] is baseline['observed'] is False
        for key in ['source_motion_sha256','original_timestamp_sha256']:
            assert adapter[key]==baseline[key],f'Fragment {key} mismatch'
        assert np.array_equal(adapter['times_seconds'],times),'Fragment changed native clock'
        assert not report['source_arrays_or_timestamps_modified'] and report['untouched_nonwrist_joints']==23
        assert report['inferred_finger_references_unchanged'] and report['bounds_valid'] and report['rate_valid']
        assert report['source_motion_sha256']==baseline['source_motion_sha256']
        assert report['original_clock_sha256']==baseline['original_timestamp_sha256']
        window=report['window'];assert window and window==list(range(window[0],window[-1]+1))
        assert 0<=window[0]<=window[-1]<len(times)
        assert not occupied.intersection(window),'Overlapping independently fitted windows need a joint fit'
        occupied.update(window);values=np.array([adapter['wrist_positions_rad'][n] for n in NAMES]).T
        assert values.shape==parent.shape and np.isfinite(values).all()
        outside=np.array([i for i in range(len(times)) if i not in window])
        assert np.array_equal(values[outside],parent[outside]),'Fragment changed values outside its declared window'
        output[window]=values[window]
        projection=adapter['continuous_clearance_projection']
        finger_hashes.add(projection['fixed_finger_adapter_sha256'])
        assert projection['window']==window
        receipts.append(dict(window=window,parent_overlap_steps=report['overlap_step_count'],source_intervals_remaining=report['remaining_source_intervals']))
    assert len(finger_hashes)==1,'Fragment finger references differ'
    rate=float(np.max(abs(np.diff(output,axis=0)/np.diff(times)[:,None])))
    assert rate<=6+1e-8,'Merged native joining interval exceeds unchanged wrist rate bound'
    record=copy.deepcopy(baseline)
    record['wrist_positions_rad']={n:output[:,j].tolist() for j,n in enumerate(NAMES)}
    record['merged_continuous_window_provenance']=dict(fragments=receipts,fixed_finger_adapter_sha256=next(iter(finger_hashes)),max_rate_rad_s=rate,source_arrays_or_timestamps_modified=False,original_nonwrist_joints_modified=False,task_goals_used=False,source_keys_reordered=False,requires_independent_full_substep_audit=True,status='UNACCEPTED_MERGED_DERIVED_ADAPTER')
    return record

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--number',type=int,required=True);parser.add_argument('--motion',type=Path,required=True);parser.add_argument('--baseline',type=Path,required=True);parser.add_argument('--fragments',type=Path,nargs='+',required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    before=hashlib.sha256(args.motion.read_bytes()).hexdigest()
    with np.load(args.motion,allow_pickle=False) as data:source={k:data[k].copy() for k in data.files}
    _,baseline=load_adapter(args.baseline,source,before,args.number);fragments=[]
    for folder in args.fragments:
        _,adapter=load_adapter(folder/'wrist_adapter.json',source,before,args.number);report=json.loads((folder/'report.json').read_text());fragments.append((adapter,report))
    merged=merge_records(baseline,fragments,args.number)
    args.output.mkdir(parents=True,exist_ok=False);path=args.output/'wrist_adapter.json';path.write_text(json.dumps(merged,indent=2)+'\n')
    load_adapter(path,source,before,args.number)
    assert hashlib.sha256(args.motion.read_bytes()).hexdigest()==before
    receipt=dict(status='UNACCEPTED_MERGED_DERIVED_ADAPTER',number=args.number,source_motion_sha256=before,source_arrays_or_timestamps_modified=False,baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),merged_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),fragments=[dict(path=str(folder),adapter_sha256=hashlib.sha256((folder/'wrist_adapter.json').read_bytes()).hexdigest(),report_sha256=hashlib.sha256((folder/'report.json').read_bytes()).hexdigest()) for folder in args.fragments],full_replay_substep_clearance='NOT_AUDITED',physical_task_success='NOT_VALIDATED')
    (args.output/'merge_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()

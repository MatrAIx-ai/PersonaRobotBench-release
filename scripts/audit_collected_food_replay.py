"""Bind a compact local replay to its execution-host independent review.

The large trace can stay on the host. This verifies agreement with its recorded
hash, not the contents of an unavailable trace or the truth of task outcomes.
"""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(run):
    run = Path(run)
    review_path = run / 'independent_review.json'
    manifest_path = run / 'replay/render_manifest.json'
    video_path = run / 'replay/replay.mp4'
    report_path = run / 'job/evidence/verification.json'
    review = json.loads(review_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if review.get('status') != 'PASS_INDEPENDENT_RECORDED_FOOD_REVIEW':
        raise ValueError('Missing successful independent measurement review')
    if manifest.get('status') != 'PASS_RENDERED_MEASURED_STATES':
        raise ValueError('Missing measured-state render receipt')
    recorded = review.get('source_hashes', {})

    def recorded_hash(name):
        matches = [(path, value) for path, value in recorded.items()
                   if path.endswith('/job/evidence/' + name)]
        if len(matches) != 1:
            raise ValueError('Missing or ambiguous reviewed artifact: ' + name)
        return matches[0]

    reviewed_report, report_hash = recorded_hash('verification.json')
    reviewed_trace, trace_hash = recorded_hash('trace.json')
    if reviewed_report.rsplit('/', 1)[0] != reviewed_trace.rsplit('/', 1)[0]:
        raise ValueError('Reviewed report and trace belong to different episodes')
    if sha(report_path) != report_hash or manifest.get('report_sha256') != report_hash:
        raise ValueError('Local report/render differs from independent review')
    if manifest.get('trace_sha256') != trace_hash:
        raise ValueError('Render trace differs from independent review')
    video_hash = sha(video_path)
    if review.get('replay_hash') != video_hash:
        raise ValueError('Collected video differs from reviewed video')
    return dict(status='PASS_COLLECTED_REPLAY_REVIEW_BINDING',
                review_sha256=sha(review_path), manifest_sha256=sha(manifest_path),
                report_sha256=report_hash, trace_sha256=trace_hash,
                video_sha256=video_hash, trace_contents_rechecked=False,
                task_success_implied=False, human_review='PENDING')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))

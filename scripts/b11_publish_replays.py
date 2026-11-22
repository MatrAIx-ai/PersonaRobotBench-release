#!/usr/bin/env python3
"""Copy the newest finished B11 attempt of each clip into reports/ and rebuild the replay index."""
import json, re, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT, REPORTS = ROOT/'outputs/v2d_tasks', ROOT/'reports/v2d_tasks'
IDS = [99, 100, 113, 601, 602, *range(611, 615), *range(637, 673), 685, *range(697, 701)]
HEAD = """# B11 replays, in progress

Newest finished attempt of each B11 clip. These are not final results until the assignment table is updated.

- Each replay is rendered from the measured states of one real Astra Medium episode.
- `PASS_PENDING_REVIEW` means the checker passed and the replay still needs a person to confirm it.
- `FAILED_POLICY` means the model ran and did not meet the checker. The scene and checker worked.
- Rows marked "old baseline" used a scripted motion as the persona baseline, which is wrong. Their persona result will be replaced by a rerun.
- Gestures: complete Unitree G1 with two Sharpa hands, fixed base, zero gravity, self-collision off. See `motion_player/task_models/candidates/v2d_g1_gesture/README.md`.
- Headphones: G1 with the lower body locked and three-finger hands. The scene starts with the headphone already in hand at head height.

| Clip | Action | User | Attempt | Task | Physical | Persona | Replay |
|---|---|---|---|---|---|---|---|
"""


def newest(clip):
    rows = []
    for path in (OUT/f'clip_{clip}').glob('attempt*/row.json'):
        if (path.parent/'run/replay/replay.mp4').exists() and path.parent.name != 'attempt06':  # attempt06: uncounted duplicate runs
            rows.append((int(re.search(r'\d+$', path.parent.name).group()), path))
    return json.loads(max(rows)[1].read_text()) if rows else None


def main():
    lines = [HEAD]
    for clip in IDS:
        row = newest(clip)
        if row is None:
            continue
        folder = OUT/f"clip_{clip}"/row['attempt']
        context = json.loads((folder/'persona/public_context.json').read_text()) if (folder/'persona/public_context.json').exists() else {}
        user = context.get('source', {}).get('user_id', '')
        for src, ext in (('replay.mp4', 'mp4'), ('contact_sheet.jpg', 'jpg')):
            shutil.copyfile(folder/'run/replay'/src, REPORTS/f'replays/clip_{clip}.{ext}')
        old = clip >= 637 and row['attempt'] == 'attempt02'
        persona = row['source_persona_success']+(' (old baseline, will be replaced)' if old else '')
        action = row['class_key'].split(':')[1].replace('_', ' ')
        lines.append(f"| {clip} | {action} | {user} | {row['attempt']} | {row['task_success']} | {row['physical_quality']} | {persona} | [video](replays/clip_{clip}.mp4), [frames](replays/clip_{clip}.jpg) |\n")
    (REPORTS/'b11_replays_in_progress.md').write_text(''.join(lines))
    print(len(lines)-1, 'clips indexed')


if __name__ == '__main__':
    main()

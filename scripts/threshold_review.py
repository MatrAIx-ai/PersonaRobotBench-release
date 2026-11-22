"""Local, clip-specific threshold review. Does not run a success scorer."""
import argparse
import ast
import copy
import datetime
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import threading
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from motion_criteria import LABELS, leaves

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'motion_player/threshold_review'
SECTIONS = ('target_rules', 'time_window_rules', 'task_rules')


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parameter_bounds(record):
    """Expose constant param bounds actually declared by upstream preprocessing."""
    bounds = {}
    for node in ast.walk(ast.parse(record.get('preprocessing_source', ''))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'param' and node.args:
            if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                values = {k.arg: k.value.value for k in node.keywords
                          if k.arg in ('minimum', 'maximum') and isinstance(k.value, ast.Constant) and numeric(k.value.value)}
                if values:
                    bounds[node.args[0].value] = values
    return bounds


def field_info(path, value, group):
    name = path.split('.')[-1]
    notes = group.get('parameter_notes', {}).get(name, '')
    unit = '见测量要求'
    if name.endswith('_s'):
        unit = 's'
    elif 'force' in name or name.endswith('_N'):
        unit = 'N'
    elif name.endswith('_ml'):
        unit = 'ml'
    elif name.endswith('_m2'):
        unit = 'm²'
    elif name.endswith('_rad_s'):
        unit = 'rad/s'
    elif name.endswith('_m_s') or 'slip_speed' in name:
        unit = 'm/s'
    elif name.endswith('_rad') or 'rotation_drift' in name:
        unit = 'rad'
    elif name.endswith('_m') or name in ('min_clearance', 'max_translation_drift'):
        unit = 'm'
    elif name.startswith('pieces_'):
        unit = '个'
    elif name in ('target_min', 'target_max', 'min_change', 'max_range'):
        requirements = group.get('requirements', [])
        units = {r['unit'] for r in requirements if r.get('kind') == 'number'}
        if len(units) == 1:
            unit = next(iter(units))
    elif any(x in name for x in ('peeled', 'retained', 'uncut', 'coverage', 'containment', 'occupancy', 'alignment')):
        unit = '比例 / 归一量（见原注释）'
    elif name == 'thickness_cv_max':
        unit = '无量纲'
    # These are review aids, not assertions that a source RGB clip measures them.
    mode = '需标尺/状态测量'
    if name in ('hold_s', 'max_gap_s'):
        mode = '可对照时间轴'
    elif name.startswith('pieces_'):
        mode = '原始视频可目视计数'
    elif 'force' in name or 'contact_area' in name:
        mode = '需传感器/接触动力学'
    elif '_ml' in name:
        mode = '需体积测量'
    integer = isinstance(value, int)
    lo, hi = min(0, value * 2), max(value * 3, 1 if integer else .1)
    if '比例' in unit or unit == 'fraction':
        lo, hi = 0, max(1, value)
    if value > 0 and value < .01:
        hi = value * 5
    return {'path': path, 'name': name, 'label': LABELS.get(name, name), 'original': value,
            'unit': unit, 'note': notes, 'review_method': mode, 'integer': integer,
            'slider_min': lo, 'slider_max': hi}


def build_catalog():
    index = json.loads((ROOT / 'motion_player/index.json').read_text(encoding='utf-8'))
    criteria = json.loads((ROOT / 'motion_player/success_criteria.json').read_text(encoding='utf-8'))
    rows, media = [], {}
    for row in index['samples']:
        record = criteria['samples'].get(row['key'])
        if not record:
            continue
        group = record['group']
        fields = [field_info(path, val, group) for section in SECTIONS
                  for path, val in leaves(record['config'].get(section, {}), section) if numeric(val)]
        bounds = parameter_bounds(record)
        for f in fields:
            f['declared_bounds'] = bounds.get(f['name'], {})
        if not fields:
            continue
        video = None
        playback = row.get('playback')
        if playback:
            for base in (ROOT / 'motion_player/bundles' / playback['bundle'],
                         ROOT / 'examples/real_human' / playback['bundle'],
                         ROOT / 'work/persona-branch-review-20261005/examples/real_human' / playback['bundle']):
                metadata = base / playback['metadata']
                if not metadata.exists():
                    continue
                meta = json.loads(metadata.read_text(encoding='utf-8'))
                if meta.get('video'):
                    candidate = (base / meta['video']).resolve()
                    if candidate.is_relative_to(base.resolve()) and candidate.is_file():
                        video = f'/media/{row["number"]}/video'
                        media[video] = candidate
                break
        images = []
        for j, path in enumerate(sorted((ROOT / 'outputs/isaac_full_audit' / f'{row["number"]:03d}').glob('frame_*.png'))):
            route = f'/media/{row["number"]}/frame{j}'
            images.append(route)
            media[route] = path
        unknown = [{'path': p, 'value': v} for section in SECTIONS
                   for p, v in leaves(record['config'].get(section, {}), section) if not numeric(v)]
        rows.append({**{k: row[k] for k in ('number', 'dataset', 'key', 'sample_id', 'action')},
                     'task_group': record['config']['task_group_id'], 'checker': group['checker_id'],
                     'goal': group['goal'], 'fields': fields, 'other_fields': unknown,
                     'requirements': group.get('requirements', []), 'review_notes': group.get('review_notes', []),
                     'rule_source': record.get('rule_source', ''), 'config': record['config'],
                     'config_path': record['config_path'], 'video': video, 'images': images,
                     'isaac_available': bool(playback and playback.get('kind') != 'video' and any(
                         (base/playback['metadata']).exists() for base in
                         [ROOT/'motion_player/bundles'/playback['bundle'], ROOT/'examples/real_human'/playback['bundle'],
                          ROOT/'work/persona-branch-review-20261005/examples/real_human'/playback['bundle']])),
                     'reason': '上游工程初始阈值；需按 clip 的实际目标、完成窗口及测量单位复核',
                     'unbound': '_unassigned' in record['config'].get('target_rules', {})})
    catalog = {'schema_version': 1, 'criteria_commit': criteria['commit'], 'samples': rows,
               'counts': {'clips': len(rows), 'local_video': sum(bool(r['video']) for r in rows),
                          'isaac_available': sum(r['isaac_available'] for r in rows),
                          'numeric_parameters': sum(len(r['fields']) for r in rows)}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'catalog.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['需要人工核查阈值的 clip（不是已证实阈值错误）', json.dumps(catalog['counts'], ensure_ascii=False),
             '优先：已有本地视频。其余按数据集/任务组筛选。机器人视频不包含任务对象结果测量。', '']
    for r in sorted(rows, key=lambda r: (not bool(r['video']), r['number'])):
        lines.append(f'{r["number"]:03d} | {r["key"]} | {r["action"]} | {len(r["fields"])} 数值阈值 | ' +
                     ('本地机器人视频' if r['video'] else 'Isaac 可播放/暂无 MP4' if r['isaac_available'] else '缺少本地视频/回放') +
                     ' | ' + r['task_group'])
    (OUT / '待手调编号.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return catalog, media


def read_overrides():
    path = OUT / 'overrides.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'schema_version': 1, 'samples': {}}


def effective_config(row, changes):
    config = copy.deepcopy(row['config'])
    for path, val in changes.items():
        target = config
        parts = path.split('.')
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = val
    return config


def validate_review(row, body):
    changes = body.get('changes', {})
    if not isinstance(changes, dict):
        raise ValueError('changes 必须是字段路径到数值的映射')
    allowed = {f['path']: f for f in row['fields']}
    for path, value in changes.items():
        if path not in allowed or not numeric(value):
            raise ValueError('未知字段或非有限数值：' + path)
        if allowed[path]['integer'] and int(value) != value:
            raise ValueError('计数阈值必须是整数：' + path)
        if value < 0:
            raise ValueError('本目录阈值均为非负数：' + path)
        bounds = allowed[path]['declared_bounds']
        if value < bounds.get('minimum', 0) or value > bounds.get('maximum', math.inf):
            raise ValueError('超出上游声明的参数范围：' + path + ' ' + str(bounds))
        if path in ('time_window_rules.hold_s', 'time_window_rules.max_gap_s') and value <= 0:
            raise ValueError('时间窗口参数必须大于 0：' + path)
    config = effective_config(row, changes)
    for section in SECTIONS:
        for path, value in leaves(config.get(section, {}), section):
            if numeric(value) and path.endswith('_rad') and 'angle' in path and not 0 <= value <= math.pi:
                raise ValueError('角度阈值需在 0–pi 弧度内：' + path)
            if numeric(value) and path.endswith('vertical_alignment_min') and not 0 <= value <= 1:
                raise ValueError('方向对齐度需在 0–1 内：' + path)
    flat_all = {p.split('.')[-1]: v for section in SECTIONS for p, v in leaves(config.get(section, {}), section)}
    if flat_all.get('straight_angle_max_rad', 0) >= flat_all.get('folded_angle_min_rad', math.inf):
        raise ValueError('伸直角度上限必须小于弯曲角度下限')
    for section in SECTIONS:
        flat = dict(leaves(config.get(section, {}), section))
        for path, val in flat.items():
            # Head support min/max describe different phases, not a range.
            if path.split('.')[-1] in ('target_min', 'pieces_min', 'thickness_min_m', 'volume_min_ml'):
                other = path.replace('_min', '_max')
                if other in flat and numeric(val) and numeric(flat[other]) and val > flat[other]:
                    raise ValueError('下限大于上限：' + path)
    window = body.get('review_window', {})
    if not isinstance(window, dict):
        raise ValueError('核查区间格式错误')
    start, end = window.get('start_s'), window.get('end_s')
    for v in (start, end):
        if v is not None and (not numeric(v) or v < 0):
            raise ValueError('核查区间需为非负秒数')
    if start is not None and end is not None and start >= end:
        raise ValueError('核查区间结束时间需大于开始时间')
    status = body.get('status', 'draft')
    if status not in ('draft', 'visual_reviewed', 'needs_measurement'):
        raise ValueError('未知核查状态')
    notes = body.get('notes', '')
    if not isinstance(notes, str) or len(notes) > 20000:
        raise ValueError('备注格式错误或过长')
    return {'changes': changes, 'status': status, 'notes': notes,
            'review_window': {'start_s': start, 'end_s': end},
            'updated_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}, config


@contextmanager
def save_lock():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'save.lock').open('a+b') as handle:
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            if not handle.read(1):
                handle.write(b'0'); handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def persist_review(row, body, commit):
    review, config = validate_review(row, body)
    with save_lock():
        overrides = read_overrides()
        if overrides.get('criteria_commit', commit) != commit:
            raise ValueError('Existing overrides belong to a different criteria revision')
        overrides['criteria_commit'] = commit
        overrides['samples'][row['key']] = review
        dest = OUT / 'configs' / row['dataset'] / (row['sample_id'] + '.json')
        dest.parent.mkdir(parents=True, exist_ok=True)
        for path, value in ((dest, config), (OUT / 'overrides.json', overrides)):
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            temp.replace(path)
    return review, dest


def serve(port, open_browser):
    catalog, media = build_catalog()
    rows = {str(r['number']): r for r in catalog['samples']}
    token = secrets.token_urlsafe(24)
    lock = threading.Lock()
    launched = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, value, status=200):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/api/impact':
                from gesture_threshold_impact import build_payload
                return self.send_json({**build_payload(catalog, read_overrides()), 'token': token})
            if path == '/api/catalog':
                return self.send_json({**catalog, 'token': token, 'overrides': read_overrides()})
            if path in ('/', '/index.html'):
                file = ROOT / 'scripts/threshold_review.html'
            elif path == '/impact.html':
                file = ROOT / 'scripts/gesture_threshold_impact.html'
            elif path in media:
                file = media[path]
            else:
                return self.send_error(404)
            size = file.stat().st_size
            start, end = 0, size - 1
            header = self.headers.get('Range')
            if header:
                try:
                    if not header.startswith('bytes=') or ',' in header:
                        raise ValueError()
                    a, b = header[6:].split('-', 1)
                    if a:
                        start = int(a)
                        end = min(int(b), size - 1) if b else size - 1
                    else:
                        start = max(0, size - int(b))
                    if start < 0 or start >= size or end < start:
                        raise ValueError()
                except ValueError:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
            self.send_response(206 if header else 200)
            self.send_header('Content-Type', {'.html': 'text/html; charset=utf-8', '.mp4': 'video/mp4', '.png': 'image/png'}[file.suffix])
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(end - start + 1))
            if header:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            try:
                with file.open('rb') as source:
                    source.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = source.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self):
            # Only same-origin local UI with its per-server token can save/launch.
            origin = f'http://127.0.0.1:{self.server.server_port}'
            if self.headers.get('Origin') not in (None, origin) or self.headers.get('X-Review-Token') != token:
                return self.send_json({'error': '本地页面认证失败，请刷新页面'}, 403)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length < 1 or length > 100000:
                    raise ValueError('请求大小错误')
                body = json.loads(self.rfile.read(length))
                row = rows.get(str(body.get('number')))
                if row is None:
                    raise ValueError('编号不在待核查清单中')
                path = urlsplit(self.path).path
                if path == '/api/save':
                    with lock:
                        review, dest = persist_review(row, body, catalog['criteria_commit'])
                    return self.send_json({'review': review, 'config_path': str(dest)})
                if path == '/api/play':
                    if not row['isaac_available']:
                        raise ValueError('该编号尚无 Isaac 回放包')
                    with lock:
                        launched[:] = [p for p in launched if p.poll() is None]
                        if launched:
                            raise ValueError('已有回放进程运行，请关闭其窗口后再启动')
                        env = os.environ.copy()
                        env['PYTHONUTF8'] = '1'
                        env['PYTHONPATH'] = ''
                        env['ACCEPT_EULA'] = 'Y'
                        env['PATH'] = r'D:\Isaac\env;D:\Isaac\env\Library\bin;D:\Isaac\env\Scripts;' + env.get('PATH', '')
                        log = (OUT / 'isaac_player.log').open('w', encoding='utf-8')
                        try:
                            child = subprocess.Popen([r'D:\Isaac\env\python.exe', str(ROOT / 'scripts/motion_player.py'),
                                                      '--number', str(row['number']), '--loops', '1000', '--graphics-api', 'dx12', '--threshold-overlay'],
                                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                        finally:
                            log.close()
                        launched.append(child)
                    return self.send_json({'message': '已启动 Isaac 回放；首次加载请稍等，阈值页面可继续调整。'})
                return self.send_json({'error': 'Unknown endpoint'}, 404)
            except (ValueError, TypeError, OSError, KeyError) as exc:
                return self.send_json({'error': str(exc)}, 400)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    url = f'http://127.0.0.1:{server.server_port}/'
    (OUT / 'server.json').write_text(json.dumps({'pid': os.getpid(), 'url': url}), encoding='utf-8')
    print(url, flush=True)
    if open_browser:
        webbrowser.open(url)
    server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    if args.build_only:
        catalog, _ = build_catalog()
        print(json.dumps(catalog['counts'], ensure_ascii=False))
    else:
        serve(args.port, not args.no_browser)

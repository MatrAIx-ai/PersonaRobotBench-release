"""Display upstream criteria without evaluating kinematic playback as task success."""
import html
import json
import copy
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'motion_player/success_criteria.json'
LABELS = {
    'pieces_min':'最少独立切片数', 'pieces_max':'最多独立切片数',
    'thickness_min_m':'每片最小厚度（米）', 'thickness_max_m':'每片最大厚度（米）',
    'separation_min_m':'独立切片最小间距（米）', 'uncut_max':'未切部分最大比例',
    'retained_min':'保留材料最小比例', 'hold_s':'全部结果条件连续保持时间（秒）',
    'max_gap_s':'完成窗口相邻观测最大间隔（秒）', 'peeled_min':'最终去皮最小比例',
    'peeled_gain_min':'去皮比例最小增量', 'residue_max':'最大残留量',
    'coverage_min':'最终最小覆盖比例', 'coverage_gain_min':'覆盖比例最小增量',
    'thickness_cv_max':'厚度变异系数上限', 'target_min':'目标量下限',
    'target_max':'目标量上限', 'min_change':'相对初始状态最小变化量',
    'direction':'要求变化方向', 'max_range':'窗口内最大变化范围',
    'min_contact_force':'最小接触力', 'min_contact_gain':'接触力最小增量',
    'require_lift':'是否要求抬离支撑面', 'max_slip_speed':'最大滑移速度',
    'max_translation_drift':'最大平移漂移', 'max_rotation_drift':'最大旋转漂移',
    'max_support_force':'支撑力上限', 'volume_min_ml':'最终体积下限（毫升）',
    'volume_max_ml':'最终体积上限（毫升）', 'transfer_min_ml':'最少转移体积（毫升）',
    'spill_max_ml':'最多洒出体积（毫升）', 'balance_tolerance_ml':'体积平衡容差（毫升）',
    'object_goals':'对象与目标区域绑定', 'stack_links':'堆叠关系绑定',
    'target_nail_ids':'目标指甲 ID 绑定', 'substance_id':'物质 ID',
    'containment_min':'目标区域最小包含比例', 'occupancy_max':'最大占用量',
    'min_clearance':'最小净空', 'max_speed_m_s':'最大速度（米/秒）',
    'lid_gap_min_m':'盖与容器最小间距（米）', 'aperture_min':'最小开口量',
    'detach_distance_min_m':'最小脱离距离（米）', 'wear_distance_max_m':'最大佩戴距离（米）',
    'initial_force_max_N':'初始力上限（牛顿）', 'control_force_min_n':'最小控制力（牛顿）',
    'head_support_min_N':'头部支撑力下限（牛顿）', 'head_support_max_N':'头部支撑力上限（牛顿）',
    'hand_support_max_N':'手部支撑力上限（牛顿）', 'class_counts':'对象分类数量',
    'contact_area_min_m2':'最小接触面积（平方米）', 'contact_max_m':'最大接触距离（米）',
    'folded_angle_min_rad':'最小弯曲角（弧度）', 'straight_angle_max_rad':'最大伸直角（弧度）',
    'loop_area_min_m2':'最小环面积（平方米）', 'tip_separation_min_m':'指尖最小间距（米）',
    'vertical_alignment_min':'最小竖直对齐量', 'injury_area_max_m2':'最大损伤面积（平方米）',
    'length_max_m':'最终长度上限（米）', 'removal_min_m':'最小去除长度（米）',
    'pullout_force_min_N':'最小抗拔出力（牛顿）',
}


def leaves(value, prefix=''):
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from leaves(item, prefix + '.' + key if prefix else key)
    else:
        yield prefix, value


def describe(row, catalog):
    record = catalog['samples'].get(row['key'])
    lines = [f"{row['number']:03d} | {row['key']} | {row['action']}",
             '判据来源提交：' + catalog['commit'],
             '仅展示待核查的判据；运动学回放不提供任务结果测量，也不进行成功评分。']
    if not record:
        lines.append('此样本暂无 success_check 判据；这不表示它没有任务目标。')
        return '\n'.join(lines), f"{row['number']:03d} | {row['key']}\nNo success_check criteria published.\nKinematic replay only; task outcome NOT_EVALUATED."
    config, group = record['config'], record['group']
    lines += ['任务目标：' + group['goal'], '判据组：' + config['task_group_id'] + ' / ' + group['checker_id'],
              '阈值为上游工程初始估计，尚需人工核查；_unassigned 为未绑定对象，null 为未配置值。',
              '\n实际样本配置（m=米，s=秒，fraction=比例）：']
    if record.get('local_review'):
        review = record['local_review']
        lines += ['已加载本地阈值覆盖；核查状态：' + review['status'],
                  '相对上游修改：' + json.dumps(review['changes'], ensure_ascii=False),
                  '核查备注：' + review.get('notes', ''), '此标记不代表成功评分或测量已齐备。']
    thresholds = []
    for section in ('target_rules', 'time_window_rules', 'task_rules'):
        for key, value in leaves(config.get(section, {}), section):
            text = key + ' = ' + json.dumps(value, ensure_ascii=False)
            label = LABELS.get(key.split('.')[-1], '')
            note = group.get('parameter_notes', {}).get(key.split('.')[-1], '')
            lines.append((label + '：' if label else '') + text + ('\n  ' + note if note else ''))
            thresholds.append(text)
    lines += ['\n检查逻辑（上游 test_* 原文）：']
    for test in record['tests']:
        lines.append(test['source'])
    lines += ['\n测量要求：', json.dumps(group.get('requirements', []), ensure_ascii=False, indent=2),
              '\n人工核查提醒：'] + group.get('review_notes', [])
    lines += ['\nstrict 评分要求 robot_execution 来源及完整测量；缺失证据不能算成功。',
              '这些是任务结果判据，不是 persona 匹配判据。']
    gui = '\n'.join([f"{row['number']:03d} | {row['key']}", 'Task outcome: NOT_EVALUATED (kinematic replay)',
                     'Criteria commit: ' + catalog['commit'][:12], 'Engineering estimates; review required.',
                     '_unassigned = unbound target; null = unset.', '', group['goal'], '',
                     'SAMPLE THRESHOLDS (m=meters, s=seconds)',
                     'Local threshold override loaded.' if record.get('local_review') else 'Original upstream thresholds.', *thresholds,
                     '', 'OUTCOME CHECKS', *[t['source'] for t in record['tests']],
                     '', 'Full notes and measurement requirements: criteria.html'])
    return '\n'.join(lines), gui


def show_criteria(row, output):
    catalog = json.loads(CATALOG.read_text(encoding='utf-8'))
    overrides_path = ROOT / 'motion_player/threshold_review/overrides.json'
    if overrides_path.exists() and row['key'] in catalog['samples']:
        overrides = json.loads(overrides_path.read_text(encoding='utf-8'))
        review = overrides.get('samples', {}).get(row['key'])
        if review and overrides.get('criteria_commit') == catalog['commit']:
            record = catalog['samples'][row['key']]
            record['original_config'] = copy.deepcopy(record['config'])
            available = {p for section in ('target_rules', 'time_window_rules', 'task_rules')
                         for p, v in leaves(record['config'].get(section, {}), section)
                         if isinstance(v, (float, int)) and not isinstance(v, bool)}
            for path, value in review.get('changes', {}).items():
                if path not in available or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError('Invalid local threshold override: ' + path)
                parts = path.split('.')
                target = record['config']
                for part in parts[:-1]:
                    target = target[part]
                target[parts[-1]] = value
            record['local_review'] = review
        elif review:
            print('本地覆盖对应其他判据提交，暂不加载；请重新核查。', flush=True)
    text, gui = describe(row, catalog)
    print('\n========== 任务目标 / 成功判据 ==========\n' + text + '\n========================================', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    record = catalog['samples'].get(row['key'])
    packet = {'number': row['number'], 'sample': row['key'], 'criteria_commit': catalog['commit'],
              'playback_commit': (row.get('playback') or {}).get('commit',catalog['playback_commit']), 'task_outcome': 'NOT_EVALUATED',
              'criteria_available': record is not None, 'record': record, 'gui_text': gui}
    (output / 'criteria.json').write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'criteria.txt').write_text(text + '\n', encoding='utf-8')
    extra = ''
    if record:
        extra = '<details><summary>完整原始配置及测量预处理代码</summary><pre>' + html.escape(
            json.dumps({'config': record['config'], 'group': record['group']}, ensure_ascii=False, indent=2) +
            '\n\n' + record['preprocessing_source']) + '</pre></details>'
    page = '<!doctype html><meta charset="utf-8"><title>任务判据核查</title><style>body{font:16px sans-serif;max-width:1000px;margin:32px auto;padding:16px;background:#f4f6fa}pre{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6;background:white;padding:24px}summary{cursor:pointer}</style><h1>任务判据核查</h1><pre>' + html.escape(text) + '</pre>' + extra
    (output / 'criteria.html').write_text(page, encoding='utf-8')
    print('完整判据已保存：' + str(output / 'criteria.html'), flush=True)
    return output / 'criteria.json'

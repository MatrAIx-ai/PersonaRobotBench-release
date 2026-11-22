"""Native Isaac parameter controls and geometric reference bounds on real replay.

Reference bounds are not measured finger poses. No synthetic hand is introduced.
"""
import math


class ThresholdOverlay:
    def __init__(self, stage, timeline, packet, actor_paths, controls=None):
        import omni.ui as ui
        from pxr import UsdGeom, Gf
        self.stage, self.timeline = stage, timeline
        from threshold_review import field_info, parameter_bounds, SECTIONS
        from motion_criteria import leaves
        self.finished = False
        self.models = {}
        self.packet = packet
        record = packet.get('record') or {}
        self.group = record.get('config', {}).get('task_group_id', '')
        original = record.get('original_config', record['config'])
        group = record['group']
        bounds = parameter_bounds(record)
        self.fields = [field_info(p, v, group) for section in SECTIONS
                       for p, v in leaves(original.get(section, {}), section)
                       if isinstance(v, (float, int)) and not isinstance(v, bool)]
        if original.get('task_rules',{}).get('object_state') and actor_paths.get('object_state_placement'):
            self.fields=[f for f in self.fields if f['name'] not in {'containment_min','contact_area_min_m2','control_force_min_n','max_speed_m_s'}]
        for f in self.fields:
            f['declared_bounds'] = bounds.get(f['name'], {})
        self.row = {**original['sample'], 'key': packet['sample'], 'config': original, 'fields': self.fields}
        review = record.get('local_review', {})
        self.review_window = dict(review.get('review_window', {}))
        self.message = 'Unsaved changes stay in this window until Save.'
        self.window = ui.Window('Threshold review - live Isaac replay', width=440, height=720, position_x=830, position_y=20)
        with self.window.frame:
            with ui.ScrollingFrame():
                with ui.VStack(height=0, spacing=7):
                    ui.Label(f'{packet["number"]:03d} | {self.group}', height=25)
                    self.outcome_label = ui.Label('TASK OUTCOME: NOT_EVALUABLE', height=25)
                    self.evidence_label = ui.Label('Replay lacks task-object outcome states. NTU also lacks finger joints. Bounds are references, not measurements.', word_wrap=True, height=60)
                    self.measurement_label = ui.Label('', word_wrap=True, height=110)
                    self.metrics_frame = ui.Frame(height=0)
                    ui.Label('Goal: ' + str(group.get('goal', '')), word_wrap=True, height=60)
                    ui.Label('Required signals: ' + ', '.join(r['key'] + ' [' + r.get('unit', '') + ']' for r in group.get('requirements', [])), word_wrap=True, height=85)
                    with ui.HStack(height=26):
                        ui.Button('Pause', clicked_fn=controls['pause'] if controls else timeline.pause)
                        ui.Button('Play', clicked_fn=controls['play'] if controls else timeline.play)
                        ui.Button('Mark start', clicked_fn=lambda: self.mark('start_s'))
                        ui.Button('Mark end', clicked_fn=lambda: self.mark('end_s'))
                    for f in self.fields:
                        path, value = f['path'], record['config']
                        for part in path.split('.'):
                            value = value[part]
                        name = f['name']
                        ui.Label(path + ' | unit: ' + f['unit'] + ' | original ' + str(f['original']), word_wrap=True, height=40)
                        if f['note']:
                            ui.Label(f['note'], word_wrap=True, height=55)
                        model = ui.SimpleIntModel(value) if f['integer'] else ui.SimpleFloatModel(value)
                        self.models[path] = model
                        low = f['declared_bounds'].get('minimum', f['slider_min'])
                        high = f['declared_bounds'].get('maximum', f['slider_max'])
                        if 'angle' in name:
                            high = math.pi
                        if 'alignment' in name:
                            high = 1
                        with ui.HStack(height=24):
                            slider = ui.IntSlider if f['integer'] else ui.FloatSlider
                            field = ui.IntField if f['integer'] else ui.FloatField
                            slider(model=model, min=low, max=high, width=290)
                            field(model=model, width=105)
                    ui.Label('Status: draft / visual_reviewed / needs_measurement', word_wrap=True, height=35)
                    self.review_status = ui.SimpleStringModel(review.get('status', 'draft'))
                    ui.StringField(model=self.review_status, height=25)
                    ui.Label('Review notes', height=20)
                    self.notes = ui.SimpleStringModel(review.get('notes', ''))
                    ui.StringField(model=self.notes, multiline=True, height=65)
                    with ui.HStack(height=28):
                        ui.Button('Save', clicked_fn=self.save)
                        ui.Button('Save & Next', clicked_fn=lambda: self.save(True))
                        ui.Button('Next (discard)', clicked_fn=self.next_clip)
                    ui.Button('Reset to review defaults' if original.get('task_rules',{}).get('object_state') else 'Reset to upstream original', height=26, clicked_fn=self.reset)
                    self.status = ui.Label('', word_wrap=True, height=115)
                    ui.Label('Hand gesture only: blue direction cone, orange straight angle, pink fold angle. Wrist anchored reference bounds; no finger pass/fail.', word_wrap=True, height=75)
        self.paths = actor_paths.get('g1', {})
        self.wrist = self.paths.get('right_wrist_yaw_link') or self.paths.get('left_wrist_yaw_link')
        if stage.GetPrimAtPath('/World/ThresholdReference'):
            stage.RemovePrim('/World/ThresholdReference')
        self.root = UsdGeom.Xform.Define(stage, '/World/ThresholdReference')
        self.move = self.root.AddTranslateOp()
        self.curves = []
        for name, color in [('Alignment', (0.05, .65, 1)), ('Straight', (1, .55, .1)), ('Folded', (1, .2, .65))]:
            curve = UsdGeom.BasisCurves.Define(stage, '/World/ThresholdReference/' + name)
            curve.CreateTypeAttr('linear')
            curve.CreateWrapAttr('nonperiodic')
            curve.CreateWidthsAttr([.004])
            curve.SetWidthsInterpolation('constant')
            curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            self.curves.append(curve)
        self.update()

    def body(self):
        changes = {}
        for f in self.fields:
            model = self.models[f['path']]
            value = model.get_value_as_int() if f['integer'] else model.get_value_as_float()
            # Kit float models use float32. Do not turn untouched originals into rounding edits.
            if not math.isclose(value, f['original'], rel_tol=1e-7, abs_tol=1e-9):
                changes[f['path']] = value
        return {'changes': changes,
                'status': self.review_status.get_value_as_string(), 'notes': self.notes.get_value_as_string(),
                'review_window': self.review_window}

    def mark(self, key):
        self.review_window[key] = float(self.timeline.get_current_time())
        self.message = 'Review interval: ' + str(self.review_window)

    def save(self, advance=False):
        from threshold_review import persist_review
        try:
            _, dest = persist_review(self.row, self.body(), self.packet['criteria_commit'])
            self.message = 'SAVED: ' + str(dest)
            if advance:
                self.finished = True
        except (ValueError, OSError, KeyError) as exc:
            self.message = 'SAVE REJECTED: ' + str(exc)

    def next_clip(self):
        self.finished = True

    def reset(self):
        for f in self.fields:
            self.models[f['path']].set_value(f['original'])
        self.message = 'Reset in memory. Save to persist.'

    def update(self):
        from pxr import UsdGeom, Usd, Gf
        t = self.timeline.get_current_time()
        if self.wrist:
            matrix = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.wrist)).ComputeLocalToWorldTransform(Usd.TimeCode(t * self.stage.GetTimeCodesPerSecond()))
            self.move.Set(matrix.ExtractTranslation())
        value = {path.split('.')[-1]: model.get_value_as_float() for path, model in self.models.items()}
        if any(not math.isfinite(v) or v < 0 for v in value.values()):
            self.root.GetPrim().GetAttribute('visibility').Set('invisible') if self.root.GetPrim().HasAttribute('visibility') else UsdGeom.Imageable(self.root).CreateVisibilityAttr('invisible')
            self.status.text = 'INVALID PARAMETER: nonnegative finite values required'
            return
        UsdGeom.Imageable(self.root).CreateVisibilityAttr('inherited' if self.packet['record']['group']['checker_id'] == 'hand_gesture' else 'invisible')
        points, counts = [], []
        if 'vertical_alignment_min' in value:
            a = math.acos(max(0, min(1, value['vertical_alignment_min'])))
            sign = -1 if self.group == 'thumb_down' else 1
            ring = [(math.sin(a) * .2 * math.cos(i * math.tau / 48), math.sin(a) * .2 * math.sin(i * math.tau / 48), sign * math.cos(a) * .2) for i in range(49)]
            points.extend(ring); counts.append(len(ring))
            for i in range(0, 48, 6):
                points.extend([(0, 0, 0), ring[i]]); counts.append(2)
        elif 'tip_separation_min_m' in value:
            r = value['tip_separation_min_m']
            points = [(r * math.cos(i * math.tau / 48), r * math.sin(i * math.tau / 48), 0) for i in range(49)]
            counts = [49]
        self.curves[0].GetPointsAttr().Set([Gf.Vec3f(*p) for p in points])
        self.curves[0].GetCurveVertexCountsAttr().Set(counts)
        for curve, key in zip(self.curves[1:], ('straight_angle_max_rad', 'folded_angle_min_rad')):
            a = min(math.pi, value.get(key, 0))
            pts = [(0, 0, 0)] + [(.13 * math.sin(a * i / 32), 0, .13 * math.cos(a * i / 32)) for i in range(33)] + [(0, 0, 0)]
            curve.GetPointsAttr().Set([Gf.Vec3f(*p) for p in pts])
            curve.GetCurveVertexCountsAttr().Set([len(pts)])
        from threshold_review import validate_review
        try:
            validate_review(self.row, self.body())
            validation = 'Parameter validation: OK (not task success)'
        except ValueError as exc:
            validation = 'INVALID: ' + str(exc)
        self.status.text = f't = {t:.2f} s\n' + validation + '\n' + self.message

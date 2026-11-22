"""Actual PhysX measurement traces, normalized against editable thresholds."""
import math


class MetricPlots:
    def __init__(self,panel,spec):
        import omni.ui as ui
        self.panel=panel;self.spec=spec;self.rows={}
        state_rules=panel.row['config'].get('task_rules',{}).get('object_state')
        if spec['goals'] and state_rules:
            metrics=[('region_tolerance_m','maximum goal-region corner violation (m)','max'),('support_force_min_N','minimum measured goal-support force (N)','min'),('release_force_max_N','maximum hand contact on placed objects (N)','max')]
            if state_rules.get('upright_objects'):metrics.append(('upright_max_angle_rad','maximum named-container tilt (rad)','max'))
            if 'residue' in spec:metrics += [('residue_max','modeled board residue fraction','max'),('occupancy_max','board object count','max')]
        elif spec['goals']:
            metrics=[('containment_min','minimum object containment','min'),('max_speed_m_s','maximum object speed (m/s)','max'),
                     ('contact_area_min_m2','minimum modeled contact footprint (m2)','min')]
            if 'residue' in spec:metrics += [('residue_max','board residue fraction','max'),('occupancy_max','board object count','max')]
        elif 'headphone' in spec:
            distance='wear_distance_max_m' if spec['task_group']=='headphone_put_on' else 'detach_distance_min_m'
            force='head_support_min_N' if spec['task_group']=='headphone_put_on' else 'head_support_max_N'
            metrics=[(distance,'both earcup distances (worst, m)','max' if distance.startswith('wear') else 'min'),
                     (force,'head support force (N)','min' if force.endswith('min_N') else 'max')]
            if spec['task_group']=='headphone_put_on':metrics.append(('hand_support_max_N','hand support force (N)','max'))
        else:metrics=[('lid_gap_min_m','lid gap (m)','min'),('aperture_min','free opening fraction','min')]
        if state_rules:metrics += [('rest_speed_max_m_s','maximum measured object speed (m/s)','max'),('rest_angular_speed_max_rad_s','maximum measured object angular speed (rad/s)','max')]
        # Keep traces visible while the user scrolls the threshold controls.
        self.window=ui.Window('Measured threshold effects',width=780,height=360,position_x=20,position_y=430)
        with self.window.frame,ui.ScrollingFrame():
            with ui.VStack(height=0,spacing=4):
                ui.Label('MEASURED TRACE / EDITABLE THRESHOLD',height=22)
                ui.Label('Green: measured value / threshold. Orange: threshold = 1. Blue: selected final window. Gray: unavailable measurement. Values above 2 are clipped visually.',word_wrap=True,height=65)
                self.clock=ui.Label('',height=22)
                for key,label,direction in metrics:
                    text=ui.Label(label,height=32,word_wrap=True)
                    with ui.ZStack(height=65):
                        selection=ui.Plot(ui.Type.HISTOGRAM,0.,2.,0.,0.,style={'color':0x334488ff,'background_color':0x00000000})
                        curve=ui.Plot(ui.Type.LINE,0.,2.,0.,0.,style={'color':0xff66dd66,'background_color':0x00000000})
                        threshold=ui.Plot(ui.Type.LINE,0.,2.,1.,1.,style={'color':0xff3399ff,'background_color':0x00000000})
                        unknown=ui.Plot(ui.Type.HISTOGRAM,0.,2.,0.,0.,style={'color':0xff555555,'background_color':0x00000000})
                    self.rows[key]=(text,selection,curve,threshold,direction,unknown)

    def update(self,frames,config,window):
        if not frames:return
        state_rules=config.get('task_rules',{}).get('object_state')
        from motion_criteria import leaves
        values={p.split('.')[-1]:v for section in ('target_rules','task_rules','time_window_rules') for p,v in leaves(config[section],section)}
        end=frames[-1]['t'];start=end-values['hold_s']
        if window.get('start_s') is not None:start=window['start_s']
        if window.get('end_s') is not None:end=window['end_s']
        self.clock.text=f"Recorded t={frames[0]['t']:.2f}..{frames[-1]['t']:.2f}s | window {start:.2f}..{end:.2f}s"
        for key,(text,selection,curve,threshold,direction,unknown) in self.rows.items():
            trace=[]
            for frame in frames:
                m=frame['measurements']
                if key in m.get('object_state_metrics',{}).get('value',{}):
                    value=m['object_state_metrics']['value'][key]
                elif state_rules and key in state_rules:value=0.
                elif key in ('containment_min','max_speed_m_s','contact_area_min_m2'):
                    field={'containment_min':'contained_fraction','max_speed_m_s':'speed_m_s','contact_area_min_m2':'contact_area_m2'}[key]
                    observations=[o[field] for o in m['inventory']['value'].values()]
                    value=max(observations) if key=='max_speed_m_s' else min(observations)
                elif key in ('wear_distance_max_m','detach_distance_min_m'):
                    d=m['earcup_distances']['value'];value=max(d) if direction=='max' else min(d)
                else:
                    name={'head_support_min_N':'head_support_force','head_support_max_N':'head_support_force',
                          'hand_support_max_N':'hand_support_force','lid_gap_min_m':'lid_gap','aperture_min':'aperture_fraction',
                          'residue_max':'residue_fraction','occupancy_max':'board_occupants'}[key]
                    value=m[name]['value'];value=len(value) if key=='occupancy_max' else value
                trace.append(float(value))
            limit=float(values[key]);scale=limit if limit>0 else 1.
            invalid=[(key=='contact_area_min_m2' and not f['measurements']['inventory']['valid']) or (bool(state_rules) and key in state_rules and not f['measurements'].get('object_state_metrics',{}).get('valid',False)) for f in frames]
            unavailable=any(invalid)
            curve.visible=True
            curve.set_data(*[float(max(0.,min(2.,v/scale))) for v in trace])
            threshold.set_data(*[limit/scale for _ in trace])
            selection.set_data(*[2. if start-1e-8<=f['t']<=end+1e-8 else 0. for f in frames])
            unknown.set_data(*[2. if v else 0. for v in invalid])
            text.text=f"{key}: "+('UNAVAILABLE now' if invalid[-1] else f'measured {trace[-1]:.5g}')+(' | gray frames unavailable' if unavailable else '')+f" | {'>=' if direction=='min' else '<='} {limit:.5g}"

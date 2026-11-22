"""Independent measured geometry for authored spread/wipe material tasks.

No action, elapsed-time, or controller-progress signal changes these outcomes.
The spatial discretization and thresholds are fixed before physics trials.
"""
from __future__ import annotations

import copy
import numpy as np

SPREAD = dict(coverage_min=.8, coverage_gain_min=.5, thickness_cv_max=.5,
              hold_s=.5, max_gap_s=.1, side_m=.13, grid_size=208,
              particle_footprint_radius_m=.0015, support_height_tolerance_m=.018,
              measurement_version='refined_particle_disks_volume_conserving_v2')
CLEAN = dict(residue_max=.005, removed_fraction_min=.90, initial_residue_min=.05,
             hold_s=.5, max_gap_s=.1, pan_radius_m=.10, grid_size=100,
             dirt_side_m=.006, support_height_tolerance_m=.015,
             tool_contact_impulse_min_N_s=.001)


OUTWARD_STROKES = ('center_to_left', 'center_to_right', 'center_to_bottom', 'center_to_top')
DIAGONAL_STROKES = ('center_to_top_right', 'center_to_top_left',
                    'center_to_bottom_left', 'center_to_bottom_right')
CORNER_TRANSFERS = ('transfer_top_right', 'transfer_top_left',
                    'transfer_bottom_left', 'transfer_bottom_right')
EDGEWISE_TRANSFERS = ('edgewise_top_right', 'edgewise_top_left',
                     'edgewise_bottom_left', 'edgewise_bottom_right')
PITCHED_TRANSFERS = ('pitched_edgewise_top_right', 'pitched_edgewise_top_left',
                    'pitched_edgewise_bottom_left', 'pitched_edgewise_bottom_right')


def spread_particle_layout(center, surface_z, resolution=1):
    """Subdivide the initial particles while preserving occupied bounds/centroid.

    Resolution 1 reproduces the existing 3 mm centers. Resolution 2 replaces
    each point with eight 1.5 mm cells; callers divide each particle's mass and
    volume by eight. This initialization helper is never used during execution.
    """
    c=np.asarray(center,float)
    if resolution not in (1,2) or c.shape!=(2,) or not np.isfinite(c).all() or not np.isfinite(surface_z):
        raise ValueError('Invalid initial particle geometry or resolution')
    base=np.asarray([[c[0]-.015+i*.003,c[1]-.0465+j*.003,surface_z+.003+k*.003]
                     for k in range(10) for j in range(32) for i in range(11)])
    offsets=(np.arange(resolution)+.5)/resolution-.5
    offset=np.asarray([[x,y,z] for z in offsets for y in offsets for x in offsets])*.003
    return (base[:,None,:]+offset[None,:,:]).reshape(-1,3)


def corner_transfer_geometry(target, blade_length_m, blade_width_m=.015, side_m=.13, *, axis_travel_m=.020):
    """Short outward tool paths near corners; no particle or scoring updates.

    All rotated blade corners stay at least 1 mm inside the support. The start
    lies at most 20 mm inward along each axis, so this moves a local material patch
    instead of plowing through the entire central deposit.
    """
    if target not in CORNER_TRANSFERS:raise ValueError('Unknown corner transfer')
    values=np.asarray([blade_length_m,blade_width_m,side_m,axis_travel_m],float)
    if not np.isfinite(values).all() or np.any(values<=0):raise ValueError('Invalid blade/support dimensions')
    if axis_travel_m>.020:raise ValueError('Local corner axis travel must be at most 20 mm')
    angle=[np.pi/4,3*np.pi/4,-3*np.pi/4,-np.pi/4][CORNER_TRANSFERS.index(target)]
    axis_end=side_m/2-(blade_length_m+blade_width_m)/(2*np.sqrt(2))-.001
    if axis_end<=axis_travel_m:raise ValueError('Blade too large for a local corner transfer')
    signs=np.sign([np.cos(angle),np.sin(angle)])
    yaw=(angle+np.pi/2)%np.pi-np.pi/2
    return signs*(axis_end-axis_travel_m),signs*axis_end,yaw


def edgewise_transfer_geometry(target, blade_length_m, blade_width_m=.015, side_m=.13, *, particle_rest_offset_m=.002):
    """Explicit long-axis-first local transfer with particle-expanded edge margin.

    The leading face is the blade's short dimension. The entire solid footprint
    ends one particle-solid rest offset plus 1 mm inside the support; callers
    lift vertically at this endpoint. This is geometry, not a spill guarantee.
    """
    if target not in EDGEWISE_TRANSFERS:raise ValueError('Unknown edgewise transfer')
    values=np.asarray([blade_length_m,blade_width_m,side_m,particle_rest_offset_m],float)
    if not np.isfinite(values).all() or np.any(values<=0):raise ValueError('Invalid edgewise blade/support geometry')
    angle=[np.pi/4,3*np.pi/4,-3*np.pi/4,-np.pi/4][EDGEWISE_TRANSFERS.index(target)]
    axis_end=side_m/2-(blade_length_m+blade_width_m)/(2*np.sqrt(2))-particle_rest_offset_m-.001
    if axis_end<=.020:raise ValueError('Blade too large for the bounded edgewise transfer')
    signs=np.sign([np.cos(angle),np.sin(angle)])
    yaw=angle%np.pi-np.pi/2
    return signs*(axis_end-.020),signs*axis_end,yaw


def pitched_transfer_geometry(target, blade_length_m, blade_width_m=.015, blade_thickness_m=.010,
                              side_m=.13, *, particle_rest_offset_m=.002, tip_clearance_m=.0038):
    """Four-degree leading-tip-down rigid pose; no material or score updates.

    All eight solid corners remain one particle-solid rest offset plus 1 mm
    inside the support. The caller must lift the tip 20 mm, level while clear,
    and then retract high; a direct pitched high retract is not qualified.
    """
    if target not in PITCHED_TRANSFERS:raise ValueError('Unknown pitched transfer')
    size=np.asarray([blade_width_m,blade_length_m,blade_thickness_m],float)
    values=np.r_[size,side_m,particle_rest_offset_m,tip_clearance_m]
    if not np.isfinite(values).all() or np.any(values<=0) or tip_clearance_m>=2*particle_rest_offset_m:
        raise ValueError('Invalid pitched blade/support geometry')
    angle=[np.pi/4,3*np.pi/4,-3*np.pi/4,-np.pi/4][PITCHED_TRANSFERS.index(target)]
    direction=np.array([np.cos(angle),np.sin(angle)]);yaw=angle%np.pi-np.pi/2
    rz=np.array([[np.cos(yaw),-np.sin(yaw),0.],[np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])
    forward_sign=float(np.sign(rz[:2,1]@direction));pitch=-forward_sign*np.deg2rad(4.)
    rx=np.array([[1.,0.,0.],[0.,np.cos(pitch),-np.sin(pitch)],[0.,np.sin(pitch),np.cos(pitch)]])
    rotation=rz@rx;half=size/2;extent=np.abs(rotation)@half
    end=np.sign(direction)*(side_m/2-particle_rest_offset_m-.001-extent[:2])
    if np.any(abs(end)<=.020):raise ValueError('Blade too large for the bounded pitched transfer')
    start=end-np.sign(direction)*.020
    leading_lower=rotation@np.array([0.,forward_sign*half[1],-half[2]])
    z=tip_clearance_m-leading_lower[2]
    return dict(start_center_offset_m=np.r_[start,z],end_center_offset_m=np.r_[end,z],
                target_rotation=rotation,level_rotation=rz,yaw_rad=yaw,
                tip_start_offset_m=np.r_[start,z]+leading_lower,tip_end_offset_m=np.r_[end,z]+leading_lower,
                pitch_degrees=4.,lift_before_level_m=.020,solid_edge_clearance_m=particle_rest_offset_m+.001)


def spread_stroke_geometry(target, extent):
    """Bounded tool travel in the support plane; never a material-state update.

    Half strokes divide a central deposit before either side is swept away.
    Full strokes retain their original endpoints. Rotation is commanded above
    the work surface by the caller, using the existing physical yaw drive.
    """
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError('Stroke extent must be finite and positive')
    if target in DIAGONAL_STROKES:
        angle=dict(zip(DIAGONAL_STROKES,[np.pi/4,3*np.pi/4,-3*np.pi/4,-np.pi/4]))[target]
        # The rectangular blade has half-turn symmetry. Use its equivalent
        # orientation within +/-90 degrees to avoid a needless 270-degree
        # drive reversal between adjacent diagonal strokes.
        yaw=(angle+np.pi/2)%np.pi-np.pi/2
        return np.zeros(2),extent*np.array([np.cos(angle),np.sin(angle)]),yaw
    directions = {'left_to_right': (0, 1), 'right_to_left': (0, -1),
                  'bottom_to_top': (1, 1), 'top_to_bottom': (1, -1),
                  'center_to_left': (0, -1), 'center_to_right': (0, 1),
                  'center_to_bottom': (1, -1), 'center_to_top': (1, 1)}
    if target not in directions:
        raise ValueError('Unknown spread stroke')
    axis, direction = directions[target]
    start = np.zeros(2); end = np.zeros(2)
    if target not in OUTWARD_STROKES:
        start[axis] = -direction * extent
    end[axis] = direction * extent
    return start, end, (np.pi / 2 if axis == 1 else 0.)


def spread_clearance_sanity(clearance_m, rest_offset_m=.002, *, plowing=False, resolution=1):
    """Check the declared flat-surface particle-center corridor, not task success.

    The authored particle rest offset defaults to 2 mm at each solid surface.
    This one-dimensional check does not validate transient contacts or rheology.
    """
    if resolution not in (1,2):raise ValueError('Unsupported particle resolution')
    clearance=float(clearance_m);rest=float(rest_offset_m);contact=.0025/resolution
    if not np.isfinite(rest) or not .0015/resolution<=rest<=.002/resolution:
        raise ValueError('Particle-solid rest offset must be in [0.0015, 0.002] m divided by resolution')
    if plowing:
        if not np.isfinite(clearance) or not .0005<=clearance<2*rest:
            raise ValueError('Plowing blade requires positive bread clearance of at least 0.5 mm and less than twice the particle rest offset')
    elif not np.isfinite(clearance) or clearance<=2*rest:
        raise ValueError('Spread clearance must leave a positive particle-center corridor above both particle-solid rest offsets')
    return dict(clearance_m=clearance,particle_rest_offset_m=rest,
                particle_contact_offset_m=contact,
                flat_particle_center_corridor_m=[rest,clearance-rest],
                corridor_width_m=clearance-2*rest,
                flat_blade_geometric_proximity_height_m=clearance-contact,
                particle_can_rest_under_blade=clearance>2*rest,
                contact_mode='plow_material_around_blade' if plowing else 'material_can_pass_under_blade',
                scope='Geometric preflight only; physical contacts and task success require measured simulation')


def spreading(points, center, surface_z, particle_volume_m3, *, grid_size=None):
    """Disk footprint union and volume-conserving column thickness on bread.

    Each retained particle distributes its declared volume uniformly across its
    intersected grid cells. Empty cells remain zero and count in thickness CV.
    Material above the support band does not count as bread coverage.
    """
    p=np.asarray(points,dtype=float); c=np.asarray(center,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
        raise ValueError('Invalid particle state')
    grid_size=grid_size or SPREAD['grid_size'];side=SPREAD['side_m'];cell=side/grid_size
    radius=SPREAD['particle_footprint_radius_m'];pad=int(np.ceil(radius/cell))+1
    band=(p[:,2]>=surface_z-.001)&(p[:,2]<=surface_z+SPREAD['support_height_tolerance_m'])
    q=p[band];near=(np.abs(q[:,:2]-c[:2])<=side/2+radius).all(1);q=q[near]
    if len(q):
        base=np.floor((q[:,:2]-c[:2]+side/2)/cell-.5).astype(int)
        offsets=np.array([(x,y) for y in range(-pad,pad+1) for x in range(-pad,pad+1)])
        # The particle's fractional pixel coordinate lies in [0, 1). Exclude
        # only offsets too far from that entire square to intersect its disk.
        # Keep row order and the original exact disk test/accumulation below.
        # A coordinate-scaled guard conservatively includes rounding cases.
        rounding_guard=64*np.finfo(float).eps*max(1.,float(np.max(np.abs(c[:2]))))/cell
        nearest=np.maximum(np.maximum(-offsets,offsets-1),0).astype(float)
        offsets=offsets[(nearest**2).sum(1)<=(radius/cell+rounding_guard)**2]
        ix=base[:,None,0]+offsets[None,:,0];iy=base[:,None,1]+offsets[None,:,1]
        xx=(ix+.5)*cell-side/2+c[0];yy=(iy+.5)*cell-side/2+c[1]
        disk=(xx-q[:,None,0])**2+(yy-q[:,None,1])**2<=radius**2
        count=disk.sum(1);inside=disk&(ix>=0)&(ix<grid_size)&(iy>=0)&(iy<grid_size)
        weights=np.broadcast_to((particle_volume_m3/(np.maximum(1,count)*cell*cell))[:,None],ix.shape)
        thickness=np.bincount((iy*grid_size+ix)[inside],weights=weights[inside],minlength=grid_size**2).reshape(grid_size,grid_size)
    else:thickness=np.zeros((grid_size,grid_size))
    covered=thickness>0
    mean=float(thickness.mean())
    return dict(coverage_fraction=float(covered.mean()),
                thickness_cv=float(thickness.std()/mean) if mean>0 else 1e6,
                mean_thickness_m=mean, deposited_volume_m3=float(thickness.sum()*cell*cell),
                count_in_height_band=int(band.sum()), particle_count=len(p),
                finite=True)


def stationary_pause(frames,speed_limit_m_s=.01):
    """One explicit hold's measured continuous time; never nominal duration."""
    times=np.array([f['t'] for f in frames]);pos=np.array([f['tool_position_m'] for f in frames])
    if len(times)<2 or not np.isfinite(pos).all():return dict(actual_s=0.,still=False,max_speed_m_s=None)
    valid=np.diff(times)>1e-9
    speed=np.linalg.norm(np.diff(pos,axis=0)[valid],axis=-1)/np.diff(times)[valid]
    return dict(start_s=float(times[0]),end_s=float(times[-1]),actual_s=float(times[-1]-times[0]),
                max_speed_m_s=float(speed.max()) if len(speed) else None,
                still=bool(len(speed) and speed.max()<=speed_limit_m_s),speed_limit_m_s=speed_limit_m_s)


def cleaning(points, center, surface_z):
    """Union projected dirt area on the pan; dirt identities are never deleted."""
    p=np.asarray(points,dtype=float);c=np.asarray(center,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
        raise ValueError('Invalid dirt state')
    r=CLEAN['pan_radius_m'];n=CLEAN['grid_size'];u=(np.arange(n)+.5)*(2*r/n)-r
    xx,yy=np.meshgrid(u+c[0],u+c[1],indexing='xy')
    pan=(xx-c[0])**2+(yy-c[1])**2<=r*r;dirty=np.zeros_like(pan)
    band=(p[:,2]>=surface_z-.002)&(p[:,2]<=surface_z+CLEAN['support_height_tolerance_m'])
    h=CLEAN['dirt_side_m']/2
    for q in p[band]:dirty|=(np.abs(xx-q[0])<=h)&(np.abs(yy-q[1])<=h)
    inside=(np.linalg.norm(p[:,:2]-c[:2],axis=1)<=r+h)&band
    return dict(residue_fraction=float((dirty&pan).sum()/pan.sum()),
                dirt_remaining_count=int(inside.sum()), dirt_count=len(p),finite=True)


def check_clean(initial, frames, contact_impulse):
    """Versioned new task criterion for a rigid-pad/loose-residue surrogate."""
    if not frames:return dict(outcome='NOT_EVALUABLE',reason='No measured frames')
    end=frames[-1]['t'];tail=[f for f in frames if f['t']>=end-CLEAN['hold_s']-1e-9]
    t=np.array([f['t'] for f in tail]);begin=initial['metrics']
    checks={
        'window':len(t)>1 and t[-1]-t[0]>=CLEAN['hold_s']-1e-8 and np.max(np.diff(t))<=CLEAN['max_gap_s']+1e-8,
        'initial_dirty':begin['residue_fraction']>=CLEAN['initial_residue_min'],
        'identities_conserved':all(f['metrics']['dirt_count']==begin['dirt_count'] for f in frames),
        'residue':all(f['metrics']['residue_fraction']<=CLEAN['residue_max'] for f in tail),
        'removed':all(f['metrics']['dirt_remaining_count']<=begin['dirt_remaining_count']*(1-CLEAN['removed_fraction_min']) for f in tail),
        'actual_tool_contact':contact_impulse>=CLEAN['tool_contact_impulse_min_N_s'],
    }
    checks={k:bool(v) for k,v in checks.items()}
    return dict(outcome='PASS' if all(checks.values()) else 'FAIL',checks=checks,
                criteria_version='authored_pan_loose_residue_v1',thresholds=CLEAN,
                scope='Authored rigid towel-pad / loose dry residue approximation; not cloth-fluid cleaning or source reconstruction')


def released_user_information(row):
    """Preserve mapped source facts separately; never infer missing traits."""
    return {k:copy.deepcopy(row[k]) for k in [
        'user_id','source_subject_id','explicit_persona','available_user_metadata',
        'persona_evidence','condition','metadata'] if k in row}

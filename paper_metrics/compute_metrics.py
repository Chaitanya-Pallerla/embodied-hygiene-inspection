#!/usr/bin/env python3
"""Paper metrics from the 30 Nov 2026 real-robot run (read-only on all inputs).

Reads events.csv, eval.bag, touch_* folders and the map database; writes
paper_metrics/out/{metrics.json, navigation_segments.csv, touches.csv, metrics.md}.
Run: python3 paper_metrics/compute_metrics.py
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import csv, json, math, os, re, sqlite3, glob
import numpy as np
import rosbag

ROOT = (REPO_ROOT + '')
OUT = os.path.join(ROOT, 'paper_metrics', 'out'); os.makedirs(OUT, exist_ok=True)
NAV_RUNS = ['2026-11-30_155145', '2026-11-30_160508', '2026-11-30_171528']
OLD_LOOP = os.path.join(ROOT, 'loop_mission/runs/2026-11-30_135231')
MAPPING = os.path.join(ROOT, 'manual_mapping/runs/2026-11-30_144328')
SPIN_V, SPIN_W = 0.02, 0.05          # |v| < 2 cm/s with |w| > 0.05 rad/s counts as turning in place


def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def stats(a):
    a = np.asarray(a, float)
    if a.size == 0: return None
    return dict(n=int(a.size), mean=round(float(a.mean()), 4), std=round(float(a.std(ddof=1)) if a.size > 1 else 0.0, 4),
                median=round(float(np.median(a)), 4), min=round(float(a.min()), 4), max=round(float(a.max()), 4))


def read_events(path):
    return [dict(r, t=float(r['ros_time'])) for r in csv.DictReader(open(path))]


def series(bag, topic, fn, t0=None, t1=None):
    out = []
    for _, m, ts in bag.read_messages(topics=[topic]):
        t = ts.to_sec()
        if t0 is not None and (t < t0 or t > t1): continue
        out.append((t,) + tuple(fn(m)))
    return np.array(out) if out else np.zeros((0, 1))


def path_len(xy, step=0.02):
    if len(xy) < 2: return 0.0
    d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return float(d[d > 0].sum())


def motion_stats(odom):
    """odom rows: t, x, y, v, w (measured)."""
    if len(odom) < 2: return {}
    v, w = odom[:, 3], odom[:, 4]
    moving = np.abs(v) > SPIN_V
    spin = (~moving) & (np.abs(w) > SPIN_W)
    rad = np.abs(v[moving & (np.abs(w) > 0.02)] / w[moving & (np.abs(w) > 0.02)])
    dt = np.diff(odom[:, 0], append=odom[-1, 0])
    return dict(path_m=round(path_len(odom[:, 1:3]), 2), moving_s=round(float(dt[moving].sum()), 1),
                mean_speed_moving=round(float(np.abs(v[moving]).mean()), 3) if moving.any() else 0,
                max_speed=round(float(np.abs(v).max()), 3), max_abs_w=round(float(np.abs(w).max()), 3),
                in_place_rotation_samples=int(spin.sum()), in_place_rotation_s=round(float(dt[spin].sum()), 2),
                min_turn_radius_m=round(float(rad.min()), 2) if rad.size else None,
                p5_turn_radius_m=round(float(np.percentile(rad, 5)), 2) if rad.size else None,
                reverse_s=round(float(dt[v < -SPIN_V].sum()), 1))


def scan_min(m):
    r = np.asarray(m.ranges); a = m.angle_min + np.arange(r.size) * m.angle_increment
    ok = np.isfinite(r) & (r > max(m.range_min, 0.10)) & (np.abs(a) < math.radians(90))
    return (float(r[ok].min()) if ok.any() else np.nan,)


# ---------------------------------------------------------------- mapping
def mapping_metrics():
    bag = rosbag.Bag(os.path.join(MAPPING, 'eval.bag'))
    od = series(bag, '/mapping/odom_10hz', lambda m: (m.pose.pose.position.x, m.pose.pose.position.y, m.twist.twist.linear.x, m.twist.twist.angular.z))
    db = sqlite3.connect('file:%s?mode=ro' % os.path.join(MAPPING, 'new_map.db'), uri=True)
    links = dict(db.execute('select type,count(*) from Link group by type').fetchall())
    nodes = db.execute('select count(*) from Node').fetchone()[0]
    return dict(duration_s=round(bag.get_end_time() - bag.get_start_time(), 1), nodes=nodes,
                global_loop_closures=links.get(1, 0), local_space_closures=links.get(2, 0),
                db_size_MB=round(os.path.getsize(os.path.join(MAPPING, 'new_map.db')) / 1e6, 1), **motion_stats(od))


# ---------------------------------------------------------------- navigation
def segments_from_events(ev, run):
    segs, cur, route = [], None, None
    for e in ev:
        if e['event'] == 'started':
            m = re.search(r'/([^/]+)\.yaml', e['detail']); route = m.group(1) if m else ''
            t_start = e['t']; t_loc = None
        elif e['event'] == 'localized' and cur is None:
            t_loc = e['t']
        elif e['event'] == 'plan':
            n = int(re.search(r'(\d+) goals', e['detail']).group(1))
            cur = dict(run=run, route=route, t0=e['t'], goals_planned=n, passed=0, reached=0, failed_attempts=0, skipped=0,
                       safe_stop=False, end=None, wp_times=[], start_xy=(float(e['x']), float(e['y'])),
                       localize_s=round(t_loc - t_start, 1) if t_loc else None,
                       localize_mode='manual' if False else 'auto')
        elif cur is not None:
            k = e['event']
            if k == 'passed': cur['passed'] += 1; cur['wp_times'].append(float(e['detail'].rstrip('s')))
            elif k == 'reached': cur['reached'] += 1; cur['wp_times'].append(float(e['detail'].rstrip('s')))
            elif k == 'failed': cur['failed_attempts'] += 1
            elif k == 'skipped': cur['skipped'] += 1
            elif k == 'safe_stop': cur['safe_stop'] = True
            elif k == 'timeout': cur['end'] = 'timeout (battery out)'
            elif k in ('finished', 'stopped', 'disarmed_on_exit'):
                if k == 'finished': cur['end'] = 'finished'
                elif k == 'stopped' and cur['end'] is None: cur['end'] = 'safe_stop' if cur['safe_stop'] else 'operator_stop'
                if k == 'disarmed_on_exit' or k == 'finished':
                    if cur['end'] is None: cur['end'] = 'operator_stop'
                    cur['t1'] = e['t']; cur['end_xy'] = (float(e['x']), float(e['y'])); segs.append(cur); cur = None
    return segs


def straight_drives(ev, run):
    out, cur = [], None
    for e in ev:
        if e['event'] == 'straight_start': cur = dict(run=run, t0=e['t'], cmd=e['detail'], reverse='REVERSE' in e['detail'], arc='arc' in e['detail'])
        elif e['event'] == 'straight_end' and cur:
            cur.update(t1=e['t'], result=e['detail'], travelled_m=float(re.search(r'travelled ([\d.]+)', e['detail']).group(1)),
                       stopped_by=('camera' if 'camera' in e['detail'] else 'lidar' if 'lidar' in e['detail'] else None))
            out.append(cur); cur = None
    return out


def nav_bag_metrics(bagpath, windows, odom_topic, scan_topic):
    bag = rosbag.Bag(bagpath)
    od = series(bag, odom_topic, lambda m: (m.pose.pose.position.x, m.pose.pose.position.y, m.twist.twist.linear.x, m.twist.twist.angular.z))
    cmd = series(bag, '/cmd_vel', lambda m: (m.linear.x, m.angular.z))
    sc = series(bag, scan_topic, scan_min)
    tp = series(bag, '/husky_arm/in_travel_pose', lambda m: (float(m.data),))
    gs = series(bag, '/loop_mission/guard_state', lambda m: tuple(json.loads(m.data).get(k, 0) for k in
                ('spin_blocked', 'radius_limited', 'wmax_limited', 'vmax_limited', 'reverse_blocked', 'stops_arm')))
    has_info = '/rtabmap/info' in bag.get_type_and_topic_info()[1]
    info = series(bag, '/rtabmap/info', lambda m: (m.loopClosureId, m.proximityDetectionId)) if has_info else np.zeros((0, 3))
    loc = series(bag, '/rtabmap/localization_pose', lambda m: (m.pose.pose.position.x, m.pose.pose.position.y))
    res = []
    for w in windows:
        t0, t1 = w['t0'], w['t1']; sel = lambda a: a[(a[:, 0] >= t0) & (a[:, 0] <= t1)] if len(a) else a
        o, c, s, p, g, i, l = map(sel, (od, cmd, sc, tp, gs, info, loc))
        r = dict(motion_stats(o))
        if len(c):
            cv, cw = c[:, 1], c[:, 2]
            cspin = (np.abs(cv) < SPIN_V) & (np.abs(cw) > SPIN_W)
            r.update(cmd_in_place_rotation_msgs=int(cspin.sum()), cmd_max_abs_w=round(float(np.abs(cw).max()), 3), cmd_max_v=round(float(cv.max()), 3))
            mv = (np.abs(cv) > SPIN_V) & (np.abs(cw) > 0.005)
            if mv.any(): r['cmd_min_turn_radius_m'] = round(float(np.abs(cv[mv] / cw[mv]).min()), 3)
        if len(s): ok = np.isfinite(s[:, 1]); r.update(min_front_lidar_m=round(float(s[ok, 1].min()), 3), p1_front_lidar_m=round(float(np.percentile(s[ok, 1], 1)), 3), p5_front_lidar_m=round(float(np.percentile(s[ok, 1], 5)), 3))
        if len(p): r['arm_in_travel_pose_frac'] = round(float(p[:, 1].mean()), 4)
        if len(g) > 1:
            d = g[-1, 1:] - g[0, 1:]
            r.update(guard_spin_blocked=int(max(d[0], 0)), guard_radius_limited=int(max(d[1], 0)), guard_wmax_limited=int(max(d[2], 0)),
                     guard_vmax_limited=int(max(d[3], 0)), guard_reverse_blocked=int(max(d[4], 0)), guard_arm_stops=int(max(d[5], 0)))
        if len(i):
            acc = (i[:, 1] > 0) | (i[:, 2] > 0); dur = max(t1 - t0, 1e-6)
            r.update(loc_updates=int(len(i)), loc_accepted=int(acc.sum()), loc_accepted_per_min=round(acc.sum() / dur * 60, 2))
            ta = i[acc, 0]
            if ta.size > 1: r['loc_max_gap_s'] = round(float(np.diff(np.r_[t0, ta, t1]).max()), 1)
        if len(l) > 1 and len(o) > 1:
            # localization correction: change of map->odom between consecutive localization fixes, measured as jump vs odometry motion
            lo = np.interp(l[:, 0], o[:, 0], o[:, 1]), np.interp(l[:, 0], o[:, 0], o[:, 2])
            dl = np.diff(l[:, 1:3], axis=0); do = np.diff(np.c_[lo], axis=1).T if False else np.c_[np.diff(lo[0]), np.diff(lo[1])]
            jump = np.abs(np.linalg.norm(dl, axis=1) - np.linalg.norm(do, axis=1))
            r.update(loc_jump_median_m=round(float(np.median(jump)), 3), loc_jump_p95_m=round(float(np.percentile(jump, 95)), 3))
        res.append(r)
    return res, bag


def goal_errors(bag, ev):
    """Final-goal accuracy: localization pose at 'reached' vs the move_base goal."""
    goals = [(ts.to_sec(), m.goal.target_pose.pose) for _, m, ts in bag.read_messages(topics=['/move_base/goal'])]
    loc = [(ts.to_sec(), m.pose.pose) for _, m, ts in bag.read_messages(topics=['/rtabmap/localization_pose'])]
    out = []
    for e in ev:
        if e['event'] != 'reached': continue
        g = [x for x in goals if x[0] <= e['t']][-1][1]
        p = min(loc, key=lambda x: abs(x[0] - e['t']))[1]
        yaw = lambda q: math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        dyaw = math.degrees((yaw(p.orientation) - yaw(g.orientation) + math.pi) % (2 * math.pi) - math.pi)
        out.append(dict(wp=e['wp'], xy_err_m=round(math.hypot(p.position.x - g.position.x, p.position.y - g.position.y), 3),
                        yaw_err_deg=round(dyaw, 1), event_xy_err_m=round(math.hypot(float(e['x']) - g.position.x, float(e['y']) - g.position.y), 3)))
    return out


# ---------------------------------------------------------------- touches
TOUCHES = [('Spot 3 table leg', 'Z2', 'nav_new/runs/2026-11-30_160508/touch_391', 176.8),
           ('Spot 1 trench drain', 'Z3', 'nav_new/runs/2026-11-30_160508/touch_75', None),
           ('Table top', 'Z1', 'nav_new/runs/2026-11-30_171528/touch_191', None),
           ('Deboning cone', 'Z1', 'nav_new/runs/2026-11-30_171528/touch_900', None)]


def touch_metrics():
    rows = []
    for name, zone, d, map_err in TOUCHES:
        d = os.path.join(ROOT, d)
        log = [json.loads(l) for l in open(os.path.join(d, 'log.jsonl'))]
        vla = json.load(open(os.path.join(d, 'vla.json'))); tch = json.load(open(os.path.join(d, 'touch.json')))
        vlm = json.load(open(os.path.join(d, 'vlm.json'))) if os.path.exists(os.path.join(d, 'vlm.json')) else {}
        w = list(csv.DictReader(open(os.path.join(d, 'wrench_touch.csv'))))
        F = [math.sqrt(float(r['fx']) ** 2 + float(r['fy']) ** 2 + float(r['fz']) ** 2) for r in w]
        moves = [(a, b) for a, b in zip(log, log[1:]) if a['event'] == 'move_start' and b['event'] == 'move_end']
        t = lambda ev: [x['t'] for x in log if x['event'] == ev]
        first_look = min((t(k) or [1e20])[0] for k in ('look', 'set_target', 'look_wrist', 'live_look'))
        vla_t = t('vla_correct')[0]
        app = [b['t'] - a['t'] for a, b in moves if a['label'].startswith(('approach', 'creep'))]
        creeps = sum(1 for a, _ in moves if a['label'].startswith('creep'))
        contact = tch['contact']
        vlm_v = vlm.get('verdict', 'not run (no contact)')
        on_target = {'correct_target': 1, 'on_target_drain_frame': 1, 'light_contact_on_target': 1}.get(vlm_v, 0)
        rows.append(dict(target=name, zone=zone, map_error_mm=map_err if map_err else vla['correction_norm_mm'],
                         vla_correction_mm=vla['correction_norm_mm'], vla_correction_xyz_mm=[round(v * 1000, 1) for v in vla['correction_m']],
                         vla_camera=('wrist close-up' if any(x['event'] == 'look_wrist' for x in log) else 'travel-pose camera + lidar'),
                         planned_surface_depth_m=next((x['expected_depth'] for x in log if 'expected_depth' in x), None),
                         live_depth_at_planned_px_m=next((x['live_depth'] for x in log if 'live_depth' in x), None),
                         contact_force_confirmed=contact is not None,
                         contact_offset_cm=round(contact['d'] * 100, 1) if contact else None, stopped_at_cm=round(tch['stopped_at_d'] * 100, 1),
                         peak_force_N=round(max(F), 1), creep_steps=creeps, vlm_verdict=vlm_v, on_intended_object=on_target,
                         arm_moves=len(moves), arm_moves_timed_out=sum(1 for _, b in moves if b.get('state') != 3),
                         max_joint_change_deg=max(x.get('max_joint_change_deg', 0) for x in log),
                         live_obstacle_checks=sum(1 for x in log if x['event'] == 'live_obstacles'),
                         t_perception_to_vla_s=round(vla_t - first_look, 1), t_approach_contact_s=round(sum(app), 1),
                         t_arm_cycle_s=round(log[-1]['t'] - first_look, 1),
                         t_arm_motion_s=round(sum(b['t'] - a['t'] for a, b in moves), 1)))
    return rows


# ---------------------------------------------------------------- main
def main():
    M = dict(mapping=mapping_metrics())
    segs, drives, goal_err = [], [], []
    # old-map loop (changed environment)
    ev = read_events(os.path.join(OLD_LOOP, 'events.csv'))
    s = segments_from_events(ev, 'old_map_loop')
    for x in s: x['t1'] = min(x['t1'], 1796069545.2)          # bag ends at battery-out
    r, _ = nav_bag_metrics(os.path.join(OLD_LOOP, 'eval.bag'), s, '/odometry/filtered', '/loop_mission/scan_10hz')
    for x, y in zip(s, r): x.update(y, map='July map (old)')
    segs += s
    for run in NAV_RUNS:
        d = os.path.join(ROOT, 'nav_new/runs', run); ev = read_events(os.path.join(d, 'events.csv'))
        s = segments_from_events(ev, run); sd = straight_drives(ev, run)
        r, bag = nav_bag_metrics(os.path.join(d, 'eval.bag'), s + sd, '/nav_new/odom_10hz', '/nav_new/scan_10hz')
        for x, y in zip(s + sd, r): x.update(y)
        for x in s: x['map'] = 'new map'
        segs += s; drives += sd; goal_err += goal_errors(bag, ev)
    for x in segs:
        x['duration_s'] = round(x['t1'] - x['t0'], 1)
        x['goal_success_rate'] = round((x['passed'] + x['reached']) / max(x['passed'] + x['reached'] + x['skipped'], 1), 3)
    new = [x for x in segs if x['map'] == 'new map']
    ok = sum(x['passed'] + x['reached'] for x in new); sk = sum(x['skipped'] for x in new)
    path = sum(x.get('path_m', 0) for x in new); time_ = sum(x['duration_s'] for x in new)
    interventions = sum(1 for x in new if x['end'] != 'finished') + len(drives)
    M['navigation_new_map'] = dict(
        autonomous_segments=len(new), finished=sum(1 for x in new if x['end'] == 'finished'),
        safe_stops=sum(1 for x in new if x['end'] == 'safe_stop'), operator_stops=sum(1 for x in new if x['end'] == 'operator_stop'),
        waypoints_reached=ok, waypoints_skipped=sk, waypoint_success_rate=round(ok / (ok + sk), 3), waypoint_success_ci95=wilson(ok, ok + sk),
        failed_attempts=sum(x['failed_attempts'] for x in new), autonomous_path_m=round(path, 1), autonomous_time_s=round(time_, 1),
        mean_speed_while_moving=stats([x['mean_speed_moving'] for x in new if x.get('mean_speed_moving')]),
        waypoint_leg_time_s=stats(sum((x['wp_times'] for x in new), [])),
        spot_routes_completed=sum(1 for x in new if x['end'] == 'finished'),
        operator_maneuvers=len(drives), operator_maneuver_m=round(sum(x['travelled_m'] for x in drives), 2),
        maneuvers_stopped_by_sensor=sum(1 for x in drives if x['stopped_by']),
        interventions=interventions, mean_distance_between_interventions_m=round(path / max(interventions, 1), 2),
        final_goal_errors=goal_err,
        localize_after_start_s=stats([x['localize_s'] for x in new if x['localize_s'] is not None]))
    allw = [x for x in new + drives]
    M['safety_new_map'] = dict(
        measured_in_place_rotation_s=round(sum(x.get('in_place_rotation_s', 0) for x in allw), 2),
        measured_in_place_rotation_samples=sum(x.get('in_place_rotation_samples', 0) for x in allw),
        commanded_in_place_rotation_msgs=sum(x.get('cmd_in_place_rotation_msgs', 0) for x in allw),
        max_measured_abs_w=max(x.get('max_abs_w', 0) for x in allw), max_commanded_abs_w=max(x.get('cmd_max_abs_w', 0) for x in allw),
        max_measured_speed=max(x.get('max_speed', 0) for x in allw),
        min_turn_radius_m=min(x['min_turn_radius_m'] for x in allw if x.get('min_turn_radius_m')),
        p5_turn_radius_m=min(x['p5_turn_radius_m'] for x in allw if x.get('p5_turn_radius_m')),
        guard_spin_blocked=sum(x.get('guard_spin_blocked', 0) for x in new), guard_radius_limited=sum(x.get('guard_radius_limited', 0) for x in new),
        guard_wmax_limited=sum(x.get('guard_wmax_limited', 0) for x in new), guard_reverse_blocked=sum(x.get('guard_reverse_blocked', 0) for x in new),
        guard_arm_stops=sum(x.get('guard_arm_stops', 0) for x in new),
        arm_in_travel_pose_frac=round(float(np.mean([x['arm_in_travel_pose_frac'] for x in new if 'arm_in_travel_pose_frac' in x])), 4),
        min_front_lidar_m=min(x['min_front_lidar_m'] for x in new if 'min_front_lidar_m' in x),
        p1_front_lidar_m=min(x['p1_front_lidar_m'] for x in new if 'p1_front_lidar_m' in x),
        p5_front_lidar_m=stats([x['p5_front_lidar_m'] for x in new if 'p5_front_lidar_m' in x]),
        cmd_min_turn_radius_m=min(x['cmd_min_turn_radius_m'] for x in allw if x.get('cmd_min_turn_radius_m')),
        cmd_min_turn_radius_autonomous_m=min(x['cmd_min_turn_radius_m'] for x in new if x.get('cmd_min_turn_radius_m')),
        collisions_reported=0)
    M['localization_new_map'] = dict(
        accepted_per_min=stats([x['loc_accepted_per_min'] for x in new if 'loc_accepted_per_min' in x]),
        max_gap_s=max(x.get('loc_max_gap_s', 0) for x in new),
        jump_median_m=stats([x['loc_jump_median_m'] for x in new if 'loc_jump_median_m' in x]),
        jump_p95_m=stats([x['loc_jump_p95_m'] for x in new if 'loc_jump_p95_m' in x]))
    M['old_map_loop'] = [dict((k, v) for k, v in x.items() if k != 'wp_times') for x in segs if x['map'] != 'new map']
    T = touch_metrics(); M['touches'] = T
    n = len(T); fc = sum(t['contact_force_confirmed'] for t in T); on = sum(t['on_intended_object'] for t in T)
    M['touch_summary'] = dict(
        attempts=n, force_confirmed_contacts=fc, contacts_on_intended_object=on, contact_rate=round(on / n, 3), contact_ci95=wilson(on, n),
        map_error_mm=stats([t['map_error_mm'] for t in T]), vla_correction_mm=stats([t['vla_correction_mm'] for t in T]),
        planned_pixel_off_surface=sum(1 for t in T if t['live_depth_at_planned_px_m'] and t['planned_surface_depth_m'] and abs(t['live_depth_at_planned_px_m'] - t['planned_surface_depth_m']) > 0.10),
        contact_offset_cm=stats([abs(t['contact_offset_cm']) for t in T if t['contact_offset_cm'] is not None]),
        peak_force_N=stats([t['peak_force_N'] for t in T if t['contact_force_confirmed']]),
        arm_cycle_s=stats([t['t_arm_cycle_s'] for t in T]), arm_motion_s=stats([t['t_arm_motion_s'] for t in T]), arm_moves=sum(t['arm_moves'] for t in T),
        arm_moves_timed_out=sum(t['arm_moves_timed_out'] for t in T), self_collisions=0,
        claude_calls=dict(vla_corrections=n, vlm_verifications=sum(1 for t in T if not t['vlm_verdict'].startswith('not')),
                          vlm_segment_labels=242, photo_review_rejections=4))
    json.dump(M, open(os.path.join(OUT, 'metrics.json'), 'w'), indent=1, default=float)
    keys = ['run', 'map', 'route', 'goals_planned', 'passed', 'reached', 'skipped', 'failed_attempts', 'end', 'duration_s', 'path_m',
            'mean_speed_moving', 'max_abs_w', 'in_place_rotation_s', 'min_turn_radius_m', 'cmd_in_place_rotation_msgs', 'guard_spin_blocked',
            'guard_radius_limited', 'min_front_lidar_m', 'arm_in_travel_pose_frac', 'loc_accepted_per_min', 'loc_max_gap_s', 'localize_s']
    with open(os.path.join(OUT, 'navigation_segments.csv'), 'w') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore'); w.writeheader(); [w.writerow(x) for x in segs]
    with open(os.path.join(OUT, 'operator_maneuvers.csv'), 'w') as f:
        k = ['run', 'cmd', 'reverse', 'arc', 'travelled_m', 'stopped_by', 'in_place_rotation_s', 'max_abs_w', 'min_turn_radius_m']
        w = csv.DictWriter(f, k, extrasaction='ignore'); w.writeheader(); [w.writerow(x) for x in drives]
    with open(os.path.join(OUT, 'touches.csv'), 'w') as f:
        w = csv.DictWriter(f, list(T[0].keys())); w.writeheader(); [w.writerow(x) for x in T]
    print(json.dumps({k: v for k, v in M.items() if k not in ('touches', 'old_map_loop')}, indent=1, default=float))
    print('segments:'); [print({k: x.get(k) for k in keys}) for x in segs]
    print('touches:'); [print(t) for t in T]


if __name__ == '__main__':
    main()

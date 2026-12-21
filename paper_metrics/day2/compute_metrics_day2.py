#!/usr/bin/env python3
"""Paper metrics for the 1 Dec 2026 real-robot run (day 2), same definitions as compute_metrics.py (day 1, which is imported
for its helpers and not changed). Read-only on all inputs.

Day 2 differs from day 1: the operator drove the robot to each area (joystick), the robot made the short approach itself
(operator-approved straight/arc drives and 1-2-goal autonomous legs), then selected, corrected and touched the swab spot.
Reads: nav_new/runs/2026-12-01_*/{events.csv, eval.bag, touch_*}, swab_day2/2026-12-01/{spots.json, steps.csv,
vlm_calls.csv, resources.csv, bundles/*/ground_truth.json}.
Writes: paper_metrics/out_day2/{metrics.json, metrics.md, navigation_segments.csv, operator_maneuvers.csv, touches.csv}
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, sys, csv, json, math, importlib.util, numpy as np
ROOT = (REPO_ROOT + ''); OUT = os.path.join(ROOT, 'paper_metrics/out_day2'); os.makedirs(OUT, exist_ok=True)
spec = importlib.util.spec_from_file_location('cm', os.path.join(ROOT, 'paper_metrics/compute_metrics.py')); cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
RUNS = ['2026-12-01_095311', '2026-12-01_120302']; DAY = os.path.join(ROOT, 'swab_day2/2026-12-01')
SP = json.load(open(f'{DAY}/spots.json'))
# final on-target labels (VLM verdict, checked by the main session from contact.jpg; to be re-annotated by a human)
ON = {'1002': 1, '1006': 0, '1007': 1, '1008': 0, '1009': 1, '1013': 0, '1014': 1, '1015': 1}
TARGET = {'1002': ('Table leg', 'far travel view (4.2 m)'), '1006': ('Trough front panel', 'wrist view'), '1007': ('Shackle prong', 'wrist look-up 45'),
          '1008': ('Drum outside (1st)', 'travel view'), '1009': ('Drum outside (2nd)', 'travel view'), '1013': ('Drum inside: picker finger', 'look-in wrist view'),
          '1014': ('Table top', 'look-down wrist view'), '1015': ('Carousel basin floor', 'look-down wrist view')}
NOT_TOUCHED = {'1001': 'skipped by the operator (cart deck); table leg chosen instead', '1003': 'not reachable: hangs against the wall (depth at the pick = wall)',
               '1004': 'not touched (approach leg: waypoint 2 unplannable, robot ended nose-in to the trough)', '1005': 'not touched',
               '1010': 'not touched: unexplained surface on the planned path; live check failed', '1011': 'aborted at pre-touch by the live-depth check (point on the rim, 9.6 cm short)',
               '1012': 'not touched: look-down camera pose error (~10-15 cm); replaced by 1013'}


def touch_dir(sid):
    for r in RUNS:
        d = os.path.join(ROOT, 'nav_new/runs', r, f'touch_{sid}')
        if os.path.isdir(d): return d


def touch_metrics():
    steps = list(csv.DictReader(open(f'{DAY}/steps.csv')))
    rows = []
    for sid, (name, cam) in TARGET.items():
        d = touch_dir(sid); log = [json.loads(l) for l in open(os.path.join(d, 'log.jsonl'))]
        J = lambda n: json.load(open(os.path.join(d, n))) if os.path.exists(os.path.join(d, n)) else {}
        vla, tch, vlm, plan = J('vla.json'), J('touch.json'), J('vlm.json'), J('plan.json')
        gt = json.load(open(f'{DAY}/bundles/{sid}/ground_truth.json'))
        w = list(csv.DictReader(open(os.path.join(d, 'wrench_touch.csv'))))
        F = [math.sqrt(float(r['fx']) ** 2 + float(r['fy']) ** 2 + float(r['fz']) ** 2) for r in w]
        moves = [(a, b) for a, b in zip(log, log[1:]) if a['event'] == 'move_start' and b['event'] == 'move_end']
        app = [b['t'] - a['t'] for a, b in moves if a['label'].startswith(('approach', 'creep'))]
        st = [s for s in steps if s['spot'] == sid]; c = tch.get('contact')
        rows.append(dict(spot=sid, target=name, selection_view=cam, label=SP[sid]['label'],
                         selection_depth_m=SP[sid].get('depth_m'),
                         vla_correction_mm=vla.get('correction_norm_mm'), vla_by_timed_call=sid != '1006' and bool(vla),
                         tip_to_final_target_mm=gt.get('contact', {}).get('tip_error_to_target_mm'),
                         contact_force_confirmed=c is not None, stopped_at_cm=round(tch['stopped_at_d'] * 100, 1) if 'stopped_at_d' in tch else None,
                         peak_force_N=round(max(F), 1) if F else None, creep_steps=sum(1 for a, _ in moves if a['label'].startswith('creep')),
                         vlm_verdict=vlm.get('verdict'), on_intended_object=ON[sid],
                         arm_moves=len(moves), arm_moves_timed_out=sum(1 for _, b in moves if b.get('state') != 3),
                         max_joint_change_deg=max([x.get('max_joint_change_deg', 0) for x in log] + [0]),
                         live_obstacle_checks=sum(1 for x in log if x['event'] == 'live_obstacles'),
                         t_approach_contact_s=round(sum(app), 1), t_arm_motion_s=round(sum(b['t'] - a['t'] for a, b in moves), 1),
                         t_steps_s=round(sum(float(s['seconds']) for s in st), 1), t_wall_s=round(max(float(s['t1']) for s in st) - min(float(s['t0']) for s in st), 1) if st else None,
                         n_steps=len(st)))
    return rows


def main():
    M = {}; segs, drives, goal_err = [], [], []; manual = []
    for run in RUNS:
        d = os.path.join(ROOT, 'nav_new/runs', run); ev = cm.read_events(os.path.join(d, 'events.csv'))
        s = cm.segments_from_events(ev, run); sd = cm.straight_drives(ev, run)
        bag_path = os.path.join(d, 'eval.bag'); r, bag = cm.nav_bag_metrics(bag_path, s + sd, '/nav_new/odom_10hz', '/nav_new/scan_10hz')
        for x, y in zip(s + sd, r): x.update(y)
        for x in s: x['map'] = 'new map (2026-11-30)'
        segs += s; drives += sd; goal_err += cm.goal_errors(bag, ev)
        # everything outside the autonomous / operator-approved windows = joystick driving by the operator
        od = cm.series(bag, '/nav_new/odom_10hz', lambda m: (m.pose.pose.position.x, m.pose.pose.position.y, m.twist.twist.linear.x, m.twist.twist.angular.z))
        tp = cm.series(bag, '/husky_arm/in_travel_pose', lambda m: (float(m.data),))
        auto = np.zeros(len(od), bool)
        for x in s + sd: auto |= (od[:, 0] >= x['t0']) & (od[:, 0] <= x['t1'])
        o = od[~auto]; ms = cm.motion_stats(o)
        mv = np.abs(o[:, 3]) > cm.SPIN_V
        if len(tp):
            tpi = np.interp(o[:, 0], tp[:, 0], tp[:, 1]); ms['arm_in_travel_pose_while_moving_frac'] = round(float(tpi[mv].mean()), 4) if mv.any() else None
        ms.update(run=run, bag_duration_s=round(bag.get_end_time() - bag.get_start_time(), 1)); manual.append(ms)
    for x in segs:
        x['duration_s'] = round(x['t1'] - x['t0'], 1)
    ok = sum(x['passed'] + x['reached'] for x in segs); sk = sum(x['skipped'] for x in segs)
    M['manual_driving'] = dict(per_run=manual, path_m=round(sum(m.get('path_m', 0) for m in manual), 1), moving_s=round(sum(m.get('moving_s', 0) for m in manual), 1),
                               in_place_rotation_s=round(sum(m.get('in_place_rotation_s', 0) for m in manual), 1),
                               mean_speed_moving=cm.stats([m['mean_speed_moving'] for m in manual if m.get('mean_speed_moving')]),
                               note='operator joystick between swab areas (not autonomous); odometry outside the robot-driven windows')
    M['robot_driven'] = dict(
        autonomous_segments=len(segs), finished=sum(1 for x in segs if x['end'] == 'finished'), waypoints_reached=ok, waypoints_skipped=sk,
        waypoint_success_rate=round(ok / max(ok + sk, 1), 3), waypoint_success_ci95=cm.wilson(ok, ok + sk), failed_attempts=sum(x['failed_attempts'] for x in segs),
        autonomous_path_m=round(sum(x.get('path_m', 0) for x in segs), 2), autonomous_time_s=round(sum(x['duration_s'] for x in segs), 1),
        waypoint_leg_time_s=cm.stats(sum((x['wp_times'] for x in segs), [])), final_goal_errors=goal_err,
        operator_maneuvers=len(drives), operator_maneuver_m=round(sum(x['travelled_m'] for x in drives), 2),
        maneuvers_stopped_by_sensor=sum(1 for x in drives if x['stopped_by']))
    allw = segs + drives
    g = lambda k, f=max: f([x[k] for x in allw if x.get(k) is not None]) if any(x.get(k) is not None for x in allw) else None
    M['safety_robot_driven'] = dict(
        measured_in_place_rotation_s=round(sum(x.get('in_place_rotation_s', 0) for x in allw), 2),
        commanded_in_place_rotation_msgs=sum(x.get('cmd_in_place_rotation_msgs', 0) for x in allw),
        max_measured_abs_w=g('max_abs_w'), max_commanded_abs_w=g('cmd_max_abs_w'), max_measured_speed=g('max_speed'),
        min_turn_radius_m=g('min_turn_radius_m', min), cmd_min_turn_radius_m=g('cmd_min_turn_radius_m', min),
        guard_spin_blocked=sum(x.get('guard_spin_blocked', 0) for x in segs), guard_radius_limited=sum(x.get('guard_radius_limited', 0) for x in segs),
        arm_in_travel_pose_frac=round(float(np.mean([x['arm_in_travel_pose_frac'] for x in allw if 'arm_in_travel_pose_frac' in x])), 4),
        min_front_lidar_m=g('min_front_lidar_m', min), p5_front_lidar_m=cm.stats([x['p5_front_lidar_m'] for x in allw if 'p5_front_lidar_m' in x]), collisions_reported=0)
    M['localization'] = dict(accepted_per_min=cm.stats([x['loc_accepted_per_min'] for x in segs if 'loc_accepted_per_min' in x]),
                             max_gap_s=max([x.get('loc_max_gap_s', 0) for x in segs] + [0]),
                             jump_median_m=cm.stats([x['loc_jump_median_m'] for x in segs if 'loc_jump_median_m' in x]),
                             relocalizations_after_battery_swap=1)
    T = touch_metrics(); M['touches'] = T; n = len(T)
    on = sum(t['on_intended_object'] for t in T); fc = sum(t['contact_force_confirmed'] for t in T)
    M['touch_summary'] = dict(
        spots_selected=len(SP), spots_touched=n, not_touched=NOT_TOUCHED, touch_attempt_rate=round(n / len(SP), 3),
        contacts_on_intended_object=on, contact_rate=round(on / n, 3), contact_ci95=cm.wilson(on, n), force_confirmed_contacts=fc,
        vla_correction_mm=cm.stats([t['vla_correction_mm'] for t in T if t['vla_correction_mm'] is not None]),
        tip_to_final_target_mm=cm.stats([t['tip_to_final_target_mm'] for t in T if t['tip_to_final_target_mm'] is not None]),
        peak_force_N=cm.stats([t['peak_force_N'] for t in T if t['contact_force_confirmed']]),
        arm_motion_s=cm.stats([t['t_arm_motion_s'] for t in T]), spot_steps_s=cm.stats([t['t_steps_s'] for t in T]),
        arm_moves=sum(t['arm_moves'] for t in T), arm_moves_timed_out=sum(t['arm_moves_timed_out'] for t in T),
        protective_stops=1, protective_stop_note='C153A3 during a wrist look-around (swab met a pipe the travel view could not see); cleared by the operator; checks then used all remembered views',
        self_collisions=0)
    cs = json.load(open(f'{DAY}/cost_summary.json')) if os.path.exists(f'{DAY}/cost_summary.json') else {}
    M['our_vlm_cost'] = cs
    json.dump(M, open(os.path.join(OUT, 'metrics.json'), 'w'), indent=1, default=float)
    keys = ['run', 'route', 'goals_planned', 'passed', 'reached', 'skipped', 'failed_attempts', 'end', 'duration_s', 'path_m', 'mean_speed_moving',
            'max_abs_w', 'in_place_rotation_s', 'min_turn_radius_m', 'cmd_in_place_rotation_msgs', 'guard_spin_blocked', 'min_front_lidar_m',
            'arm_in_travel_pose_frac', 'loc_accepted_per_min', 'localize_s']
    with open(os.path.join(OUT, 'navigation_segments.csv'), 'w') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore'); w.writeheader(); [w.writerow(x) for x in segs]
    with open(os.path.join(OUT, 'operator_maneuvers.csv'), 'w') as f:
        k = ['run', 'cmd', 'reverse', 'arc', 'travelled_m', 'stopped_by', 'in_place_rotation_s', 'max_abs_w', 'max_speed']
        w = csv.DictWriter(f, k, extrasaction='ignore'); w.writeheader(); [w.writerow(x) for x in drives]
    with open(os.path.join(OUT, 'touches.csv'), 'w') as f:
        w = csv.DictWriter(f, list(T[0].keys())); w.writeheader(); [w.writerow(x) for x in T]
    print(json.dumps({k: v for k, v in M.items() if k != 'touches'}, indent=1, default=float))
    for t in T: print(t)


if __name__ == '__main__':
    main()

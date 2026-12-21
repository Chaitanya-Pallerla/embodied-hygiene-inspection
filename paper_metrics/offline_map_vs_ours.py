#!/usr/bin/env python3
"""Offline comparison on the 4 real touch scenes: uncorrected target (map-only / first estimate) vs ours (Claude VLA correction).

For each scene and each method's 3D target (base_link):
  * projected into the exact image Claude saw (vla_input / vla_wrist), with the camera pose of that image;
  * surface check: live depth at that pixel vs the depth the target should have (|diff| <= 3 cm = a surface is there);
  * 3D distance to the ground-truth swab-tip position at contact (forward kinematics of the logged joint angles, 23 cm tip).
All inputs are read only. Output: paper_metrics/out/map_vs_ours/{results.json, results.csv, <scene>.jpg, table.md}
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, json, math, csv, numpy as np, cv2, yaml
from scipy.spatial.transform import Rotation as Rot

ROOT = (REPO_ROOT + ''); SW = os.path.join(ROOT, 'swab_new/scripts'); sys.path.insert(0, SW)
argv = sys.argv; sys.argv = ['x']
import s5_reachability as S
from swab_common import DATA, EXPORT, pose_from_xy_yaw
sys.argv = argv; S.init(); A = S.A
OUT = os.path.join(ROOT, 'paper_metrics/out/map_vs_ours'); os.makedirs(OUT, exist_ok=True)
FLOOR_BL = -0.132; TOL = 0.03
CAM_P = np.array([0.35, 0.145, FLOOR_BL + 0.853])
CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
_c = np.loadtxt(EXPORT + '/latest_camera_poses.txt', comments='#')
K = np.array(yaml.safe_load(open(f'{EXPORT}/latest_calib/{int(_c[0, 8])}.yaml').read().split('---', 1)[1])['camera_matrix']['data']).reshape(3, 3)
SPOTS = {s['cid']: s for s in json.load(open(DATA + '/final_4_spots.json'))['spots']}


def map_to_bl(p_map, h, pose):
    x, y, yaw = pose; c, s = math.cos(yaw), math.sin(yaw); dx, dy = p_map[0] - x, p_map[1] - y
    return np.array([dx * c + dy * s, -dx * s + dy * c, FLOOR_BL + h])


def project(p, R, P):
    c = R.T @ (np.asarray(p) - P)
    return None if c[2] < 0.05 else (K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2], c[2])


def depth_at(D, u, v, r=3):
    if not (0 <= u < D.shape[1] and 0 <= v < D.shape[0]): return None
    w = D[max(0, int(v) - r):int(v) + r + 1, max(0, int(u) - r):int(u) + r + 1].astype(float); w = w[w > 0]
    return float(np.median(w)) / 1000.0 if w.size else None


def tip_fk(q): return A.fk(np.asarray(q))[:3, 3]


R = os.path.join(ROOT, 'nav_new/runs')
SC = [
    dict(name='Spot 3 table leg (cand 391)', key='spot3', d=f'{R}/2026-11-30_160508/touch_391', cid=391, img='vla_input', gt='force contact'),
    dict(name='Spot 1 trench drain (cand 75)', key='spot1', d=f'{R}/2026-11-30_160508/touch_75', cid=75, img='vla_wrist', gt='force contact'),
    dict(name='Table top (cand 191)', key='tabletop', d=f'{R}/2026-11-30_171528/touch_191', cid=191, img='vla_wrist', gt=None),
    dict(name='Deboning cone (operator-added)', key='cone', d=f'{R}/2026-11-30_171528/touch_900', cid=900, img='vla_wrist', gt='light contact (visual)'),
]
rows = []
for sc in SC:
    d = sc['d']; J = lambda n: json.load(open(os.path.join(d, n)))
    look = J('look.json'); vla = J('vla.json'); tch = J('touch.json')
    if sc['img'] == 'vla_wrist':
        lw = J('look_wrist.json'); Rc, Pc = np.array(lw['cam_R']), np.array(lw['cam_P'])
    else:
        Rc, Pc = CAM_R, CAM_P                                     # travel pose: calibrated camera
    im = cv2.imread(os.path.join(d, sc['img'] + '.jpg')); D = cv2.imread(os.path.join(d, sc['img'] + '_depth.png'), -1)
    if im is None:                                               # spot 3 stored the VLA image as vla_input_raw/vla_input
        im = cv2.imread(os.path.join(d, 'vla_input_raw.jpg'))
    raw = cv2.imread(os.path.join(d, sc['img'] + '_raw.jpg')); im = raw if raw is not None else im
    targets = {}
    # baseline A: map-only (stored map candidate, transformed with the localization pose at the time of the image)
    if sc['cid'] in SPOTS:
        sp = SPOTS[sc['cid']]
        pose = J('lidar_leg_measurement.json')['robot_pose'] if sc['key'] == 'spot3' else look['base_pose']
        if sc['key'] == 'spot3':
            # the spot 3 image was taken at a different base pose than the lidar measurement: use the image's pose
            pose = look['base_pose']
        targets['map_only'] = map_to_bl(sp['point'], sp['height_above_floor'], pose)
    # baseline B: the uncorrected target that was actually handed to the VLA step (map, or first live estimate)
    targets['uncorrected_input'] = np.array(vla['planned_target_bl'])
    targets['ours_claude'] = np.array(vla['corrected_target_bl'])
    # ground truth: swab-tip position at contact from FK
    gt = tip_fk(tch['q_contact']) if sc['gt'] else None
    res = dict(scene=sc['name'], image=sc['img'] + '.jpg', ground_truth=sc['gt'] or 'none (no contact)',
               gt_tip_bl=None if gt is None else np.round(gt, 3).tolist(), methods={})
    vis = im.copy()
    for m, p in targets.items():
        pr = project(p, Rc, Pc); r = dict(target_bl=np.round(p, 3).tolist())
        if pr is None or not (0 <= pr[0] < im.shape[1] and 0 <= pr[1] < im.shape[0]):
            r.update(pixel=None if pr is None else [round(pr[0], 1), round(pr[1], 1)], in_view=False, surface_at_target=False)
        else:
            dl = depth_at(D, pr[0], pr[1])
            r.update(pixel=[round(pr[0], 1), round(pr[1], 1)], in_view=True, expected_depth_m=round(pr[2], 3),
                     live_depth_m=None if dl is None else round(dl, 3),
                     depth_gap_m=None if dl is None else round(dl - pr[2], 3),
                     surface_at_target=None if dl is None else bool(abs(dl - pr[2]) <= TOL))   # None = no depth reading there
            if m == 'ours_claude': r['surface_check_note'] = 'circular: target was built from the depth at this pixel'
        if gt is not None:
            r['dist_to_contact_mm'] = round(float(np.linalg.norm(p - gt)) * 1000, 1)
            r['xy_dist_to_contact_mm'] = round(float(np.linalg.norm(p[:2] - gt[:2])) * 1000, 1)
        res['methods'][m] = r
        if r['pixel'] and r['in_view']:
            u, v = int(r['pixel'][0]), int(r['pixel'][1])
            if m == 'ours_claude':
                cv2.circle(vis, (u, v), 16, (0, 220, 255), 3); cv2.circle(vis, (u, v), 4, (0, 0, 255), -1)
            else:
                col = (0, 0, 230) if m == 'map_only' else (230, 120, 0)
                cv2.drawMarker(vis, (u, v), col, cv2.MARKER_TILTED_CROSS, 26, 3)
    if gt is not None:
        pg = project(gt, Rc, Pc)
        if pg and 0 <= pg[0] < im.shape[1] and 0 <= pg[1] < im.shape[0]:
            cv2.drawMarker(vis, (int(pg[0]), int(pg[1])), (40, 200, 40), cv2.MARKER_DIAMOND, 18, 2)
    cv2.imwrite(os.path.join(OUT, sc['key'] + '.jpg'), vis)
    rows.append(res)

json.dump(rows, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
with open(os.path.join(OUT, 'results.csv'), 'w') as f:
    w = csv.writer(f); w.writerow(['scene', 'method', 'in_view', 'pixel', 'expected_depth_m', 'live_depth_m', 'depth_gap_m', 'surface_at_target', 'dist_to_contact_mm', 'xy_dist_to_contact_mm'])
    for r in rows:
        for m, x in r['methods'].items():
            w.writerow([r['scene'], m, x['in_view'], x['pixel'], x.get('expected_depth_m'), x.get('live_depth_m'), x.get('depth_gap_m'), x['surface_at_target'], x.get('dist_to_contact_mm'), x.get('xy_dist_to_contact_mm')])
for r in rows:
    print('##', r['scene'], '| GT:', r['ground_truth'], r['gt_tip_bl'])
    for m, x in r['methods'].items(): print('  ', m, {k: v for k, v in x.items() if k != 'target_bl'}, x['target_bl'])

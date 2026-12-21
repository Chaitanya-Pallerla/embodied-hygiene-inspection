#!/usr/bin/env python3
"""Score PIVOT and MOKA swab-point picks against ours / map-only on the 4 recorded scenes.

Pixel -> 3D with the recorded depth image and the camera pose of that image (same as ours), then distance to the
swab tip at contact (FK). Run after offline_map_vs_ours.py, pivot_step.py and moka_step.py.
Output: paper_metrics/out/point_methods/{results.json, results.csv, <scene>.jpg}
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, json, csv, numpy as np, cv2

ROOT = (REPO_ROOT + ''); PM = os.path.join(ROOT, 'paper_metrics/out')
OUT = os.path.join(PM, 'point_methods'); os.makedirs(OUT, exist_ok=True)
sys.argv = ['x']; sys.path.insert(0, os.path.join(ROOT, 'paper_metrics'))
import importlib.util
spec = importlib.util.spec_from_file_location('mvo', os.path.join(ROOT, 'paper_metrics/offline_map_vs_ours.py'))
mvo = importlib.util.module_from_spec(spec); spec.loader.exec_module(mvo)      # reruns the map/ours comparison and gives K, cameras, FK
base = {r['scene']: r for r in json.load(open(os.path.join(PM, 'map_vs_ours/results.json')))}
pivot = json.load(open(os.path.join(PM, 'pivot/state.json')))
moka = json.load(open(os.path.join(PM, 'moka/state.json'))) if os.path.exists(os.path.join(PM, 'moka/state.json')) else {}
J = lambda p: json.load(open(os.path.join(PM, p))) if os.path.exists(os.path.join(PM, p)) else {}
GOALS3D = dict(voxposer_owlvit=J('voxposer/state_owlvit.json'), voxposer_gdino=J('voxposer/state_gdino.json'), rekep=J('rekep/state.json'))
SURF_OK_M = 0.03


def deproject(u, v, D, Rc, Pc):
    z = mvo.depth_at(D, u, v, r=2)
    if z is None: return None, None
    ray = np.linalg.inv(mvo.K) @ np.array([u, v, 1.0]); return Pc + Rc @ (ray * z), z


KEYS = dict(spot3='Spot 3 table leg (cand 391)', spot1='Spot 1 trench drain (cand 75)', tabletop='Table top (cand 191)', cone='Deboning cone (operator-added)')
rows = []
for sc in mvo.SC:
    k = sc['key']; d = sc['d']; name = KEYS[k]; b = base[name]
    if sc['img'] == 'vla_wrist':
        lw = json.load(open(os.path.join(d, 'look_wrist.json'))); Rc, Pc = np.array(lw['cam_R']), np.array(lw['cam_P'])
    else:
        Rc, Pc = mvo.CAM_R, mvo.CAM_P
    D = cv2.imread(os.path.join(d, sc['img'] + '_depth.png'), -1); im = cv2.imread(os.path.join(d, sc['img'] + '_raw.jpg'))
    gt = np.array(b['gt_tip_bl']) if b['gt_tip_bl'] else None
    res = dict(scene=name, methods={})
    for m in ('map_only', 'uncorrected_input', 'ours_claude'):
        if m in b['methods']: res['methods'][m] = {kk: b['methods'][m].get(kk) for kk in ('pixel', 'dist_to_contact_mm', 'xy_dist_to_contact_mm')}
    picks = {}
    if k in pivot and 'final_pixel' in pivot[k]: picks['pivot'] = pivot[k]['final_pixel']
    if k in moka and 'final_pixel' in moka[k]: picks['moka'] = moka[k]['final_pixel']
    elif k in moka: res['methods']['moka'] = dict(pixel=None, note=moka[k].get('grounding', 'no pick'))
    for m, (u, v) in picks.items():
        p, z = deproject(u, v, D, Rc, Pc); r = dict(pixel=[round(u, 1), round(v, 1)], depth_m=None if z is None else round(z, 3))
        if p is not None:
            r['target_bl'] = np.round(p, 3).tolist()
            if gt is not None:
                r['dist_to_contact_mm'] = round(float(np.linalg.norm(p - gt)) * 1000, 1); r['xy_dist_to_contact_mm'] = round(float(np.linalg.norm(p[:2] - gt[:2])) * 1000, 1)
            ours = np.array(b['methods']['ours_claude']['target_bl']); r['dist_to_ours_mm'] = round(float(np.linalg.norm(p - ours)) * 1000, 1)
        res['methods'][m] = r
    for m, st in GOALS3D.items():
        g = st.get(k, {})
        if 'goal_bl' not in g: res['methods'][m] = dict(pixel=None, note=g.get('error', 'no goal')); continue
        p = np.array(g['goal_bl']); pr = mvo.project(p, Rc, Pc)
        r = dict(target_bl=g['goal_bl'], pixel=None if pr is None else [round(pr[0], 1), round(pr[1], 1)],
                 dist_to_nearest_surface_mm=g.get('dist_to_nearest_surface_mm'), on_a_surface=bool(g.get('dist_to_nearest_surface_mm', 1e9) <= SURF_OK_M * 1000))
        if gt is not None:
            r['dist_to_contact_mm'] = round(float(np.linalg.norm(p - gt)) * 1000, 1); r['xy_dist_to_contact_mm'] = round(float(np.linalg.norm(p[:2] - gt[:2])) * 1000, 1)
        r['dist_to_ours_mm'] = round(float(np.linalg.norm(p - np.array(b['methods']['ours_claude']['target_bl']))) * 1000, 1)
        res['methods'][m] = r
    # combined figure
    vis = im.copy()
    sty = dict(map_only=((0, 0, 230), 'x'), uncorrected_input=((230, 120, 0), 'x'), pivot=((255, 0, 200), 's'), moka=((0, 160, 255), 't'),
               voxposer_owlvit=((255, 255, 0), 'd'), voxposer_gdino=((255, 200, 0), 'd'), rekep=((60, 60, 255), 'p'))
    for m, r in res['methods'].items():
        if not r.get('pixel') or m in ('ours_claude', 'uncorrected_input', 'voxposer_owlvit'): continue
        u, v = int(r['pixel'][0]), int(r['pixel'][1])
        if not (0 <= u < vis.shape[1] and 0 <= v < vis.shape[0]): continue
        col, s = sty[m]
        if s == 'x': cv2.drawMarker(vis, (u, v), col, cv2.MARKER_TILTED_CROSS, 24, 3)
        elif s == 's': cv2.drawMarker(vis, (u, v), col, cv2.MARKER_SQUARE, 20, 3)
        elif s == 't': cv2.drawMarker(vis, (u, v), col, cv2.MARKER_TRIANGLE_UP, 22, 3)
        elif s == 'd': cv2.drawMarker(vis, (u, v), col, cv2.MARKER_TRIANGLE_DOWN, 22, 3)
        else: cv2.drawMarker(vis, (u, v), col, cv2.MARKER_STAR, 22, 2)
    u, v = map(int, res['methods']['ours_claude']['pixel']); cv2.circle(vis, (u, v), 16, (0, 220, 255), 3); cv2.circle(vis, (u, v), 4, (0, 0, 255), -1)
    if gt is not None:
        pg = mvo.project(gt, Rc, Pc)
        if pg and 0 <= pg[0] < vis.shape[1] and 0 <= pg[1] < vis.shape[0]: cv2.drawMarker(vis, (int(pg[0]), int(pg[1])), (40, 200, 40), cv2.MARKER_DIAMOND, 18, 2)
    cv2.imwrite(os.path.join(OUT, k + '.jpg'), vis); rows.append(res)

json.dump(rows, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
with open(os.path.join(OUT, 'results.csv'), 'w') as f:
    w = csv.writer(f); w.writerow(['scene', 'method', 'pixel', 'dist_to_contact_mm', 'xy_dist_to_contact_mm', 'dist_to_ours_mm', 'dist_to_nearest_surface_mm', 'note'])
    for r in rows:
        for m, x in r['methods'].items(): w.writerow([r['scene'], m, x.get('pixel'), x.get('dist_to_contact_mm'), x.get('xy_dist_to_contact_mm'), x.get('dist_to_ours_mm'), x.get('dist_to_nearest_surface_mm'), x.get('note')])
for r in rows:
    print('##', r['scene'])
    for m, x in r['methods'].items(): print('  ', m, x)

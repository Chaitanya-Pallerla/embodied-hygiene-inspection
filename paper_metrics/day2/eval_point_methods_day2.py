#!/usr/bin/env python3
"""Day-2 scoring of PIVOT / MOKA / VoxPoser (OWL-ViT, Grounding-DINO) / ReKep against ours, same metric as eval_point_methods.py:
pixel -> 3D with the recorded depth and the camera pose of the selection image (identical for every method), then distance to
the swab tip at contact (FK, moved into the selection base frame through the map). 3D-goal methods: distance of the goal to
the nearest depth point (on a surface if <= 3 cm) and to the contact tip.
Output: paper_metrics/out_day2/point_methods/{results.json, results.csv, <scene>.jpg}"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, json, csv, numpy as np, cv2
PM = (REPO_ROOT + '/paper_metrics/out_day2'); OUT = os.path.join(PM, 'point_methods'); os.makedirs(OUT, exist_ok=True)
SC = json.load(open(f'{PM}/scenes.json'))
J = lambda p: json.load(open(os.path.join(PM, p))) if os.path.exists(os.path.join(PM, p)) else {}
PIVOT, MOKA = J('pivot/state.json'), J('moka/state.json')
G3 = dict(voxposer_owlvit=J('voxposer/state_owlvit.json'), voxposer_gdino=J('voxposer/state_gdino.json'), rekep=J('rekep/state.json'))
SURF_OK_M = 0.03


def depth_at(D, u, v, r=2):
    u, v = int(round(u)), int(round(v)); w = D[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].astype(float) * 0.001; w = w[w > 0.1]
    return float(np.median(w)) if w.size else None


def project(p, R, P, K):
    c = R.T @ (np.asarray(p) - P)
    return None if c[2] <= 0.05 else (K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2])


rows = []
for k, s in SC.items():
    K, R, P = np.array(s['K']), np.array(s['cam_R']), np.array(s['cam_P']); D = cv2.imread(s['depth'], -1); im = cv2.imread(s['img'])
    gt, ours = np.array(s['gt_tip_bl']), np.array(s['ours_bl'])
    res = dict(scene=k, spot=s['spot'], obj=s['obj'], methods={})
    res['methods']['ours_claude'] = dict(pixel=s['ours_pixel'], target_bl=s['ours_bl'], dist_to_contact_mm=s['ours_to_gt_mm'],
                                         xy_dist_to_contact_mm=round(float(np.linalg.norm(ours[:2] - gt[:2])) * 1000, 1))
    picks = {}
    if 'final_pixel' in PIVOT.get(k, {}): picks['pivot'] = PIVOT[k]['final_pixel']
    if 'final_pixel' in MOKA.get(k, {}): picks['moka'] = MOKA[k]['final_pixel']
    for m, (u, v) in picks.items():
        z = depth_at(D, u, v); r = dict(pixel=[round(u, 1), round(v, 1)], depth_m=None if z is None else round(z, 3))
        if z is not None:
            p = P + R @ (np.linalg.inv(K) @ np.array([u, v, 1.0]) * z); r['target_bl'] = np.round(p, 3).tolist()
            r['dist_to_contact_mm'] = round(float(np.linalg.norm(p - gt)) * 1000, 1); r['xy_dist_to_contact_mm'] = round(float(np.linalg.norm(p[:2] - gt[:2])) * 1000, 1)
            r['dist_to_ours_mm'] = round(float(np.linalg.norm(p - ours)) * 1000, 1)
        else: r['note'] = 'no depth at the pixel (no 3D target)'
        res['methods'][m] = r
    for m, st in G3.items():
        g = st.get(k, {})
        if 'goal_bl' not in g: res['methods'][m] = dict(pixel=None, note=g.get('error', 'no goal')); continue
        p = np.array(g['goal_bl']); pr = project(p, R, P, K)
        res['methods'][m] = dict(target_bl=g['goal_bl'], pixel=None if pr is None else [round(pr[0], 1), round(pr[1], 1)],
                                 dist_to_nearest_surface_mm=g.get('dist_to_nearest_surface_mm'), on_a_surface=bool(g.get('dist_to_nearest_surface_mm', 1e9) <= SURF_OK_M * 1000),
                                 dist_to_contact_mm=round(float(np.linalg.norm(p - gt)) * 1000, 1), xy_dist_to_contact_mm=round(float(np.linalg.norm(p[:2] - gt[:2])) * 1000, 1),
                                 dist_to_ours_mm=round(float(np.linalg.norm(p - ours)) * 1000, 1))
    # figure (same marker style as day 1)
    vis = im.copy()
    sty = dict(pivot=((255, 0, 200), 's'), moka=((0, 160, 255), 't'), voxposer_owlvit=((255, 255, 0), 'd'), voxposer_gdino=((255, 200, 0), 'd'), rekep=((60, 60, 255), 'p'))
    for m, r in res['methods'].items():
        if m == 'ours_claude' or not r.get('pixel'): continue
        u, v = int(r['pixel'][0]), int(r['pixel'][1])
        if not (0 <= u < vis.shape[1] and 0 <= v < vis.shape[0]): continue
        col, sh = sty[m]
        mk = dict(s=cv2.MARKER_SQUARE, t=cv2.MARKER_TRIANGLE_UP, d=cv2.MARKER_TRIANGLE_DOWN, p=cv2.MARKER_STAR)[sh]
        cv2.drawMarker(vis, (u, v), col, mk, 22, 3 if sh != 'p' else 2)
    u, v = map(int, s['ours_pixel']); cv2.circle(vis, (u, v), 16, (0, 220, 255), 3); cv2.circle(vis, (u, v), 4, (0, 0, 255), -1)
    pg = project(gt, R, P, K)
    if pg and 0 <= pg[0] < vis.shape[1] and 0 <= pg[1] < vis.shape[0]: cv2.drawMarker(vis, (int(pg[0]), int(pg[1])), (40, 200, 40), cv2.MARKER_DIAMOND, 18, 2)
    res['contact_pixel'] = None if pg is None else [round(pg[0], 1), round(pg[1], 1)]
    cv2.imwrite(os.path.join(OUT, k + '.jpg'), vis); rows.append(res)
json.dump(rows, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
with open(os.path.join(OUT, 'results.csv'), 'w') as f:
    w = csv.writer(f); w.writerow(['scene', 'method', 'pixel', 'dist_to_contact_mm', 'xy_dist_to_contact_mm', 'dist_to_ours_mm', 'dist_to_nearest_surface_mm', 'note'])
    for r in rows:
        for m, x in r['methods'].items(): w.writerow([r['scene'], m, x.get('pixel'), x.get('dist_to_contact_mm'), x.get('xy_dist_to_contact_mm'), x.get('dist_to_ours_mm'), x.get('dist_to_nearest_surface_mm'), x.get('note')])
for r in rows:
    print('##', r['scene'], 'contact px', r['contact_pixel'])
    for m, x in r['methods'].items(): print('  ', m, {kk: x.get(kk) for kk in ('pixel', 'depth_m', 'dist_to_contact_mm', 'dist_to_nearest_surface_mm', 'note')})

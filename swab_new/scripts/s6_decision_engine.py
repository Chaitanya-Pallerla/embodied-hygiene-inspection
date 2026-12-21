#!/usr/bin/env python3
"""Stage 6: risk-based sampling decision engine.

utility(c) = risk(c)^a * feasibility(c)^b * novelty(c) * travel(c)
  risk        = VLM risk_prior + context modifiers (moisture nearby, junction/harbourage geometry,
                transfer pathway next to Zone-1 equipment)
  feasibility = reach_score from stage 5 (manipulability x clearance x raster corners), floored at 0.05
  novelty     = 1 - exp(-d^2 / 2 sigma^2) to every spot already chosen (spreads coverage)
  travel      = exp(-path_length / L) from the robot's current pose (A* on the traversable grid)

Selection = zone quota (EMP-style mix: Zone 1 / 2 / 3) + randomised draw among the top utilities
(seeded, so a plan is reproducible but low-risk sites are still sampled sometimes).
Outputs data/ranked_candidates.json, data/swab_plan.json, output/candidates/<cid>.jpg
"""
import os, sys, heapq, numpy as np, cv2, yaml
from scipy.spatial.transform import Rotation as R
from scipy import ndimage
from swab_common import *

SEED = int(os.environ.get('SWAB_SEED', '7'))
N_SPOTS = int(os.environ.get('SWAB_N', '4'))   # 4 spots for the 2026-11-30 run
QUOTA = {1: 1, 2: 1, 3: 2}            # swabs per zone in one run (4 spots)
A_RISK, B_FEAS, SIGMA, L_TRAVEL, TEMP = 2.0, 1.0, 1.5, 25.0, 0.08

C = [c for c in load_json('candidates.json')['candidates'] if c['reachable']]
# 2026-11-30 sanity rules (real-robot run): never swab a surface whose normal points down (underside of a lip:
# the swab would push upwards into it), and table/shelf/bench tops must be close to horizontal (|n_z| >= 0.9),
# otherwise the plane fit is unreliable there (seen on the merged barrel/trough and the control-panel table).
_TOPS = ('stainless_table', 'step_platform', 'evisceration_trough', 'floor', 'floor_drain', 'floor_wet_area')
_n0 = len(C)
C = [c for c in C if c['normal'][2] > -0.1 and not (c['category'] in _TOPS and abs(c['normal'][2]) < 0.9)]
print('sanity filter: kept %d of %d reachable candidates' % (len(C), _n0))
_ex = load_json('excluded_candidates.json')['excluded'] if os.path.exists(os.path.join(DATA, 'excluded_candidates.json')) else {}
C = [c for c in C if str(c['cid']) not in _ex]
print('excluded after photo review:', sorted(int(k) for k in _ex))
ALL = load_json('candidates.json')['candidates']
labels = {l['id']: l for l in load_json('vlm_labels.json')['labels']}
segs = {s['id']: s for s in load_json('segments.json')['segments']}
g = np.load(os.path.join(DATA, 'grid.npz')); res, x0, y0 = float(g['res']), float(g['x0']), float(g['y0'])
trav = g['traversable']
history = load_json('sample_history.json') if os.path.exists(os.path.join(DATA, 'sample_history.json')) else {'sampled': []}

# ---------------------------------------------------------------- context modifiers
drains = np.array([s['centroid'] for s in segs.values() if labels[s['id']]['category'] in ('floor_drain', 'floor_wet_area')])
zone1 = np.array([s['centroid'] for s in segs.values() if labels[s['id']]['hygiene_zone'] == 1])
for c in C:
    p = np.array(c['point']); mods = []
    r = c['risk_prior']
    dd = np.min(np.linalg.norm(drains[:, :2] - p[:2], axis=1)) if len(drains) else 9
    if dd < 1.0 and c['category'] not in ('floor_drain',): r += 0.05; mods.append(f'moisture source {dd:.1f} m away')
    if c['category'] in ('equipment_frame', 'cart', 'product_bin', 'fan_air_mover') and c['height_above_floor'] < 0.35:
        r += 0.05; mods.append('low junction near floor (harbourage niche)')
    if c['hygiene_zone'] >= 2 and len(zone1):
        d1 = np.min(np.linalg.norm(zone1 - p, axis=1))
        if d1 < 1.0: r += 0.04; mods.append(f'transfer path: {d1:.1f} m from Zone-1 surface')
    c['risk'] = round(min(r, 1.0), 3); c['risk_modifiers'] = mods
    c['feasibility'] = round(max(c['reach_score'], 0.05), 3)


# ---------------------------------------------------------------- A* path length on the grid (8-connected)
def astar(a, b):
    sa = (int((a[1] - y0) / res), int((a[0] - x0) / res)); sb = (int((b[1] - y0) / res), int((b[0] - x0) / res))
    if not trav[sa] or not trav[sb]: return None, None
    H = lambda s: np.hypot(s[0] - sb[0], s[1] - sb[1])
    openq = [(H(sa), 0.0, sa)]; came = {sa: None}; cost = {sa: 0.0}
    while openq:
        _, gc, s = heapq.heappop(openq)
        if s == sb: break
        if gc > cost[s]: continue
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not dy and not dx: continue
                t = (s[0] + dy, s[1] + dx)
                if not (0 <= t[0] < trav.shape[0] and 0 <= t[1] < trav.shape[1]) or not trav[t]: continue
                nc = gc + np.hypot(dy, dx)
                if nc < cost.get(t, 1e18): cost[t] = nc; came[t] = s; heapq.heappush(openq, (nc + H(t), nc, t))
    if sb not in came: return None, None
    path = []; s = sb
    while s is not None: path.append([x0 + (s[1] + .5) * res, y0 + (s[0] + .5) * res]); s = came[s]
    path = path[::-1]
    return float(cost[sb] * res), path


# ---------------------------------------------------------------- candidate images (for VLA + report)
cam = np.loadtxt(os.path.join(EXPORT, 'latest_camera_poses.txt'), comments='#')
K = np.array(yaml.safe_load(open(os.path.join(EXPORT, 'latest_calib', '%d.yaml' % int(cam[0, 8]))).read().split('---', 1)[1])['camera_matrix']['data']).reshape(3, 3)
os.makedirs(os.path.join(OUT, 'candidates'), exist_ok=True)


def candidate_image(c):
    p = np.array(c['point']); best = None
    for row in cam:
        Rw = R.from_quat(row[4:8]).as_matrix(); pc = (p - row[1:4]) @ Rw
        if pc[2] < 0.4 or pc[2] > 4.5: continue
        u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
        if not (60 < u < 580 and 60 < v < 420): continue
        d = cv2.imread(os.path.join(EXPORT, 'latest_depth', '%d.png' % int(row[8])), -1)[int(v), int(u)] * 0.001
        if d == 0 or abs(d - pc[2]) > 0.12: continue
        score = pc[2] + abs(u - 320) / 320
        if best is None or score < best[0]: best = (score, int(row[8]), int(u), int(v), pc[2])
    if best is None: return None
    _, nid, u, v, z = best
    im = cv2.imread(os.path.join(EXPORT, 'latest_rgb', '%d.jpg' % nid))
    rpx = int(K[0, 0] * 0.05 / z)                       # 5 cm half-width = 10 x 10 cm swab patch
    cv2.rectangle(im, (u - rpx, v - rpx), (u + rpx, v + rpx), (0, 255, 255), 2)
    cv2.circle(im, (u, v), 4, (0, 0, 255), -1)
    cv2.putText(im, f"cand {c['cid']}: {c['label'][:38]}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    path = os.path.join('output', 'candidates', f"{c['cid']}.jpg")
    cv2.imwrite(os.path.join(ROOT, path), im)
    return path, nid


def justify(c, rank_info):
    z = {1: 'Zone 1 (food-contact)', 2: 'Zone 2 (non-food-contact next to product)', 3: 'Zone 3 (processing-room environment)', 4: 'Zone 4'}[c['hygiene_zone']]
    rf = ', '.join(labels[c['segment']]['risk_factors'][:3]) or 'none listed'
    s = (f"{c['label']} [{z}]. VLM risk prior {c['risk_prior']:.2f} (factors: {rf})"
         + (f"; context raises it to {c['risk']:.2f} ({'; '.join(c['risk_modifiers'])})" if c['risk_modifiers'] else '')
         + f". Reachable from base pose x={c['base'][0]:.2f}, y={c['base'][1]:.2f}, yaw={np.degrees(c['base'][2]):.0f} deg with "
         f"manipulability {c['manipulability']:.2f}, {c['clearance_m'] * 100:.0f} cm arm clearance and {c['raster_corners_ok']}/4 raster "
         f"corners of the 10x10 cm patch reachable. " + rank_info)
    return s


# ---------------------------------------------------------------- selection
rng = np.random.default_rng(SEED)
start = np.loadtxt(os.path.join(EXPORT, 'latest_poses.txt'), comments='#')[0, 1:3]
chosen = []; cur = start.copy(); quota = dict(QUOTA)
prev_pts = [np.array(h['point']) for h in history['sampled']]
for k in range(N_SPOTS):
    pool = []
    for c in C:
        if any(c['cid'] == x['cid'] for x in chosen): continue
        pts = prev_pts + [np.array(x['point']) for x in chosen]
        nov = min([1 - np.exp(-np.sum((np.array(c['point']) - q) ** 2) / (2 * SIGMA ** 2)) for q in pts], default=1.0)
        L, _ = astar(cur, c['base'][:2])
        if L is None: continue
        u = c['risk'] ** A_RISK * c['feasibility'] ** B_FEAS * nov * np.exp(-L / L_TRAVEL)
        pool.append((u, c, nov, L))
    need = [z for z, n in quota.items() if n > 0]
    zpool = [x for x in pool if x[1]['hygiene_zone'] in need] or pool
    zpool.sort(key=lambda x: -x[0])
    top = zpool[:8]
    w = np.array([x[0] for x in top]); pr = np.exp((w - w.max()) / (TEMP * max(w.max(), 1e-9))); pr /= pr.sum()
    pick = int(rng.choice(len(top), p=pr))
    u, c, nov, L = top[pick]
    rank_info = (f"Utility {u:.3f} = risk^2 x feasibility x novelty {nov:.2f} x travel({L:.1f} m); it was #{pick + 1} of the top "
                 f"{len(top)} in the Zone-{'/'.join(map(str, need))} pool and was drawn with probability {pr[pick]:.2f} "
                 f"(randomised risk-based sampling, seed {SEED}).")
    c = dict(c); c['utility'] = round(float(u), 4); c['travel_m'] = round(L, 2); c['novelty'] = round(float(nov), 3)
    c['draw_probability'] = round(float(pr[pick]), 3); c['alternatives'] = [x[1]['cid'] for x in top if x[1]['cid'] != c['cid']][:5]
    c['justification'] = justify(c, rank_info)
    _, c['path'] = astar(cur, c['base'][:2])
    chosen.append(c); cur = np.array(c['base'][:2])
    if quota.get(c['hygiene_zone'], 0) > 0: quota[c['hygiene_zone']] -= 1

# deterministic ranking of everything (for the VLA prompt / RViz colouring)
ranked = []
for c in C:
    nov = min([1 - np.exp(-np.sum((np.array(c['point']) - q) ** 2) / (2 * SIGMA ** 2)) for q in prev_pts], default=1.0)
    ranked.append(dict(c, utility=round(float(c['risk'] ** A_RISK * c['feasibility'] ** B_FEAS * nov), 4)))
ranked.sort(key=lambda c: -c['utility'])
for c in ranked[:12] + chosen:
    r = candidate_image(c)
    if r: c['image'], c['image_node'] = r
img_by = {c['cid']: c.get('image') for c in ranked[:12] + chosen if c.get('image')}
for c in chosen: c['image'] = img_by.get(c['cid'])
unreach_hi = sorted([c for c in ALL if not c['reachable'] and c['risk_prior'] >= 0.8], key=lambda c: -c['risk_prior'])
save_json({'ranked': [{k: v for k, v in c.items() if k != 'path'} for c in ranked], 'already_sampled': history['sampled'],
           'high_risk_unreachable': [{k: c[k] for k in ('cid', 'label', 'category', 'hygiene_zone', 'risk_prior', 'height_above_floor', 'fail_reason')} for c in unreach_hi]},
          'ranked_candidates.json')
save_json({'seed': SEED, 'weights': {'risk_exp': A_RISK, 'feas_exp': B_FEAS, 'novelty_sigma_m': SIGMA, 'travel_L_m': L_TRAVEL, 'temperature': TEMP},
           'zone_quota': QUOTA, 'start': start.tolist(), 'plan': chosen}, 'swab_plan.json')
for i, c in enumerate(chosen):
    print(f"#{i + 1} cand {c['cid']:4d} Z{c['hygiene_zone']} risk {c['risk']:.2f} feas {c['feasibility']:.2f} travel {c['travel_m']:5.1f} m  {c['label']}")
print('high-risk sites the robot cannot reach:', len(unreach_hi), '(mostly', unreach_hi[0]['category'] if unreach_hi else '-', ')')

#!/usr/bin/env python3
"""Stage 5: candidate swab spots + arm reachability.

For each labelled segment worth sampling, pick up to N spread-out candidate points on locally flat surface
(a 10 x 10 cm swab patch needs a flat area). For each candidate:
  1. sample Husky base poses on the traversable grid around it (base_link height follows the local floor),
  2. pre-filter by shoulder-to-target distance (UR5e reach),
  3. solve IK for the swab tip with the tool z-axis pointing INTO the surface (along -normal),
  4. check the whole arm against the map (link capsules vs. KD-tree), ignoring points at the swab contact,
  5. check the four corners of the 10 x 10 cm patch are also reachable (raster swab feasibility).
Output: data/candidates.json (all candidates with reachability result), output/reachability_cloud.ply
"""
import os, sys, time, numpy as np, open3d as o3d
from multiprocessing import Pool
from scipy.spatial import cKDTree
from swab_common import *

segs = {s['id']: s for s in load_json('segments.json')['segments']}
labels = {l['id']: l for l in load_json(sys.argv[1] if len(sys.argv) > 1 else 'vlm_labels.json')['labels']}
P, C = read_ply_xyzrgb(os.path.join(DATA, 'proc_cloud.ply'))
seg = np.load(os.path.join(DATA, 'seg_ids.npy'))
g = np.load(os.path.join(DATA, 'grid.npz'))
res, x0, y0 = float(g['res']), float(g['x0']), float(g['y0'])
trav = g['traversable']; GH = g['ground']; gx0, gy0, gres = float(g['gx0']), float(g['gy0']), float(g['gres'])
BASE_LINK_ABOVE_FLOOR = 0.163       # measured: route poses are at z=0, floor under them at -0.163 m
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64)))
pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=40))
NS = np.asarray(pc.normals)
tree = cKDTree(P)
route = np.loadtxt(os.path.join(EXPORT, 'latest_poses.txt'), comments='#')[:, 1:3]


def ground_z(x, y):
    i = int(np.clip((x - gx0) / gres, 0, GH.shape[1] - 1)); j = int(np.clip((y - gy0) / gres, 0, GH.shape[0] - 1))
    return float(GH[j, i])


def flatness(i, r=0.06):
    nb = tree.query_ball_point(P[i], r)
    if len(nb) < 12: return None
    Q = P[nb] - P[nb].mean(0); w, V = np.linalg.eigh(Q.T @ Q / len(nb))
    return float(np.sqrt(max(w[0], 0))), V[:, 0]          # rms thickness, plane normal


# ---------------------------------------------------------------- candidate points
SKIP = {'wall', 'overhead_structure', 'merged_structure', 'electrical_box', 'unknown', 'pipe'}
cands = []
rng = np.random.default_rng(0)
for sid, lab in labels.items():
    if lab['category'] in SKIP or lab['risk_prior'] < 0.45: continue
    idx = np.where(seg == sid)[0]
    if len(idx) < 30: continue
    n_c = 2 if len(idx) < 400 else (4 if len(idx) < 3000 else 6)
    # farthest point sampling over flat points
    pool = rng.choice(idx, min(len(idx), 400), replace=False)
    flat = []
    for i in pool:
        f = flatness(i)
        if f and f[0] < (0.012 if lab['category'] != 'floor_drain' else 0.02): flat.append((i, f[1]))
    if not flat: continue
    chosen = [flat[0]]
    while len(chosen) < min(n_c, len(flat)):
        d = np.array([min(np.linalg.norm(P[i] - P[c[0]]) for c in chosen) for i, _ in flat])
        chosen.append(flat[int(d.argmax())])
    for i, n in chosen:
        if lab['category'] in ('floor_drain', 'floor', 'floor_wet_area'): n = np.array([0, 0, 1.0])
        # orient normal towards the side the robot drove on (that is the visible face)
        r = np.r_[route[np.argmin(np.linalg.norm(route - P[i][:2], axis=1))], P[i][2]]
        if n[2] < 0.9 and np.dot(n, r - P[i]) < 0: n = -n
        if abs(n[2]) > 0.7: n = n if n[2] > 0 else -n     # horizontal surfaces: swab from above
        cands.append({'cid': len(cands), 'segment': sid, 'point': P[i].round(4).tolist(), 'normal': np.round(n, 3).tolist()})
print('candidate swab points:', len(cands))

# ---------------------------------------------------------------- reachability worker
A = None
SEEDS = [CFG['home'], [0, -1.2, 1.5, -1.9, -1.57, 0], [-1.57, -1.2, 1.5, -1.9, -1.57, 0], [1.57, -1.2, 1.5, -1.9, -1.57, 0],
         [0.8, -0.6, 1.0, -2.0, -1.57, 0], [0.8, -1.8, 2.0, -1.8, -1.57, 0], [-0.8, -1.0, 1.4, -2.0, -1.57, 0]]
LINK_R = 0.055


def init():
    global A
    A = ArmModel()


def arm_collision_free(q, Tb, target):
    F = [Tb @ M for M in A.fk_all(q)]
    pts = [M[:3, 3] for M in F]
    worst = 1.0
    for a, b in zip(pts[1:-1], pts[2:]):                   # skip the base/shoulder segment (mounted on robot)
        for t in np.linspace(0, 1, 6):
            p = a + t * (b - a)
            if np.linalg.norm(p - target) < 0.20: continue   # contact zone: touching is the point
            d, _ = tree.query(p)
            worst = min(worst, d)
            if d < LINK_R: return False, d
    return True, worst


def solve(c):
    tgt = np.array(c['point']); n = np.array(c['normal'])
    Tgoal_w = tool_goal_from_surface(tgt + n * CFG['standoff'], n)
    best = None; tried = 0; n_ik = n_col = n_corner = 0
    sh_off = A.joints[0][0][:3, 3]        # shoulder position in base_link
    # base positions on an annulus around the target
    opts = []
    for rr in (0.45, 0.6, 0.75, 0.9):
        for th in np.linspace(-np.pi, np.pi, 24, endpoint=False):
            bx, by = tgt[0] + rr * np.cos(th), tgt[1] + rr * np.sin(th)
            ix, iy = int((bx - x0) / res), int((by - y0) / res)
            if not (0 <= iy < trav.shape[0] and 0 <= ix < trav.shape[1]) or not trav[iy, ix]: continue
            for dyaw in np.radians([-60, -30, 0, 30, 60]):
                yaw = np.arctan2(tgt[1] - by, tgt[0] - bx) + dyaw + np.radians(30)   # arm mounted forward-right
                Tb = pose_from_xy_yaw(bx, by, yaw, ground_z(bx, by) + BASE_LINK_ABOVE_FLOOR)
                sh = (Tb @ np.r_[sh_off, 1])[:3]
                tool0 = tgt + n * (CFG['swab_tool_length'] + CFG['standoff'])
                dsh = np.linalg.norm(tool0 - sh)
                if dsh > CFG['arm_reach'] - 0.03 or dsh < 0.25: continue
                opts.append((abs(dsh - 0.55) + 0.1 * rr, bx, by, yaw, Tb))
    opts.sort(key=lambda o: o[0])
    for _, bx, by, yaw, Tb in opts[:10]:
        tried += 1
        Tl = np.linalg.inv(Tb) @ Tgoal_w
        r = A.ik(Tl, SEEDS, iters=60)
        if r is None: n_ik += 1; continue
        q, manip = r
        ok, clear = arm_collision_free(q, Tb, tgt)
        if not ok: n_col += 1; continue
        # 10 x 10 cm raster corners
        corners_ok = 0
        u = np.cross(n, [0, 0, 1.0]); u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-3 else np.array([1.0, 0, 0]); v = np.cross(n, u)
        for su, sv in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            pc_ = tgt + 0.05 * su * u + 0.05 * sv * v
            if A.ik(np.linalg.inv(Tb) @ tool_goal_from_surface(pc_, n), [q], iters=40) is not None: corners_ok += 1
        score = manip * min(1.0, clear / 0.15) * (corners_ok / 4)
        if best is None or score > best['reach_score']:
            best = {'base': [round(bx, 3), round(by, 3), round(float(yaw), 4), round(float(Tb[2, 3]), 3)], 'q': np.round(q, 4).tolist(),
                    'manipulability': round(manip, 3), 'clearance_m': round(float(clear), 3), 'raster_corners_ok': corners_ok,
                    'reach_score': round(float(score), 3)}
        if best['reach_score'] > 0.25 and corners_ok == 4: break
    c = dict(c); c['reachable'] = best is not None and best['raster_corners_ok'] >= 3; c['base_poses_tried'] = tried
    c['n_base_options'] = len(opts)
    if not opts: c['fail_reason'] = 'no drivable base pose puts the target inside UR5e reach (too high/far or blocked)'
    elif best is None and n_col and not n_ik: c['fail_reason'] = 'IK solutions exist but the arm would collide with nearby structure'
    elif best is None and n_col: c['fail_reason'] = f'IK failed for {n_ik} base poses, arm collided for {n_col}'
    elif best is None: c['fail_reason'] = 'no IK solution with the swab normal to the surface'
    elif best['raster_corners_ok'] < 3: c['fail_reason'] = f"centre reachable but only {best['raster_corners_ok']}/4 raster corners"
    if best: c.update(best)
    return c


if __name__ == '__main__':
    t0 = time.time()
    with Pool(max(1, os.cpu_count() - 2), initializer=init) as pool:
        res_c = pool.map(solve, cands, chunksize=4)
    print('reachability done in %.0fs' % (time.time() - t0))
    for c in res_c:
        lab = labels[c['segment']]
        c.update({k: lab[k] for k in ('label', 'category', 'hygiene_zone', 'food_contact', 'risk_prior')})
        c['height_above_floor'] = round(c['point'][2] - ground_z(*c['point'][:2]), 3)
    save_json({'candidates': res_c}, 'candidates.json')
    R = [c for c in res_c if c['reachable']]
    print('reachable: %d / %d' % (len(R), len(res_c)))
    from collections import Counter
    print('reachable by category:', Counter(c['category'] for c in R))
    print('unreachable by category:', Counter(c['category'] for c in res_c if not c['reachable']))
    # reachability colouring: green reachable, red unreachable, grey rest
    col = np.full((len(P), 3), 90, np.uint8)
    for c in res_c:
        nb = tree.query_ball_point(c['point'], 0.07)
        col[nb] = (40, 220, 60) if c['reachable'] else (230, 40, 40)
    write_ply(os.path.join(OUT, 'reachability_cloud.ply'), P, col)

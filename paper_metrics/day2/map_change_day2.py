#!/usr/bin/env python3
"""NEW (2026-12-01): what changed in the hall between the 30 Nov map and the 1 Dec (day 2) run.
Read-only inputs: swab_new/data/{proc_cloud.ply via mapxyz cache, seg_ids.npy, vlm_labels.json, map.pgm/.yaml} (the 30 Nov map)
and swab_day2/2026-12-01/frames (travel-pose RGB-D frames, each with the localized base pose in that map).
Steps per robot stop (travel-pose frames grouped by base pose):
  1. align: the live clouds are matched to the map by a 2D search (x, y, yaw) around the localized pose, so localization error is
     not mistaken for moved objects; the found offset is reported (it is itself the localization error at that stop).
  2. NEW  = live points 0.10-1.80 m above the floor, > NEW_M from any map point, on grid cells the 30 Nov map saw as free.
     GONE = pixels where the map (rendered from the aligned camera) has a surface < 3 m away and the live depth sees > GONE_M past it.
  3. per map segment: gone / present pixel counts over all frames of the stop -> moved/removed if mostly gone.
Output: paper_metrics/out_day2/map_change/{stops.json, segments_changed.csv, new_clusters.csv, summary.md, stop_*.jpg}"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, json, glob, csv, numpy as np, cv2, yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
R0 = (REPO_ROOT + ''); MAPD = f'{R0}/swab_new/data'; FR = f'{R0}/swab_day2/2026-12-01/frames'
OUT = f'{R0}/paper_metrics/out_day2/map_change'; os.makedirs(OUT, exist_ok=True)
CACHE = os.environ.get('MAPXYZ', '')
FB = -0.132; FLOOR_MAP = json.load(open(f'{MAPD}/segments.json'))['floor_z']
CAM_P = np.array([0.35, 0.145, FB + 0.853]); CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
NEW_M, GONE_M, MAX_R = 0.12, 0.15, 3.0
ZB = FLOOR_MAP - FB    # base_link height in the map frame

if CACHE and os.path.exists(CACHE): X = np.load(CACHE).astype(float)
else:
    import open3d as o3d; X = np.asarray(o3d.io.read_point_cloud(f'{MAPD}/proc_cloud.ply').points)
SEG = np.load(f'{MAPD}/seg_ids.npy'); LAB = {l['id']: l for l in json.load(open(f'{MAPD}/vlm_labels.json'))['labels']}
SEGS = {s['id']: s for s in json.load(open(f'{MAPD}/segments.json'))['segments']}
G = cv2.imread(f'{MAPD}/map.pgm', -1); GY = yaml.safe_load(open(f'{MAPD}/map.yaml')); GRES, GO = GY['resolution'], GY['origin']
HZ = X[:, 2] - FLOOR_MAP


def grid_free(xy):
    c = ((xy[:, 0] - GO[0]) / GRES).astype(int); r = G.shape[0] - 1 - ((xy[:, 1] - GO[1]) / GRES).astype(int)
    ok = (c >= 1) & (c < G.shape[1] - 1) & (r >= 1) & (r < G.shape[0] - 1); f = np.zeros(len(xy), bool)
    rr, cc = r[ok], c[ok]; m = np.ones(ok.sum(), bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1): m &= G[rr + dr, cc + dc] >= 250
    f[ok] = m; return f


def b2m(Xb, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw); return np.stack([c * Xb[:, 0] - s * Xb[:, 1] + x, s * Xb[:, 0] + c * Xb[:, 1] + y, Xb[:, 2] + ZB], 1)


def live_base(D, K, step=3):
    vv, uu = np.mgrid[8:472:step, 8:632:step]; z = D[8:472:step, 8:632:step]; k = (z > 0.3) & (z < MAX_R + 0.5); z = z[k]
    Xb = np.stack([(uu[k] - K[0, 2]) * z / K[0, 0], (vv[k] - K[1, 2]) * z / K[1, 1], z], 1) @ CAM_R.T + CAM_P
    keep = Xb[:, 0] > 0.75     # the robot's own swab / bumper
    return Xb[keep], vv[k][keep], uu[k][keep]


def render(Xm_idx, x, y, yaw, K):
    """z-buffer of map points (indices) seen from the travel camera at base pose x,y,yaw -> depth, segment id images"""
    P = X[Xm_idx]; c, s = np.cos(yaw), np.sin(yaw); d = P - [x, y, ZB]
    Xb = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1); Xc = (Xb - CAM_P) @ CAM_R
    m = (Xc[:, 2] > 0.3) & (Xc[:, 2] < 6); Xc, ii = Xc[m], Xm_idx[m]
    u = np.round(K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]).astype(int); v = np.round(K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]).astype(int)
    k = (u >= 1) & (u < 639) & (v >= 1) & (v < 479); u, v, z, ii = u[k], v[k], Xc[k, 2], ii[k]
    Z = np.full((480, 640), np.inf); S = np.full((480, 640), -1)
    o = np.argsort(-z)   # far first, near overwrite; 3x3 splat
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1): Z[v[o] + dv, u[o] + du] = z[o]; S[v[o] + dv, u[o] + du] = SEG[ii[o]]
    return Z, S


fs = sorted(glob.glob(f'{FR}/f*.json')); P = []
for f in fs:
    m = json.load(open(f))
    if m.get('in_travel_pose') and m.get('base_pose_map') and os.path.exists(f.replace('.json', '_depth.png')): P.append((m['base_pose_map'], m['frame'], f, m['K']))
stops = []
for bp, fr, f, K in P:
    for s in stops:
        if np.hypot(bp[0] - s['c'][0], bp[1] - s['c'][1]) < 0.5 and abs(np.angle(np.exp(1j * (bp[2] - s['yaw'])))) < 0.3: s['fr'].append((bp, fr, f, K)); break
    else: stops.append(dict(c=bp[:2], yaw=bp[2], fr=[(bp, fr, f, K)]))
stops = [s for s in stops if len(s['fr']) >= 3]
print(len(P), 'travel frames,', len(stops), 'stops')
res, seg_rows, new_rows = [], {}, []
for si, s in enumerate(stops):
    fr = s['fr'][:: max(1, len(s['fr']) // 8)][:8]
    near = np.where((np.abs(X[:, 0] - s['c'][0]) < MAX_R + 3) & (np.abs(X[:, 1] - s['c'][1]) < MAX_R + 3))[0]
    st = near[(HZ[near] > 0.10) & (HZ[near] < 2.2)]; T = cKDTree(X[st])
    L = [(bp, f, K, cv2.imread(f.replace('.json', '_depth.png'), -1) * 0.001) for bp, _, f, K in fr]
    Lb = [live_base(D, np.array(K).reshape(3, 3), 6)[0] for bp, f, K, D in L]
    Lb = [b[(b[:, 2] - FB > 0.10) & (b[:, 2] - FB < 2.2)] for b in Lb]

    def score(dx, dy, dyw, sub=2500):
        sc = 0; n = 0
        for (bp, f, K, D), b in zip(L, Lb):
            if len(b) == 0: continue
            b = b[:: max(1, len(b) // sub)]; d = T.query(b2m(b, bp[0] + dx, bp[1] + dy, bp[2] + dyw))[0]; sc += (d < 0.05).sum(); n += len(d)
        return sc / max(n, 1)
    s0 = score(0, 0, 0); best = (s0, 0, 0, 0)
    for rng, stp, yr, ys in ((1.0, 0.1, 10, 2.5), (0.12, 0.03, 2.5, 0.75), (0.03, 0.01, 0.75, 0.25)):
        cx, cy, cyw = best[1:]
        for dyw in np.radians(np.arange(-yr, yr + 1e-6, ys)) + cyw:
            for dx in np.arange(-rng, rng + 1e-6, stp) + cx:
                for dy in np.arange(-rng, rng + 1e-6, stp) + cy:
                    v = score(dx, dy, dyw, 800 if rng == 1.0 else 2500)
                    if v > best[0]: best = (v, dx, dy, dyw)
        best = (score(*best[1:]),) + best[1:]
    sc1, dx, dy, dyw = best
    aligned = sc1 >= 0.45 and sc1 - s0 > -0.01
    print(f'stop {si} at ({s["c"][0]:.1f},{s["c"][1]:.1f}) {len(s["fr"])} frames: inliers {s0:.2f} -> {sc1:.2f}, offset {dx:+.2f} {dy:+.2f} m {np.degrees(dyw):+.1f} deg, aligned={aligned}')
    r = dict(stop=si, base_xy=np.round(s['c'], 2).tolist(), yaw_deg=round(float(np.degrees(s['yaw']))), frames=[x[1] for x in fr], n_travel_frames=len(s['fr']),
             inliers_before=round(s0, 3), inliers_after=round(sc1, 3), loc_offset_m=[round(dx, 3), round(dy, 3)], loc_offset_norm_m=round(float(np.hypot(dx, dy)), 3),
             loc_offset_yaw_deg=round(float(np.degrees(dyw)), 2), aligned=bool(aligned))
    res.append(r)
    if not aligned: continue
    # changes, with the aligned pose
    Tall = cKDTree(X[near]); pts_new = []; segc = {}
    vis_frame = fr[len(fr) // 2]
    for (bp, f, K, D) in L:
        K3 = np.array(K).reshape(3, 3); x, y, yw = bp[0] + dx, bp[1] + dy, bp[2] + dyw
        Xb, vv, uu = live_base(D, K3, 2); h = Xb[:, 2] - FB; Xm = b2m(Xb, x, y, yw)
        d = Tall.query(Xm)[0]; isnew = (d > NEW_M) & (h > 0.10) & (h < 1.8) & grid_free(Xm[:, :2]) & (np.linalg.norm(Xb - CAM_P, axis=1) < MAX_R)
        pts_new.append(Xm[isnew])
        Z, S = render(near, x, y, yw, K3); Dl = D.copy(); Dl[Dl < 0.3] = np.nan
        valid = np.isfinite(Z) & (Z < MAX_R) & np.isfinite(Dl)
        gone = valid & (Dl > Z + GONE_M); pres = valid & (np.abs(Dl - Z) < 0.07)
        for sid in np.unique(S[valid]):
            if sid < 0: continue
            a = segc.setdefault(int(sid), [0, 0]); a[0] += int((gone & (S == sid)).sum()); a[1] += int((pres & (S == sid)).sum())
        if f == vis_frame[2]:
            im = cv2.imread(f.replace('.json', '_raw.jpg')); im = im if im is not None else cv2.imread(f.replace('.json', '.jpg'))
            ov = im.copy(); ov[pres] = (0.55 * ov[pres] + 0.45 * np.array([0, 200, 0])).astype(np.uint8); ov[gone] = (0.4 * ov[gone] + 0.6 * np.array([255, 120, 0])).astype(np.uint8)
            nm = np.zeros((480, 640), bool); nm[vv[isnew], uu[isnew]] = True; nm = cv2.dilate(nm.astype(np.uint8), np.ones((3, 3))) > 0
            ov[nm] = (0.4 * ov[nm] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
            cv2.putText(ov, f'stop {si} f{vis_frame[1]}: green = as in the 30 Nov map, blue = map surface gone, red = new', (8, 470), 0, 0.45, (255, 255, 255), 1)
            cv2.imwrite(f'{OUT}/stop_{si:02d}.jpg', ov)
    for sid, (g, p) in segc.items():
        a = seg_rows.setdefault(sid, dict(segment=sid, gone_px=0, present_px=0, stops=[])); a['gone_px'] += g; a['present_px'] += p; a['stops'].append(si)
    Pn = np.vstack(pts_new) if pts_new else np.zeros((0, 3))
    if len(Pn):
        q = np.round(Pn / 0.05).astype(int); _, iu = np.unique(q, axis=0, return_index=True); Pn = Pn[iu]   # 5 cm voxels
        lab = np.full(len(Pn), -1); Tn = cKDTree(Pn); cid = 0
        for i in range(len(Pn)):
            if lab[i] >= 0: continue
            stack = [i]; lab[i] = cid
            while stack:
                j = stack.pop()
                for k in Tn.query_ball_point(Pn[j], 0.11):
                    if lab[k] < 0: lab[k] = cid; stack.append(k)
            cid += 1
        for c in range(cid):
            C = Pn[lab == c]
            if len(C) < 25: continue
            ext = C.max(0) - C.min(0)
            new_rows.append(dict(stop=si, n_voxels=len(C), centroid=np.round(C.mean(0), 2).tolist(), extent_m=np.round(ext, 2).tolist(),
                                 height_above_floor_m=[round(float(C[:, 2].min() - FLOOR_MAP), 2), round(float(C[:, 2].max() - FLOOR_MAP), 2)]))
changed = []
for sid, a in seg_rows.items():
    tot = a['gone_px'] + a['present_px']; l = LAB.get(sid, {}); a['label'] = l.get('label', SEGS[sid]['kind']); a['category'] = l.get('category', SEGS[sid]['kind'])
    a['gone_frac'] = round(a['gone_px'] / tot, 3) if tot else None
    a['status'] = ('moved_or_removed' if tot >= 300 and a['gone_frac'] >= 0.6 else 'partly_changed' if tot >= 300 and a['gone_frac'] >= 0.3 else 'unchanged' if tot >= 300 else 'too_few_px')
    a['centroid'] = SEGS[sid]['centroid']; changed.append(a)
changed.sort(key=lambda a: (-(a['gone_frac'] or 0)))
json.dump(dict(params=dict(NEW_M=NEW_M, GONE_M=GONE_M, MAX_R=MAX_R), stops=res, segments=changed, new_clusters=new_rows), open(f'{OUT}/stops.json', 'w'), indent=1)
with open(f'{OUT}/segments_changed.csv', 'w') as fh:
    w = csv.writer(fh); w.writerow(['segment', 'label', 'category', 'status', 'gone_frac', 'gone_px', 'present_px', 'stops', 'centroid'])
    for a in changed: w.writerow([a['segment'], a['label'], a['category'], a['status'], a['gone_frac'], a['gone_px'], a['present_px'], a['stops'], a['centroid']])
with open(f'{OUT}/new_clusters.csv', 'w') as fh:
    w = csv.writer(fh); w.writerow(['stop', 'n_voxels', 'centroid', 'extent_m', 'height_above_floor_m'])
    for n in new_rows: w.writerow([n['stop'], n['n_voxels'], n['centroid'], n['extent_m'], n['height_above_floor_m']])
print('segments seen:', len(changed), {k: sum(a['status'] == k for a in changed) for k in ('moved_or_removed', 'partly_changed', 'unchanged', 'too_few_px')})
for a in changed[:25]: print(f"  seg {a['segment']:3d} {a['status']:17s} gone {a['gone_frac']} ({a['gone_px']}/{a['gone_px'] + a['present_px']}) {a['category']}: {a['label']}")
print('new clusters:', len(new_rows))
for n in new_rows: print('  ', n)

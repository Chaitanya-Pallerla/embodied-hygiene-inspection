#!/usr/bin/env python3
"""Stage 1+2: floor fit, 2D occupancy/traversability grid, geometric segmentation of the dense cloud.

Input  (read-only): export_2026-11-30_new/dense_cloud_figures.ply, latest_poses.txt
Output (new):       data/proc_cloud.ply, data/seg_ids.npy, data/segments.json, data/grid.npz,
                    data/map.pgm + map.yaml (ROS map_server format), output/segmented_cloud.ply
"""
import os, sys, numpy as np, open3d as o3d, cv2
from scipy import ndimage
from swab_common import *

VOX = 0.02
src = os.path.join(EXPORT, 'dense_cloud_figures.ply')
print('loading', src)
pc = o3d.io.read_point_cloud(src).voxel_down_sample(VOX)
P = np.asarray(pc.points); C = (np.asarray(pc.colors) * 255).astype(np.uint8)
print('points after %.0f mm voxel: %d' % (VOX * 1000, len(P)))

# ------------------------------------------------------------------ floor
low = P[:, 2] < np.percentile(P[:, 2], 40)
fl = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[low]))
plane, inl = fl.segment_plane(distance_threshold=0.03, ransac_n=3, num_iterations=2000)
a, b, c, d = plane
if c < 0: a, b, c, d = -a, -b, -c, -d
floor_z = float(-d / c)
# Food-plant floors slope towards drains, so use a LOCAL ground height (25 cm cells) instead of one plane.
pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=24))
NRM = np.asarray(pc.normals)
gres = 0.25; gx0, gy0 = P[:, 0].min(), P[:, 1].min()
gi = ((P[:, 0] - gx0) / gres).astype(int); gj = ((P[:, 1] - gy0) / gres).astype(int)
GH = np.full((gj.max() + 1, gi.max() + 1), np.nan)
cand = (np.abs(NRM[:, 2]) > 0.85) & (np.abs(P @ np.array([a, b, c]) + d) < 0.25)   # up-facing points near the global plane
order = np.lexsort((P[cand, 2], gj[cand], gi[cand]))
ci, cj, cz = gi[cand][order], gj[cand][order], P[cand, 2][order]
key = cj * 100000 + ci; first = np.r_[True, key[1:] != key[:-1]]; starts = np.where(first)[0]; ends = np.r_[starts[1:], len(key)]
for st, en in zip(starts, ends):
    GH[cj[st], ci[st]] = cz[st + int((en - st) * 0.3)]                                 # 30th percentile = floor surface
known = ~np.isnan(GH)
_, (ri, rj) = ndimage.distance_transform_edt(~known, return_indices=True)
GH = ndimage.median_filter(GH[ri, rj], size=3)
height = (P[:, 2] - GH[gj, gi]).astype(np.float32)
print('local floor height range across map: %.2f .. %.2f m' % (np.nanmin(GH), np.nanmax(GH)))
is_floor = (height < 0.03) | ((height < 0.07) & (np.abs(NRM[:, 2]) > 0.8))

# ------------------------------------------------------------------ occupancy grid
res = CFG['grid_res']
x0, y0 = P[:, 0].min() - 0.5, P[:, 1].min() - 0.5
W = int((P[:, 0].max() + 0.5 - x0) / res) + 1; H = int((P[:, 1].max() + 0.5 - y0) / res) + 1
ix = ((P[:, 0] - x0) / res).astype(int); iy = ((P[:, 1] - y0) / res).astype(int)
floor_cnt = np.zeros((H, W), int); obst_cnt = np.zeros((H, W), int)
np.add.at(floor_cnt, (iy[is_floor], ix[is_floor]), 1)
ob = (height > 0.15) & (height < 1.20)          # anything the Husky body / folded arm could hit
np.add.at(obst_cnt, (iy[ob], ix[ob]), 1)
occupied = obst_cnt >= 3
# floor the camera saw + floor the robot body physically drove over (forward camera misses the floor near/under the robot)
route = np.loadtxt(os.path.join(EXPORT, 'latest_poses.txt'), comments='#')[:, 1:3]
swept = np.zeros((H, W), bool)
swept[((route[:, 1] - y0) / res).astype(int), ((route[:, 0] - x0) / res).astype(int)] = True
swept = ndimage.binary_dilation(swept, iterations=int(0.45 / res))
free = ((floor_cnt >= 1) | swept) & ~occupied
free = ndimage.binary_closing(free, iterations=2) & ~occupied   # fill small floor holes
dist_to_block = ndimage.distance_transform_edt(~occupied) * res       # clearance to real obstacles
traversable = free & (dist_to_block >= CFG['robot_inflation']) & ndimage.binary_erosion(free, iterations=2)
# the robot physically drove the recorded route, so its centre-line corridor is traversable even where the
# conservative inflation says otherwise (narrow passages)
_core = np.zeros((H, W), bool); _core[((route[:, 1] - y0) / res).astype(int), ((route[:, 0] - x0) / res).astype(int)] = True
traversable |= ndimage.binary_dilation(_core, iterations=3) & ~occupied
# keep the connected component that contains the recorded robot route
lab, _ = ndimage.label(traversable)
rid = lab[((route[:, 1] - y0) / res).astype(int), ((route[:, 0] - x0) / res).astype(int)]
rid = np.bincount(rid[rid > 0]).argmax() if (rid > 0).any() else 0
traversable = lab == rid
print('grid %dx%d @ %.2f m | free %.1f m2 | traversable for base centre %.1f m2' %
      (W, H, res, free.sum() * res * res, traversable.sum() * res * res))
np.savez_compressed(os.path.join(DATA, 'grid.npz'), free=free, occupied=occupied, traversable=traversable,
                    dist=dist_to_block, x0=x0, y0=y0, res=res, floor_z=floor_z, floor_plane=np.array([a, b, c, d]),
                    ground=GH, gx0=gx0, gy0=gy0, gres=gres)
# ROS map_server files (0 = free, 100 = occupied, unknown = 205 grey)
img = np.full((H, W), 205, np.uint8); img[free] = 254; img[occupied] = 0
cv2.imwrite(os.path.join(DATA, 'map.pgm'), img[::-1])
with open(os.path.join(DATA, 'map.yaml'), 'w') as f:
    f.write(f'image: map.pgm\nresolution: {res}\norigin: [{x0:.3f}, {y0:.3f}, 0.0]\nnegate: 0\n'
            f'occupied_thresh: 0.65\nfree_thresh: 0.196\n')

# ------------------------------------------------------------------ segmentation
seg = np.full(len(P), -1, int); segs = []
def add_seg(idx, kind, normal=None):
    sid = len(segs); seg[idx] = sid; Q = P[idx]
    n = normal if normal is not None else np.zeros(3)
    ext = Q.max(0) - Q.min(0)
    segs.append({'id': sid, 'kind': kind, 'n_points': int(len(idx)), 'centroid': Q.mean(0).round(3).tolist(),
                 'normal': np.round(n, 3).tolist(), 'bbox_min': Q.min(0).round(3).tolist(),
                 'bbox_max': Q.max(0).round(3).tolist(), 'extent': ext.round(3).tolist(),
                 'area_m2': round(len(idx) * VOX * VOX, 3),
                 'height_above_floor': [round(float(height[idx].min()), 2), round(float(height[idx].max()), 2)],
                 'mean_rgb': C[idx].mean(0).round().astype(int).tolist()})

# floor: split red floor vs grey grates (trench / floor drains)
hsv = cv2.cvtColor(C[None, :, :], cv2.COLOR_RGB2HSV)[0].astype(float)
fidx = np.where(is_floor)[0]
grate = fidx[(hsv[fidx, 1] < 70) & (hsv[fidx, 2] < 170)]
if len(grate):
    g = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[grate]))
    gl = np.array(g.cluster_dbscan(eps=0.06, min_points=8))
    for k in range(gl.max() + 1):
        idx = grate[gl == k]
        ext = P[idx].max(0) - P[idx].min(0)
        if len(idx) >= 60 and max(ext[:2]) > 0.4:
            add_seg(idx, 'floor_drain_candidate', np.array([0, 0, 1.0]))
rest_floor = fidx[seg[fidx] < 0]; add_seg(rest_floor, 'floor', np.array([0, 0, 1.0]))

# Surfaces above the floor: normal-class region growing (robust to the 2-4 cm "thick" surfaces of a
# multi-view merged cloud), then a per-cluster plane fit decides plane vs. object.
from sklearn.cluster import DBSCAN
import time; t0 = time.time()
pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.15, max_nn=60))
NS = np.asarray(pc.normals)
above = (seg < 0) & (height > 0.07)
up = np.where(above & (np.abs(NS[:, 2]) > 0.9))[0]
vert = np.where(above & (np.abs(NS[:, 2]) < 0.3))[0]

def plane_fit(idx):
    Q = P[idx]; c0 = Q.mean(0); w, V = np.linalg.eigh(np.cov((Q - c0).T))
    return V[:, 0], float(np.sqrt(max(w[0], 0))), np.sqrt(np.maximum(w, 0))

def orient(n, idx):
    ctr = P[idx].mean(0); r = np.r_[route[np.argmin(np.linalg.norm(route - ctr[:2], axis=1))], 0.5]
    return -n if np.dot(n, r - ctr) < 0 else n

lab = DBSCAN(eps=0.05, min_samples=10, n_jobs=-1).fit_predict(np.c_[P[up, :2], P[up, 2:3] * 3])
for k in range(lab.max() + 1):
    idx = up[lab == k]
    if len(idx) < 200: continue
    n, rms, ev = plane_fit(idx)
    if rms < 0.025 and ev[1] * 4 >= 0.12:
        n = n if n[2] > 0 else -n
        add_seg(idx, 'horizontal_plane', n)
print('  horizontal surfaces done %.0fs' % (time.time() - t0), flush=True)

ang = np.arctan2(NS[vert, 1], NS[vert, 0]) * 2           # doubled angle: n and -n map to the same feature
lab = DBSCAN(eps=0.06, min_samples=10, n_jobs=-1).fit_predict(np.c_[P[vert], 0.15 * np.cos(ang), 0.15 * np.sin(ang)])
for k in range(lab.max() + 1):
    idx = vert[lab == k]
    if len(idx) < 250: continue
    n, rms, ev = plane_fit(idx)
    if rms < 0.03 and ev[1] * 4 >= 0.15 and abs(n[2]) < 0.35:
        add_seg(idx, 'vertical_plane', orient(n, idx))
print('  vertical surfaces done %.0fs' % (time.time() - t0), flush=True)
print('planes found: %d segments so far' % len(segs))

# remaining points -> object clusters
rem = np.where((seg < 0) & (height > 0.07))[0]
oc = DBSCAN(eps=0.05, min_samples=8, n_jobs=-1).fit_predict(P[rem])
for k in range(oc.max() + 1):
    idx = rem[oc == k]
    if len(idx) >= 150: add_seg(idx, 'object_cluster')
print('total segments', len(segs), '| unassigned points', int((seg < 0).sum()))

# outputs
o3d.io.write_point_cloud(os.path.join(DATA, 'proc_cloud.ply'), pc)
np.save(os.path.join(DATA, 'seg_ids.npy'), seg)
np.save(os.path.join(DATA, 'height.npy'), height.astype(np.float32))
save_json({'voxel': VOX, 'floor_z': floor_z, 'segments': segs}, 'segments.json')
rng = np.random.default_rng(3); pal = (rng.random((len(segs), 3)) * 200 + 55).astype(np.uint8)
for s in segs:
    if s['kind'] == 'floor': pal[s['id']] = (150, 120, 110)
    if s['kind'] == 'floor_drain_candidate': pal[s['id']] = (0, 90, 255)
SC = np.where(seg[:, None] >= 0, pal[np.maximum(seg, 0)], (60, 60, 60)).astype(np.uint8)
write_ply(os.path.join(OUT, 'segmented_cloud.ply'), P.astype(np.float32), SC)
from collections import Counter
print(Counter(s['kind'] for s in segs))

#!/usr/bin/env python3
"""Clean north-west view of the 30 Nov map (same camera as swab_new/scripts/render_nw_figures.py, map 1).
Read-only inputs: export_2026-11-30_new/dense_cloud_figures.ply, latest_poses.txt, swab_new/data/grid.npz.
Cleaning (points are only removed, never moved or recoloured):
  1. statistical outlier removal on the full-resolution cloud (no voxel averaging, which blends colours from different
     photos and blurs texture; set NOVOX=0 for the old 1.2 cm averaging)
  2. keep 0.05-2.8 m above the floor, inside the mapped area (1 m margin around the 30 Nov grid's seen cells)
  3. radius outlier removal (>= 30 neighbours within 5 cm) and removal of isolated clusters (< 80 voxels of 5 cm)
Floor fill (marked in the caption): grid cells the map saw as free get a thin floor layer in the median floor colour,
drawn under the real points, so floor holes from the camera's narrow view do not look like pits.
Output: map_figs/nw_map_clean.{png,pdf}; cleaned cloud cache: map_figs/clean_cloud.npz (for the panoramas)."""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, math, numpy as np, open3d as o3d, cv2, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
R0 = (REPO_ROOT + ''); EXP = f'{R0}/export_2026-11-30_new'; D = f'{R0}/swab_new/data'; OUT = f'{R0}/paper_metrics/map_figs'
W, H = 2400, 1600; AZ, EL, ZOOM = 135, 40, 0.50
G = np.load(f'{D}/grid.npz'); FZ = float(G['floor_z']); res, x0, y0 = float(G['res']), float(G['x0']), float(G['y0'])
free, occ = G['free'].astype(bool), G['occupied'].astype(bool)
print('loading ...'); pc = o3d.io.read_point_cloud(f'{EXP}/dense_cloud_figures.ply'); pc = pc if os.environ.get('NOVOX', '1') == '1' else pc.voxel_down_sample(0.012); n0 = len(pc.points)
pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
P = np.asarray(pc.points); h = P[:, 2] - FZ
seen = cv2.dilate((free | occ).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0       # 1 m margin around anything the grid saw
i = ((P[:, 1] - y0) / res).astype(int); j = ((P[:, 0] - x0) / res).astype(int)
ins = (i >= 0) & (i < seen.shape[0]) & (j >= 0) & (j < seen.shape[1]); inroom = np.zeros(len(P), bool); inroom[ins] = seen[i[ins], j[ins]]
pc = pc.select_by_index(np.where(inroom & (h > -0.05) & (h < 2.8))[0])
pc, _ = pc.remove_radius_outlier(nb_points=30, radius=0.05)
lab = np.array(pc.voxel_down_sample(0.05).cluster_dbscan(eps=0.12, min_points=4))
coarse = pc.voxel_down_sample(0.05); cnt = np.bincount(lab[lab >= 0]); keepc = np.where(cnt >= 80)[0]
okc = np.isin(lab, keepc); kd = o3d.geometry.KDTreeFlann(coarse); P = np.asarray(pc.points); keep = np.zeros(len(P), bool)
CP = np.asarray(coarse.points)
from scipy.spatial import cKDTree
d, nn = cKDTree(CP).query(P); keep = okc[nn] & (d < 0.06)
pc = pc.select_by_index(np.where(keep)[0]); P = np.asarray(pc.points); C = np.asarray(pc.colors)
print(f'points: {n0} -> {len(P)}')
# floor fill on free cells
fl = (P[:, 2] - FZ) < 0.04; fcol = np.median(C[fl], 0) if fl.sum() else np.array([0.75, 0.55, 0.5])
ii, jj = np.where(free); sub = 4; g = (np.arange(sub) + 0.5) / sub
fx = (x0 + (jj[:, None, None] + g[None, :, None]) * res).ravel(); fy = (y0 + (ii[:, None, None] + g[None, None, :]) * res).ravel()
FP = np.c_[fx, fy, np.full(len(fx), FZ - 0.01)]; floor = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(FP))
floor.colors = o3d.utility.Vector3dVector(np.tile(fcol * 0.92 + 0.08, (len(FP), 1)))
np.savez_compressed(f'{OUT}/clean_cloud.npz', P=P.astype(np.float32), C=(C * 255).astype(np.uint8), FP=FP.astype(np.float32), fcol=fcol)
# trajectory tube (same as map 1)
T = np.loadtxt(f'{EXP}/latest_poses.txt', comments='#')[:, 1:3]
def tube(T, col, r=0.05):
    m = o3d.geometry.TriangleMesh()
    for a, b in zip(T[:-1], T[1:]):
        v = b - a; L = np.linalg.norm(v)
        if L < 1e-4 or L > 1.0: continue
        c = o3d.geometry.TriangleMesh.create_cylinder(radius=r, height=L, resolution=8); z = np.array([0, 0, 1.0]); dd = v / L
        ax = np.cross(z, dd); s = np.linalg.norm(ax)
        Rm = np.eye(3) if s < 1e-6 else o3d.geometry.get_rotation_matrix_from_axis_angle(ax / s * np.arccos(np.clip(z @ dd, -1, 1)))
        c.rotate(Rm, center=[0, 0, 0]); c.translate((a + b) / 2); m += c
    m.paint_uniform_color(col); m.compute_vertex_normals(); return m
def sphere(p, col, r=0.18):
    s = o3d.geometry.TriangleMesh.create_sphere(radius=r, resolution=20); s.translate(p); s.paint_uniform_color(col); s.compute_vertex_normals(); return s
Tz = np.c_[T, np.full(len(T), FZ + 0.06)]
geo = [floor, tube(Tz, [0.85, 0.1, 0.1], 0.045), sphere(Tz[0], [0.1, 0.65, 0.2]), sphere(Tz[-1], [0.15, 0.3, 0.9])]
vis = o3d.visualization.Visualizer(); vis.create_window(width=W, height=H, visible=False); vis.add_geometry(pc)
for g_ in geo: vis.add_geometry(g_)
ro = vis.get_render_option(); ro.background_color = np.array([1, 1, 1]); ro.point_size = 3.0; ro.light_on = False; ro.mesh_show_back_face = True
lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0); c = (lo + hi) / 2
a, e = math.radians(AZ), math.radians(EL); ctr = vis.get_view_control()
ctr.set_lookat(c); ctr.set_front([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]); ctr.set_up([0, 0, 1]); ctr.set_zoom(ZOOM)
vis.poll_events(); vis.update_renderer(); img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8); vis.destroy_window()
ys, xs = np.where(img.min(axis=2) < 250); img = img[max(0, ys.min() - 20):ys.max() + 20, max(0, xs.min() - 20):xs.max() + 20]
cv2.imwrite(f'{OUT}/_nw_render.png', img[:, :, ::-1])
hh, ww = img.shape[:2]; fig = plt.figure(figsize=(ww / 200, hh / 200 + 0.75), dpi=200)
ax = fig.add_axes([0, 0.45 / (hh / 200 + 0.75), 1, (hh / 200) / (hh / 200 + 0.75)]); ax.imshow(img); ax.axis('off')
fig.legend(handles=[Line2D([], [], color=(0.85, 0.1, 0.1), lw=4, label='joystick mapping drive (50.4 m)'), Line2D([], [], marker='o', ls='', color=(0.1, 0.65, 0.2), ms=11, label='start'),
                    Line2D([], [], marker='o', ls='', color=(0.15, 0.3, 0.9), ms=11, label='end'), Patch(fc=fcol * 0.92 + 0.08, label='floor seen as free (from the occupancy grid)')],
           loc='lower center', ncol=4, frameon=False, fontsize=10)
fig.savefig(f'{OUT}/nw_map_clean.png', dpi=200); fig.savefig(f'{OUT}/nw_map_clean.pdf'); print('ok')

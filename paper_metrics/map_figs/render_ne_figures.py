#!/usr/bin/env python3
# Copy of swab_new/scripts/render_nw_figures.py with only the view changed to north-east (azimuth 45); writes to paper_metrics/map_figs/ne_figs/.
"""North-west isometric figures of the 2026-11-30 map (same view/style as export_2026-07-23_latest/render_figs.py iso_NW).

  1_mapping_trajectory      true-colour map + joystick mapping drive (red tube, green start, blue end)
  2_autonomous_navigation   true-colour map + 20 auto-waypoints (orange) + autonomous driven paths (red) + touch sites
  3_reachability            map + swab candidates: reachable (green) / not reachable (red), touched sites (large)
  4_classification          map coloured by VLM category group
  5_risk                    map coloured by VLM risk prior (heat map)
Output: swab_new/output/paper_figures_nw/<name>.png (+ .pdf with legend). Inputs are only read.
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, sys, json, glob, math, numpy as np, yaml, open3d as o3d, cv2, rosbag
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0, (REPO_ROOT + '/swab_new/scripts'))
from swab_common import EXPORT, DATA, OUT
from fig_style import GROUPS, REACH, NOREACH, group_of, hex2rgb

BASE = (REPO_ROOT + ''); FIG = (REPO_ROOT + '/paper_metrics/map_figs/ne_figs'); os.makedirs(FIG, exist_ok=True)
W, H = 2400, 1600; AZ, EL, ZOOM = 45, 40, 0.50
G = np.load(DATA + '/grid.npz'); GH, gx0, gy0, gres = G['ground'], float(G['gx0']), float(G['gy0']), float(G['gres'])


def ground(x, y):
    i = np.clip(((np.asarray(y) - gy0) / gres).astype(int), 0, GH.shape[0] - 1); j = np.clip(((np.asarray(x) - gx0) / gres).astype(int), 0, GH.shape[1] - 1)
    return GH[i, j]


def on_floor(xy, lift=0.06): xy = np.asarray(xy)[:, :2]; return np.c_[xy, ground(xy[:, 0], xy[:, 1]) + lift]


def tube(T, col, r=0.05):
    m = o3d.geometry.TriangleMesh()
    for a, b in zip(T[:-1], T[1:]):
        v = b - a; L = np.linalg.norm(v)
        if L < 1e-4 or L > 1.0: continue                          # skip localization jumps
        c = o3d.geometry.TriangleMesh.create_cylinder(radius=r, height=L, resolution=8); z = np.array([0, 0, 1.0]); d = v / L
        ax = np.cross(z, d); s = np.linalg.norm(ax)
        R = np.eye(3) if s < 1e-6 else o3d.geometry.get_rotation_matrix_from_axis_angle(ax / s * np.arccos(np.clip(z @ d, -1, 1)))
        c.rotate(R, center=[0, 0, 0]); c.translate((a + b) / 2); m += c
    m.paint_uniform_color(col); m.compute_vertex_normals(); return m


def sphere(p, col, r=0.18):
    s = o3d.geometry.TriangleMesh.create_sphere(radius=r, resolution=16); s.translate(p); s.paint_uniform_color(col); s.compute_vertex_normals(); return s


def render(pc, extra, name):
    vis = o3d.visualization.Visualizer(); vis.create_window(width=W, height=H, visible=False); vis.add_geometry(pc)
    for g in extra: vis.add_geometry(g)
    ro = vis.get_render_option(); ro.background_color = np.array([1, 1, 1]); ro.point_size = 2.5; ro.light_on = False; ro.mesh_show_back_face = True
    P = np.asarray(pc.points); lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0); c = (lo + hi) / 2
    a, e = math.radians(AZ), math.radians(EL); ctr = vis.get_view_control()
    ctr.set_lookat(c); ctr.set_front([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]); ctr.set_up([0, 0, 1]); ctr.set_zoom(ZOOM)
    vis.poll_events(); vis.update_renderer(); img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8); vis.destroy_window()
    ys, xs = np.where(img.min(axis=2) < 250); img = img[max(0, ys.min() - 20):ys.max() + 20, max(0, xs.min() - 20):xs.max() + 20]   # crop white margin
    cv2.imwrite(os.path.join(FIG, f'_{name}_render.png'), img[:, :, ::-1]); return img


def finish(img, name, title, handles, ncol=3):
    import textwrap
    h, w = img.shape[:2]; lines = textwrap.wrap(title, 95)
    LEG = 0.35 * math.ceil(len(handles) / ncol) + 0.3; TOP = 0.28 * len(lines) + 0.30; IH = h / 200; FH = IH + LEG + TOP
    fig = plt.figure(figsize=(w / 200, FH), dpi=200)
    ax = fig.add_axes([0, LEG / FH, 1, IH / FH]); ax.imshow(img); ax.axis('off')          # image sits between legend band and title band
    fig.text(0.5, 1 - 0.15 / FH, '\n'.join(lines), fontsize=12, weight='bold', va='top', ha='center')
    fig.legend(handles=handles, loc='lower center', ncol=ncol, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=200); fig.savefig(os.path.join(FIG, f'{name}.pdf')); plt.close(fig); print('wrote', name)


# ------------------------------------------------------------------ clouds
print('loading clouds ...')
true = o3d.io.read_point_cloud(EXPORT + '/dense_cloud_figures.ply').voxel_down_sample(0.012)
true, _ = true.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
proc = o3d.io.read_point_cloud(DATA + '/proc_cloud.ply'); seg = np.load(DATA + '/seg_ids.npy'); PP = np.asarray(proc.points)
labels = {l['id']: l for l in json.load(open(DATA + '/vlm_labels.json'))['labels']}


def faded(pc, f=0.55):
    q = o3d.geometry.PointCloud(pc); C = np.asarray(q.colors); q.colors = o3d.utility.Vector3dVector(C * (1 - f) + f); return q


RED, GREEN, BLUE, ORANGE = [0.9, 0.05, 0.05], [0.1, 0.7, 0.1], [0.1, 0.2, 0.9], [1.0, 0.55, 0.0]
TOUCH = {'spot 3 table leg (touched)': ([8.978, 7.202, 0.52], '#7b2cbf'), 'spot 1 trench drain (touched)': ([-0.27, -0.60, 0.05], '#00a6d6'),
         'deboning cone (light contact)': (None, '#e6007e'), 'table top (no contact)': ([9.07, 7.10, 0.97], '#555555')}

# 1. mapping trajectory ------------------------------------------------
T = np.loadtxt(EXPORT + '/latest_poses.txt', comments='#')[:, 1:3]; Tz = on_floor(T)
img = render(true, [tube(Tz, RED), sphere(Tz[0], GREEN), sphere(Tz[-1], BLUE)], '1_mapping_trajectory')
finish(img, '1_mapping_trajectory', 'New plant map (2026-11-30), north-east view: joystick mapping drive, 50.4 m, 921 nodes',
       [Line2D([], [], color='red', lw=4, label='mapping trajectory'), Line2D([], [], marker='o', ls='', color='green', ms=11, label='start'),
        Line2D([], [], marker='o', ls='', color='blue', ms=11, label='end')])

# 2. autonomous navigation --------------------------------------------
W20 = yaml.safe_load(open(BASE + '/nav_new/config/waypoints_loop.yaml'))['waypoints']; WP = on_floor([[w['x'], w['y']] for w in W20], 0.10)
paths = []
for run in ['2026-11-30_151949', '2026-11-30_155145', '2026-11-30_160508', '2026-11-30_171528']:
    xy = []
    for _, m, _ in rosbag.Bag(f'{BASE}/nav_new/runs/{run}/eval.bag').read_messages(topics=['/rtabmap/localization_pose']):
        p = m.pose.pose.position; xy.append([p.x, p.y])
    xy = np.array(xy); keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 0.02]; xy = xy[keep]
    # drop localization output outside the mapped floor (pose before RTAB-Map re-localized at a run start)
    fr = G['free']; x0g, y0g, rg = float(G['x0']), float(G['y0']), float(G['res'])
    ii = ((xy[:, 1] - y0g) / rg).astype(int); jj = ((xy[:, 0] - x0g) / rg).astype(int)
    ins = (ii >= 0) & (ii < fr.shape[0]) & (jj >= 0) & (jj < fr.shape[1])
    ok = np.zeros(len(xy), bool); ok[ins] = fr[ii[ins], jj[ins]]
    from scipy import ndimage as _nd; ok = _nd.binary_opening(ok, iterations=3)          # remove isolated in/out flips
    for seg_ in np.split(np.arange(len(xy)), np.where(np.diff(ok.astype(int)) != 0)[0] + 1):
        if ok[seg_[0]] and len(seg_) > 5: paths.append(on_floor(xy[seg_]))
# cone position in map: from the cone touch point (base_link) and the robot pose at that touch
Pc = json.load(open(f'{BASE}/nav_new/runs/2026-11-30_171528/touch_900/plan.json')); bx, by, byaw = Pc['base_pose']; t = Pc['target_bl']
cone_map = [bx + t[0] * math.cos(byaw) - t[1] * math.sin(byaw), by + t[0] * math.sin(byaw) + t[1] * math.cos(byaw), 1.24]
TOUCH['deboning cone (light contact)'] = (cone_map, '#e6007e')
geo = [tube(on_floor(np.c_[WP[:, :2], ][list(range(len(WP))) + [0]], 0.08), [0.15, 0.35, 0.95], r=0.025)] + [sphere(p, ORANGE, 0.12) for p in WP]
geo += [tube(p, RED, 0.045) for p in paths]
for k, (p, col) in TOUCH.items(): geo.append(sphere(np.array([p[0], p[1], float(ground(p[0], p[1])) + 0.06 + 0.0]) if 'drain' in k else np.r_[p[:2], float(ground(p[0], p[1])) + max(0.2, p[2] - 0.15)], hex2rgb(col), 0.16))
img = render(true, geo, '2_autonomous_navigation')
finish(img, '2_autonomous_navigation', 'Autonomous navigation: 20 auto-waypoints and the driven paths (no in-place rotation)',
       [Line2D([], [], marker='o', ls='-', color=(0.15, 0.35, 0.95), mfc='orange', mec='orange', ms=10, lw=2, label='auto-waypoint loop (every 2.5 m)'),
        Line2D([], [], color='red', lw=4, label='autonomous driven paths (4 runs, localization)')] +
       [Line2D([], [], marker='o', ls='', color=c, ms=11, label=k) for k, (_, c) in TOUCH.items()], ncol=2)

# 3. reachability -----------------------------------------------------------
C = json.load(open(DATA + '/candidates.json'))['candidates']
geo = []
for c in C: geo.append(sphere(c['point'], hex2rgb(REACH) if c['reachable'] else hex2rgb(NOREACH), 0.045))
for k, (p, col) in TOUCH.items(): geo.append(sphere(np.r_[p[:2], float(ground(p[0], p[1])) + max(0.05, p[2] - 0.13)], hex2rgb(col), 0.14))
img = render(faded(proc, 0.45), geo, '3_reachability')
nre = sum(c['reachable'] for c in C)
finish(img, '3_reachability', f'Reachability (UR5e on Husky, 23 cm swab): {nre} of {len(C)} candidate swab points reachable',
       [Line2D([], [], marker='o', ls='', color=REACH, ms=10, label=f'reachable ({nre})'), Line2D([], [], marker='o', ls='', color=NOREACH, ms=10, label=f'not reachable ({len(C) - nre})')] +
       [Line2D([], [], marker='o', ls='', color=c, ms=12, label=k) for k, (_, c) in TOUCH.items()], ncol=3)

# 4. classification ---------------------------------------------------------
cls = o3d.geometry.PointCloud(proc); col = np.tile(np.array(hex2rgb(GROUPS[-1][1])), (len(PP), 1))
for sid, l in labels.items(): col[seg == sid] = hex2rgb(GROUPS[group_of(l['category'])][1])
cls.colors = o3d.utility.Vector3dVector(col)
img = render(cls, [], '4_classification')
finish(img, '4_classification', 'VLM classification of the new map (Claude, Set-of-Marks; 242 of 338 segments labelled)',
       [Patch(color=g[1], label=g[0]) for g in GROUPS], ncol=3)

# 5. risk -------------------------------------------------------------------------
cmap = plt.get_cmap('YlOrRd'); rk = o3d.geometry.PointCloud(proc); col = np.tile([0.82, 0.82, 0.82], (len(PP), 1))
for sid, l in labels.items():
    if l.get('source') == 'claude-session-vlm' or l.get('risk_prior') is not None:
        col[seg == sid] = cmap(0.15 + 0.85 * float(l['risk_prior']))[:3]
rk.colors = o3d.utility.Vector3dVector(col)
img = render(rk, [], '5_risk')
finish(img, '5_risk', 'VLM risk prior (Listeria/Salmonella indicator likelihood) on the new map',
       [Patch(color=cmap(0.15 + 0.85 * v)[:3], label=f'risk {v:.1f}') for v in (0.2, 0.4, 0.6, 0.8, 0.95)] + [Patch(color=(0.82, 0.82, 0.82), label='not rated')], ncol=6)
print('all figures in', FIG)

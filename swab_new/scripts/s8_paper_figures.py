#!/usr/bin/env python3
"""Stage 8: publication figures for the swab-planning pipeline (writes only to output/paper_figures/).

fig1_segmentation      (a) true-colour map, (b) VLM semantic segmentation, same view; shared legend
fig2_reachability      3D map with reachable / unreachable swab candidates, selected patches, base poses, A* route
fig3_mission_plan      top-down floor plan: drivable area, structure <= 1.6 m by class, route, base footprints, spots
fig4_analysis          (a) candidate height vs reachability, (b) risk vs feasibility with utility contours, (c) per class
fig5_spot_closeups     robot at the contact pose for each of the 5 swab spots (Open3D renders + captions)
fig6_vlm_evidence      Set-of-Marks prompt image + the camera frames that justify the selected spots
Each figure is saved as 300-dpi PNG and as PDF. Requires scene.json from s9_web_export.py (mission replay).
"""
import os, sys, json, subprocess, textwrap, numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, Polygon
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import open3d as o3d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swab_common import *
from fig_style import GROUPS, REACH, NOREACH, group_of, hex2rgb

FIG = os.path.join(OUT, 'paper_figures'); TMP = os.path.join(FIG, '_render'); os.makedirs(TMP, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'legend.fontsize': 7.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#555555', 'axes.linewidth': 0.6, 'grid.color': '#e3e3e3', 'grid.linewidth': 0.5,
                     'savefig.dpi': 300, 'pdf.fonttype': 42})
INK, INK2 = '#1a1a1a', '#555555'
ZONE_SHADES = {1: '#0d3b78', 2: '#2a78d6', 3: '#9cc3f0'}         # ordinal -> one hue, dark = most critical
ZONE_MARK = {1: 'o', 2: 's', 3: '^'}
SPOT_FC, PATCH_C, BASE_C, ROUTE_C = 'white', '#ffc400', '#1f5fbf', '#222222'

# ------------------------------------------------------------------ data
labels = {l['id']: l for l in load_json('vlm_labels.json')['labels']}
segs = {s['id']: s for s in load_json('segments.json')['segments']}
cands = load_json('candidates.json')['candidates']
ranked = load_json('ranked_candidates.json')['ranked']
SC = json.load(open(os.path.join(EXPORT, 'web_viewer', 'swab', 'scene.json')))
spots = SC['spots']
g = np.load(os.path.join(DATA, 'grid.npz')); res, x0, y0, floor_z = float(g['res']), float(g['x0']), float(g['y0']), float(g['floor_z'])
P, Crgb = read_ply_xyzrgb(os.path.join(DATA, 'proc_cloud.ply')); seg = np.load(os.path.join(DATA, 'seg_ids.npy'))
grp = np.full(len(P), len(GROUPS) - 1, np.int16)
for sid, l in labels.items(): grp[seg == sid] = group_of(l['category'])
GL = np.array([hex2rgb(gg[1]) for gg in GROUPS]); Csem = (GL[grp] * 255).astype(np.uint8)
hfl = P[:, 2] - floor_z
keep = hfl < 2.9                                                 # drop the roof so the figures can see in
lookat = np.percentile(P[keep], 50, axis=0); lookat[2] = floor_z + 0.6


def save_npz(name, Pn, Cn):
    f = os.path.join(TMP, name + '.npz'); np.savez(f, P=Pn.astype(np.float32), C=Cn.astype(np.uint8)); return f


def front(az, el):
    a, e = np.radians(az), np.radians(el); return [float(np.cos(e) * np.cos(a)), float(np.cos(e) * np.sin(a)), float(np.sin(e))]


def render(job, tag):
    job.setdefault('out_dir', TMP); jf = os.path.join(TMP, tag + '_job.json'); json.dump(job, open(jf, 'w'))
    subprocess.run([sys.executable, os.path.join(HERE, 's8_render.py'), jf], check=True, stdout=subprocess.DEVNULL)
    return {v['name']: (plt.imread(os.path.join(TMP, v['name'] + '.png')), json.load(open(os.path.join(TMP, v['name'] + '.json')))['proj'])
            for v in job['views']}


def save(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(os.path.join(FIG, f'{name}.{ext}'), bbox_inches='tight', pad_inches=0.03, facecolor='white')
    plt.close(fig); print('saved', name)


def spot_marker(ax, x, y, n, cur=False, s=8):
    ax.text(x, y, str(n), ha='center', va='center', fontsize=s - 1, fontweight='bold', color=INK, zorder=20,
            bbox=dict(boxstyle='circle,pad=0.25', fc=PATCH_C if cur else SPOT_FC, ec=INK, lw=1.1))


# ------------------------------------------------------------------ meshes (written once)
def cyl(a, b, r, col, res_=10):
    a, b = np.asarray(a, float), np.asarray(b, float); v = b - a; L = np.linalg.norm(v)
    m = o3d.geometry.TriangleMesh.create_cylinder(radius=r, height=max(L, 1e-4), resolution=res_)
    z = np.array([0, 0, 1.0]); d = v / max(L, 1e-9); ax = np.cross(z, d); s = np.linalg.norm(ax)
    if s > 1e-6: m.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle(ax / s * np.arccos(np.clip(z @ d, -1, 1))), center=[0, 0, 0])
    elif d[2] < 0: m.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle([np.pi, 0, 0]), center=[0, 0, 0])
    m.translate((a + b) / 2); m.paint_uniform_color(col); return m


def box(center, size, Rm, col):
    m = o3d.geometry.TriangleMesh.create_box(*size); m.translate(-np.array(size) / 2); m.rotate(Rm, center=[0, 0, 0]); m.translate(center)
    m.paint_uniform_color(col); return m


def rotz(t): c, s = np.cos(t), np.sin(t); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def patch_mesh(p, n, size=0.10, col=hex2rgb(PATCH_C)):
    T = tool_goal_from_surface(np.array(p), np.array(n)); m = box(np.array(p) + np.array(n) * 0.008, (size, size, 0.012), T[:3, :3], col)
    return m + cyl(np.array(p), np.array(p) + np.array(n) * 0.30, 0.012, col) + cyl(np.array(p) + np.array(n) * 0.30, np.array(p) + np.array(n) * 0.30 + np.array(n) * 1e-3, 0.03, col)


def footprint(bx, by, yaw, col=hex2rgb(BASE_C), z=None):
    z = floor_z + 0.03 if z is None else z; Rz = rotz(yaw); hw, hh = 0.495, 0.335
    C = [np.array([bx, by, z]) + Rz @ np.array([a, b, 0]) for a, b in ((hw, hh), (-hw, hh), (-hw, -hh), (hw, -hh))]
    m = o3d.geometry.TriangleMesh()
    for i in range(4): m += cyl(C[i], C[(i + 1) % 4], 0.035, col, 6)
    m += cyl(np.array([bx, by, z]), np.array([bx, by, z]) + Rz @ np.array([hw + 0.25, 0, 0]), 0.018, col, 6)
    return m


def robot_mesh(frame):
    x, y, yaw, z = frame['b']; Rz = rotz(yaw); T = lambda q: np.array([x, y, z]) + Rz @ np.asarray(q)
    m = box(T([0, 0, 0.05]), (0.99, 0.67, 0.25), Rz, (0.15, 0.15, 0.15)) + box(T([0, 0, 0.2]), (0.8, 0.57, 0.04), Rz, (0.95, 0.76, 0.0))
    for wx, wy in ((0.256, 0.32), (0.256, -0.32), (-0.256, 0.32), (-0.256, -0.32)):
        m += cyl(T([wx, wy - 0.055, 0]), T([wx, wy + 0.055, 0]), 0.165, (0.1, 0.1, 0.1), 16)
    pts = [T([frame['a'][0][0], frame['a'][0][1], 0.22])] + [T(a) for a in frame['a']]
    for i in range(len(pts) - 1):
        if np.linalg.norm(pts[i + 1] - pts[i]) < 1e-3: continue
        last = i == len(pts) - 2
        m += cyl(pts[i], pts[i + 1], 0.012 if last else 0.045, (1, 1, 1) if last else (0.55, 0.62, 0.70), 12)
        s_ = o3d.geometry.TriangleMesh.create_sphere(0.02 if last else 0.055, 8); s_.translate(pts[i + 1])
        s_.paint_uniform_color((0.85, 0.1, 0.65) if last else (0.55, 0.62, 0.70)); m += s_
    return m


def write_mesh(name, m):
    f = os.path.join(TMP, name + '.ply'); m.compute_vertex_normals(); o3d.io.write_triangle_mesh(f, m); return f


# ================================================================== Fig 1: true colour vs semantic segmentation
f_rgb = save_npz('rgb', P[keep], Crgb[keep]); f_sem = save_npz('sem', P[keep], Csem[keep])
V1 = dict(lookat=lookat.tolist(), front=front(215, 48), up=[0, 0, 1], zoom=0.36)
R1 = render({'point_size': 2.2, 'views': [dict(name='f1_rgb', clouds=[f_rgb], **V1), dict(name='f1_sem', clouds=[f_sem], **V1)]}, 'f1')
pcount = np.bincount(grp[keep], minlength=len(GROUPS)); segcount = np.zeros(len(GROUPS), int)
for l in labels.values(): segcount[group_of(l['category'])] += 1
fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.0), gridspec_kw=dict(wspace=0.02))
fig.subplots_adjust(bottom=0.24)
for ax, k, t in ((axs[0], 'f1_rgb', '(a) RTAB-Map point cloud (RGB)'), (axs[1], 'f1_sem', '(b) Semantic segmentation (VLM labels)')):
    ax.imshow(R1[k][0]); ax.set_axis_off(); ax.set_title(t, loc='left', fontsize=8.5, color=INK)
hs = [Patch(fc=gg[1], ec='none', label=f'{gg[0]} ({segcount[i]} seg., {pcount[i] / pcount.sum() * 100:.0f}%)') for i, gg in enumerate(GROUPS)]
lax = fig.add_axes([0.0, 0.0, 1.0, 0.2]); lax.set_axis_off()   # own axes: old matplotlib drops fig.legend from the tight crop
lax.legend(handles=hs, loc='center', ncol=2, frameon=False, handlelength=1.0, columnspacing=2.0, fontsize=6.3)
save(fig, 'fig1_segmentation')

# ================================================================== Fig 2: reachability in 3D
grey = (np.full((keep.sum(), 3), 200) * 0.55 + Crgb[keep] * 0.45).astype(np.uint8)
f_grey = save_npz('grey', P[keep], grey)
mR = o3d.geometry.TriangleMesh(); mN = o3d.geometry.TriangleMesh()
for c in cands:
    if c['reachable']:
        s_ = o3d.geometry.TriangleMesh.create_sphere(0.09, 8); s_.translate(c['point']); s_.paint_uniform_color(hex2rgb(REACH)); mR += s_
    else:
        mN += box(np.array(c['point']), (0.11, 0.11, 0.11), np.eye(3), hex2rgb(NOREACH))
mPlan = o3d.geometry.TriangleMesh()
for s in spots:
    sp_ = o3d.geometry.TriangleMesh.create_sphere(0.16, 12); sp_.translate(s['point']); sp_.paint_uniform_color(hex2rgb(PATCH_C))
    mPlan += sp_ + patch_mesh(s['point'], s['normal'], 0.20) + footprint(*s['base'][:3])
    pth = [np.array([q[0], q[1], floor_z + 0.06]) for q in s['path']]
    for a, b in zip(pth[:-1], pth[1:]): mPlan += cyl(a, b, 0.055, hex2rgb(ROUTE_C), 6)
files2 = [write_mesh('reach', mR), write_mesh('noreach', mN), write_mesh('plan', mPlan)]
proj = [list(np.array(s['point']) + [0, 0, 0.75]) for s in spots]
V2 = dict(lookat=lookat.tolist(), front=front(215, 58), up=[0, 0, 1], zoom=0.36)
R2 = render({'point_size': 2.0, 'views': [dict(name='f2', clouds=[f_grey], meshes=files2, project=proj, **V2)]}, 'f2')
im, pj = R2['f2']
fig, ax = plt.subplots(figsize=(7.16, 5.0)); ax.imshow(im); ax.set_axis_off()
for s, (u, v, z, occ) in zip(spots, pj): spot_marker(ax, u, v, s['n'], s=9)
nR, nT = sum(c['reachable'] for c in cands), len(cands)
hs = [Line2D([], [], marker='o', ls='', mfc=REACH, mec='none', ms=6, label=f'Reachable swab candidate ({nR})'),
      Line2D([], [], marker='s', ls='', mfc=NOREACH, mec='none', ms=5, label=f'Not reachable ({nT - nR})'),
      Line2D([], [], marker='s', ls='', mfc=PATCH_C, mec='none', ms=6, label='Selected 10 x 10 cm swab patch + normal'),
      Line2D([], [], color=BASE_C, lw=1.5, label='Husky base pose for the spot'),
      Line2D([], [], color=ROUTE_C, lw=1.8, label='A* route between spots'),
      Line2D([], [], marker='o', ls='', mfc='white', mec=INK, ms=8, label='Swab order (clean to dirty)')]
ax.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=7)
save(fig, 'fig2_reachability')

# ================================================================== Fig 3: top-down mission plan
H_, W_ = g['traversable'].shape
low = (hfl > 0.08) & (hfl < 1.6)
ix = ((P[low, 0] - x0) / res).astype(int); iy = ((P[low, 1] - y0) / res).astype(int)
ok = (ix >= 0) & (ix < W_) & (iy >= 0) & (iy < H_); ix, iy, gl, zl = ix[ok], iy[ok], grp[low][ok], hfl[low][ok]
img = np.ones((H_, W_, 3)); img[g['traversable']] = 0.90
o = np.argsort(zl); img[iy[o], ix[o]] = GL[gl[o]]                  # highest point per cell wins
fl = (grp == 0) & (hfl < 0.3)                                       # drains are floor level: paint them too
jx = ((P[fl, 0] - x0) / res).astype(int); jy = ((P[fl, 1] - y0) / res).astype(int); okd = (jx >= 0) & (jx < W_) & (jy >= 0) & (jy < H_)
img[jy[okd], jx[okd]] = GL[0]
ext = [x0, x0 + W_ * res, y0, y0 + H_ * res]
ys, xs = np.nonzero(img.sum(2) < 2.99); pad_ = 10
cy0, cy1, cx0, cx1 = ys.min() - pad_, ys.max() + pad_, xs.min() - pad_, xs.max() + pad_
fig, ax = plt.subplots(figsize=(7.16, 5.6))
# rotate so the long axis of the hall is horizontal: plot (y, -x)
ax.imshow(np.transpose(img[cy0:cy1, cx0:cx1], (1, 0, 2))[::-1], extent=[y0 + cy0 * res, y0 + cy1 * res, -(x0 + cx1 * res), -(x0 + cx0 * res)],
          interpolation='nearest')
for c in cands:
    if not c['reachable']: ax.plot(c['point'][1], -c['point'][0], 'x', color=NOREACH, ms=2.6, mew=0.7, alpha=0.8, zorder=5)
for c in cands:
    if c['reachable']: ax.plot(c['point'][1], -c['point'][0], 'o', color=REACH, ms=2.6, mec='white', mew=0.3, zorder=6)
start = SC['frames'][0]['b']
for i, s in enumerate(spots):
    pth = np.array(s['path']); ax.plot(pth[:, 1], -pth[:, 0], color=ROUTE_C, lw=1.3, zorder=8, solid_capstyle='round')
    mid = pth[len(pth) // 2]; d = pth[min(len(pth) // 2 + 2, len(pth) - 1)] - mid
    if np.linalg.norm(d) > 1e-6:
        ax.annotate('', xy=(mid[1] + d[1], -(mid[0] + d[0])), xytext=(mid[1], -mid[0]), arrowprops=dict(arrowstyle='-|>', color=ROUTE_C, lw=1.1, mutation_scale=8), zorder=9)
    bx, by, yaw = s['base'][:3]; Rz = rotz(yaw)[:2, :2]
    C = np.array([[bx, by] + Rz @ np.array(q) for q in ((0.495, 0.335), (-0.495, 0.335), (-0.495, -0.335), (0.495, -0.335))])
    ax.add_patch(Polygon(np.c_[C[:, 1], -C[:, 0]], closed=True, fc=BASE_C, alpha=0.18, ec=BASE_C, lw=1.0, zorder=10))
    hd = np.array([bx, by]) + Rz @ np.array([0.65, 0]); ax.plot([by, hd[1]], [-bx, -hd[0]], color=BASE_C, lw=1.0, zorder=10)
    p = s['point']; ax.plot(p[1], -p[0], 's', color=PATCH_C, ms=5, mec=INK, mew=0.6, zorder=12)
    off = np.array([p[1] - by, -(p[0] - bx)]); off = off / (np.linalg.norm(off) + 1e-9) * 0.75
    spot_marker(ax, p[1] + off[0], -p[0] + off[1], s['n'], s=8)
ax.plot(start[1], -start[0], marker='*', color=INK, ms=9, mec='white', zorder=13)
ax.set_xlabel('map y (m)'); ax.set_ylabel('map −x (m)'); ax.set_aspect('equal'); ax.grid(False)
xl = ax.get_xlim(); yl = ax.get_ylim(); sx, sy = xl[0] + 0.6, yl[0] + 0.6
ax.plot([sx, sx + 2], [sy, sy], color=INK, lw=2); ax.text(sx + 1, sy + 0.25, '2 m', ha='center', fontsize=7)
gh = [Patch(fc=GROUPS[i][1], label=GROUPS[i][0]) for i in (0, 1, 2, 3, 4, 6, 7)]
mh = [Patch(fc='#e6e6e6', ec='#bbbbbb', label='Drivable area (Husky, 0.45 m clearance)'),
      Line2D([], [], marker='o', ls='', color=REACH, ms=4, label='Reachable candidate'),
      Line2D([], [], marker='x', ls='', color=NOREACH, ms=4, label='Not reachable'),
      Line2D([], [], marker='s', ls='', color=PATCH_C, mec=INK, ms=5, label='Selected swab spot'),
      Patch(fc=BASE_C, alpha=0.3, ec=BASE_C, label='Base footprint + heading'),
      Line2D([], [], color=ROUTE_C, lw=1.3, label='A* route'), Line2D([], [], marker='*', ls='', color=INK, ms=8, label='Mission start')]
l1 = ax.legend(handles=gh, title='Structure 0.08–1.6 m above floor', loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=7, title_fontsize=7.5)
l1._legend_box.align = 'left'; ax.add_artist(l1)
l2 = ax.legend(handles=mh, title='Plan', loc='lower left', bbox_to_anchor=(1.01, 0.0), frameon=False, fontsize=7, title_fontsize=7.5); l2._legend_box.align = 'left'
save(fig, 'fig3_mission_plan')

# ================================================================== Fig 4: analysis
fig = plt.figure(figsize=(7.16, 2.7)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 0.8], wspace=0.75)
# (a) height vs reachability
ax = fig.add_subplot(gs[0]); h = np.array([c['height_above_floor'] for c in cands]); r = np.array([c['reachable'] for c in cands])
bins = np.arange(0, 2.81, 0.1)
hr_, _ = np.histogram(h[r], bins); hn_, _ = np.histogram(h[~r], bins); bc = (bins[:-1] + bins[1:]) / 2
ax.barh(bc, hr_, height=0.09, color=REACH, label='Reachable'); ax.barh(bc, hn_, left=hr_, height=0.09, color=NOREACH, label='Not reachable')
ax.set_xlim(0, (hr_ + hn_).max() * 1.08)
shoulder = 0.163 + 0.412; ax.axhline(shoulder + CFG['arm_reach'], color=INK, lw=0.8, ls='--')
ax.text(ax.get_xlim()[1] * 0.98, shoulder + CFG['arm_reach'] + 0.03, f'UR5e reach limit {shoulder + CFG["arm_reach"]:.2f} m', ha='right', va='bottom', fontsize=6.0, color=INK2)
sh = [c['height_above_floor'] for c in cands if c['category'] == 'shackle_line']
ax.annotate(f'overhead shackles\n({len(sh)} cand., {sum(c["reachable"] for c in cands if c["category"] == "shackle_line")} reachable)',
            xy=(5, np.median(sh)), xytext=(ax.get_xlim()[1] * 0.45, 2.45), fontsize=6.3, color=INK2, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
ax.set_ylabel('Candidate height above floor (m)'); ax.set_xlabel('Candidates'); ax.set_ylim(0, 2.8)
ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.36), frameon=False, fontsize=6.3); ax.set_title('(a) Reach vs height', loc='left')
# (b) risk vs feasibility
ax = fig.add_subplot(gs[1]); RC = [c for c in ranked]
rr, ff = np.meshgrid(np.linspace(0.3, 1.0, 100), np.linspace(0.0, 0.8, 100))
cs = ax.contour(rr, ff, rr ** 2 * ff, levels=[0.05, 0.1, 0.2, 0.3, 0.4], colors='#bdbdbd', linewidths=0.6)
ax.clabel(cs, fmt=lambda v: f'U={v:.2f}', fontsize=5.5, inline=True)
for z in (3, 2, 1):
    cc = [c for c in RC if c['hygiene_zone'] == z]
    ax.scatter([c['risk'] for c in cc], [c['feasibility'] for c in cc], s=12, marker=ZONE_MARK[z], c=ZONE_SHADES[z], edgecolors='white', linewidths=0.4,
               label=f'Zone {z} ({len(cc)})', zorder=3)
for s in spots: spot_marker(ax, s['risk'], s['feasibility'], s['n'], s=7)
ax.set_xlim(0.3, 1.0); ax.set_ylim(0, 0.8); ax.set_xlabel('Risk (VLM prior + context)'); ax.set_ylabel('Feasibility (reach score)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=6.3, handletextpad=0.1, columnspacing=0.6); ax.set_title('(b) Risk-based selection', loc='left')
# (c) reachable per class group
ax = fig.add_subplot(gs[2]); rows = []
for i, gg in enumerate(GROUPS):
    cc = [c for c in cands if group_of(c['category']) == i]
    if cc: rows.append((gg[0], sum(c['reachable'] for c in cc), sum(not c['reachable'] for c in cc)))
rows.sort(key=lambda t: t[1] + t[2]); yy = np.arange(len(rows))
ax.barh(yy, [t[1] for t in rows], color=REACH, height=0.62, edgecolor='white', linewidth=0.6)
ax.barh(yy, [t[2] for t in rows], left=[t[1] for t in rows], color=NOREACH, height=0.62, edgecolor='white', linewidth=0.6)
for y_, t in zip(yy, rows): ax.text(t[1] + t[2] + 3, y_, f'{t[1]}/{t[1] + t[2]}', va='center', fontsize=6.3, color=INK2)
ax.set_yticks(yy); ax.set_yticklabels([t[0].replace(' & ', ' &\n', 1) if len(t[0]) > 18 else t[0] for t in rows], fontsize=6.0); ax.set_xlabel('Candidates (reachable / total)')
ax.set_xlim(0, max(t[1] + t[2] for t in rows) * 1.22); ax.set_title('(c) Reachability by class', loc='left')
save(fig, 'fig4_analysis')

# ================================================================== Fig 5: robot at each swab spot
frames = SC['frames']; ev = SC['events']; views = []
for i, s in enumerate(spots):
    k = next(e[0] for e in ev if e[1] == i and e[2].startswith('swabbing')) + 40; fr = frames[k]
    bx, by, yaw, bz = fr['b']; p = np.array(s['point'])
    near = keep & (np.hypot(P[:, 0] - bx, P[:, 1] - by) < 3.2) & (hfl < 2.3)
    fc = save_npz(f'near{i}', P[near], Crgb[near])
    fm = write_mesh(f'robot{i}', robot_mesh(fr) + patch_mesh(p, s['normal'], 0.10))
    d = np.array([bx - p[0], by - p[1]]); d = d / (np.linalg.norm(d) + 1e-9); sd = np.array([-d[1], d[0]])
    camp = np.array([bx + d[0] * 1.8 + sd[0] * 1.5, by + d[1] * 1.8 + sd[1] * 1.5, floor_z + 1.6])
    la = np.array([(bx + p[0]) / 2, (by + p[1]) / 2, max(floor_z + 0.45, (p[2] + floor_z + 0.5) / 2)])
    fv = camp - la; fv /= np.linalg.norm(fv)
    views.append(dict(name=f'f5_{i}', clouds=[fc], meshes=[fm], lookat=la.tolist(), front=fv.tolist(), up=[0, 0, 1], zoom=0.22))
R5 = render({'W': 1600, 'H': 1200, 'point_size': 4.0, 'shared_crop': False, 'pad': 10, 'views': views}, 'f5')
fig, axs = plt.subplots(2, 3, figsize=(7.16, 5.2), gridspec_kw=dict(wspace=0.06, hspace=0.3))
zname = {1: 'Zone 1 food contact', 2: 'Zone 2', 3: 'Zone 3'}
for i, s in enumerate(spots):
    ax = axs.flat[i]; im = R5[f'f5_{i}'][0]; hh, ww = im.shape[:2]; side = min(hh, ww)
    cy_, cx_ = hh // 2, ww // 2; ax.imshow(im[max(cy_ - side // 2, 0):cy_ + side // 2, max(cx_ - int(side * 0.65), 0):cx_ + int(side * 0.65)])
    ax.set_axis_off(); spot_marker(ax, 0.06, 0.92, s['n'], s=9); ax.texts[-1].set_transform(ax.transAxes)
    ax.set_title(textwrap.fill(s['label'], 34), fontsize=7.0, loc='left', pad=2, color=INK)
    ax.text(0, -0.03, f"{zname[s['zone']]} · risk {s['risk']:.2f} · feas. {s['feasibility']:.2f}\ncontact error {s['contact_err_mm']:.1f} mm",
            transform=ax.transAxes, fontsize=6.2, va='top', color=INK2)
ax = axs.flat[5]; ax.set_axis_off()
hs = [Patch(fc='#2a2a2a', label='Husky A200 base'), Patch(fc='#8c9eb3', label='UR5e arm (IK at contact)'), Patch(fc='white', ec=INK, label='Swab holder (0.15 m)'),
      Patch(fc=PATCH_C, label='10 x 10 cm patch + surface normal')]
ax.legend(handles=hs, loc='center left', frameon=False, fontsize=7)
ax.text(0.0, 0.12, 'Arm pose from the simulated mission\n(IK re-solved at the base pose reached,\nswab along the surface normal).', transform=ax.transAxes, fontsize=6.3, color=INK2)
save(fig, 'fig5_spot_closeups')

# ================================================================== Fig 6: VLM evidence
vis_ = load_json('som_visibility.json')['visibility']; cnt = {}
for sid, lst in vis_.items():
    for nid, *_ in lst: cnt[nid] = cnt.get(nid, 0) + 1
best = max(cnt, key=cnt.get)
withimg = [s for s in spots if s.get('img')][:3]
fig, axs = plt.subplots(2, 2, figsize=(7.16, 4.3), gridspec_kw=dict(wspace=0.03, hspace=0.16))
som = cv2.cvtColor(cv2.imread(os.path.join(OUT, 'som', f'{best}.jpg')), cv2.COLOR_BGR2RGB)
axs[0, 0].imshow(som); axs[0, 0].set_title(f'(a) Set-of-Marks prompt (frame {best}, {cnt[best]} segments)', loc='left', fontsize=7.5)
for ax, s, t in zip(axs.flat[1:], withimg, 'bcd'):
    im = cv2.cvtColor(cv2.imread(os.path.join(EXPORT, 'web_viewer', 'swab', s['img'])), cv2.COLOR_BGR2RGB)
    ax.imshow(im); ax.set_title(f"({t}) Spot {s['n']}: {s['label'][:38]}", loc='left', fontsize=7.5)
for ax in axs.flat: ax.set_axis_off()
save(fig, 'fig6_vlm_evidence')
print('figures in', FIG)

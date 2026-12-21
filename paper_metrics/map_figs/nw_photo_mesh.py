#!/usr/bin/env python3
"""North-west view of the 30 Nov map built from the 2D keyframe photos (as the July 3D photo tour, make_tour.py):
every keyframe's RGB image is turned into a small textured surface with its own depth (pixels joined into triangles where
the depth is continuous; flying pixels at depth edges and triangles seen nearly edge-on dropped, except floor triangles (all corners within 4 cm of the floor, edges < 12 cm); depth 0.45-3.5 m), placed with the tilt-corrected camera pose, and all of
them are rendered together from azimuth 135 / elevation 40 (same direction as the other maps).
Read-only inputs: export_2026-11-30_new/{latest_rgb, latest_depth, latest_calib, latest_camera_poses.txt, latest_poses.txt},
swab_new/data/grid.npz. Output: map_figs/nw_photo_mesh.{png,pdf} (+ _plain.png)."""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, math, glob, numpy as np, cv2, yaml, open3d as o3d
from scipy.spatial.transform import Rotation as Rot
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R0 = (REPO_ROOT + ''); E = f'{R0}/export_2026-11-30_new'; OUT = f'{R0}/paper_metrics/map_figs'
STRIDE, MAXD, MIND = int(os.environ.get('STRIDE', 2)), 3.5, 0.45
GZ = np.load(f'{R0}/swab_new/data/grid.npz'); FZ = float(GZ['floor_z']); res, x0, y0 = float(GZ['x0']) * 0 + float(GZ['res']), float(GZ['x0']), float(GZ['y0'])
seen = cv2.dilate((GZ['free'] | GZ['occupied']).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
cam = np.loadtxt(f'{E}/latest_camera_poses.txt', comments='#')
H0, W0 = 480, 640; vv, uu = np.mgrid[0:H0:STRIDE, 0:W0:STRIDE]; h, w = vv.shape
idx = np.arange(h * w).reshape(h, w); a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
Vs, Cs, Ts, off = [], [], [], 0
for row in cam:
    nid = int(row[8]); fr, fd = f'{E}/latest_rgb/{nid}.jpg', f'{E}/latest_depth/{nid}.png'
    if not (os.path.exists(fr) and os.path.exists(fd)): continue
    K = np.array(yaml.safe_load(open(f'{E}/latest_calib/{nid}.yaml').read().split('---', 1)[1])['camera_matrix']['data']).reshape(3, 3)
    D = cv2.imread(fd, -1).astype(np.float32) * 0.001; D[(D < MIND) | (D > MAXD) | (D > 60)] = 0
    z = D[::STRIDE, ::STRIDE]; img = cv2.imread(fr)[::STRIDE, ::STRIDE, ::-1]
    bad = np.zeros_like(z, bool)                                       # flying pixels at depth edges (as make_tour.py)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sh = np.roll(np.roll(z, dy, 0), dx, 1); e = (np.abs(z - sh) > 0.03 * z + 0.02 * STRIDE / 2) & (sh > 0); bad |= e | np.roll(np.roll(e, -dy, 0), -dx, 1)
    z = np.where(bad, 0, z); valid = z > 0
    Xc = np.stack([(uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z], -1).reshape(-1, 3)
    R = Rot.from_quat(row[4:8]).as_matrix(); Xw = Xc @ R.T + row[1:4]
    hh = Xw[:, 2] - FZ; gi = ((Xw[:, 1] - y0) / res).astype(int); gj = ((Xw[:, 0] - x0) / res).astype(int)
    ins = (gi >= 0) & (gi < seen.shape[0]) & (gj >= 0) & (gj < seen.shape[1]); inroom = np.zeros(len(Xw), bool); inroom[ins] = seen[gi[ins], gj[ins]]
    ok = valid.ravel() & inroom & (hh > -0.06) & (hh < 2.8)
    tri1 = np.c_[a, c, b]; tri2 = np.c_[b, c, d]; tri = np.r_[tri1, tri2]; tri = tri[ok[tri].all(1)]
    # drop stretched triangles: seen nearly edge-on (|cos| < 0.30 between face normal and viewing ray) or longer than 4 pixel footprints
    p0, p1, p2 = Xc[tri[:, 0]], Xc[tri[:, 1]], Xc[tri[:, 2]]; nrm = np.cross(p1 - p0, p2 - p0); ln = np.linalg.norm(nrm, axis=1) + 1e-12
    ray = (p0 + p1 + p2) / 3; cosv = np.abs((nrm * ray).sum(1)) / ln / np.linalg.norm(ray, axis=1)
    edge = np.max(np.stack([np.linalg.norm(p1 - p0, axis=1), np.linalg.norm(p2 - p1, axis=1), np.linalg.norm(p0 - p2, axis=1)]), 0)
    foot = ray[:, 2] * STRIDE / K[0, 0]; flo = (np.abs(hh[tri]) < 0.04).all(1) & (edge < 0.12)
    tri = tri[((cosv > 0.30) & (edge < 4 * foot * 1.5)) | flo]
    if not len(tri): continue
    used = np.unique(tri); remap = -np.ones(len(Xw), int); remap[used] = np.arange(len(used)) + off
    Vs.append(Xw[used]); Cs.append(img.reshape(-1, 3)[used] / 255.0); Ts.append(remap[tri]); off += len(used)
mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.vstack(Vs)), o3d.utility.Vector3iVector(np.vstack(Ts)))
mesh.vertex_colors = o3d.utility.Vector3dVector(np.vstack(Cs)); print('photo mesh:', len(Vs), 'keyframes,', len(mesh.vertices), 'vertices,', len(mesh.triangles), 'triangles')
T = np.loadtxt(f'{E}/latest_poses.txt', comments='#')[:, 1:3]
def tube(T, col, r=0.045):
    m = o3d.geometry.TriangleMesh()
    for p, q in zip(T[:-1], T[1:]):
        v = q - p; L = np.linalg.norm(v)
        if L < 1e-4 or L > 1.0: continue
        cy = o3d.geometry.TriangleMesh.create_cylinder(radius=r, height=L, resolution=8); zz = np.array([0, 0, 1.0]); dd = v / L
        ax = np.cross(zz, dd); s = np.linalg.norm(ax)
        Rm = np.eye(3) if s < 1e-6 else o3d.geometry.get_rotation_matrix_from_axis_angle(ax / s * np.arccos(np.clip(zz @ dd, -1, 1)))
        cy.rotate(Rm, center=[0, 0, 0]); cy.translate((p + q) / 2); m += cy
    m.paint_uniform_color(col); return m
def sphere(p, col, r=0.17):
    s = o3d.geometry.TriangleMesh.create_sphere(radius=r, resolution=20); s.translate(p); s.paint_uniform_color(col); return s
Tz = np.c_[T, np.full(len(T), FZ + 0.10)]
W, H = 3000, 2000; AZ, EL, ZOOM = 135, 40, 0.50
def render(geos, name):
    vis = o3d.visualization.Visualizer(); vis.create_window(width=W, height=H, visible=False)
    for g in geos: vis.add_geometry(g)
    ro = vis.get_render_option(); ro.background_color = np.array([1, 1, 1]); ro.light_on = False; ro.mesh_show_back_face = True
    P = np.asarray(mesh.vertices); lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0); ctr = (lo + hi) / 2
    a_, e_ = math.radians(AZ), math.radians(EL); vc = vis.get_view_control()
    vc.set_lookat(ctr); vc.set_front([math.cos(e_) * math.cos(a_), math.cos(e_) * math.sin(a_), math.sin(e_)]); vc.set_up([0, 0, 1]); vc.set_zoom(ZOOM)
    vis.poll_events(); vis.update_renderer(); im = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8); vis.destroy_window()
    return im
plain = render([mesh], 'plain'); full = render([mesh, tube(Tz, [0.84, 0.12, 0.12]), sphere(Tz[0], [0.12, 0.65, 0.2]), sphere(Tz[-1], [0.16, 0.31, 0.9])], 'full')
ys, xs = np.where(plain.min(axis=2) < 250); crop = (slice(max(0, ys.min() - 25), ys.max() + 25), slice(max(0, xs.min() - 25), xs.max() + 25))
cv2.imwrite(f'{OUT}/nw_photo_mesh_plain.png', plain[crop][:, :, ::-1]); img = full[crop]; hh_, ww_ = img.shape[:2]
fig = plt.figure(figsize=(ww_ / 250, hh_ / 250 + 0.6), dpi=250); ax = fig.add_axes([0, 0.45 / (hh_ / 250 + 0.6), 1, (hh_ / 250) / (hh_ / 250 + 0.6)]); ax.imshow(img); ax.axis('off')
fig.legend(handles=[Line2D([], [], color=(0.84, 0.12, 0.12), lw=4, label='joystick mapping drive (50.4 m)'), Line2D([], [], marker='o', ls='', color=(0.12, 0.65, 0.2), ms=11, label='start'),
                    Line2D([], [], marker='o', ls='', color=(0.16, 0.31, 0.9), ms=11, label='end')], loc='lower center', ncol=3, frameon=False, fontsize=11)
fig.savefig(f'{OUT}/nw_photo_mesh.png', dpi=250); fig.savefig(f'{OUT}/nw_photo_mesh.pdf'); print('ok')

#!/usr/bin/env python3
"""Single north-west view of the cleaned 30 Nov map, rendered with the panorama method (pano_new_map.py) instead of
open3d dots: perspective camera at azimuth 135 deg / elevation 40 deg (same direction as map 1), z-buffered point splats
sized by distance, a continuous floor (colour from the map's own floor points; free grid cells without floor points in
the median floor colour, only for gaps within ~10 cm of real floor), and small holes filled from neighbouring pixels. Points are not moved or recoloured.
Input: map_figs/clean_cloud.npz, swab_new/data/grid.npz, export_2026-11-30_new/latest_poses.txt.
Output: map_figs/<view>_pano_style.{png,pdf} (+ _plain.png without the drive); VIEW=nw (default, azimuth 135) | ne (45) | sw | se."""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, math, numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R0 = (REPO_ROOT + ''); OUT = f'{R0}/paper_metrics/map_figs'
Z = np.load(f'{OUT}/clean_cloud.npz'); P = Z['P'].astype(np.float64); C = Z['C'].copy()            # C is RGB
GZ = np.load(f'{R0}/swab_new/data/grid.npz'); FZ = float(GZ['floor_z']); gx0, gy0, gres = float(GZ['x0']), float(GZ['y0']), float(GZ['res'])
T = np.loadtxt(f'{R0}/export_2026-11-30_new/latest_poses.txt', comments='#')[:, 1:3]
# ---- floor raster (2.5 cm), as in pano_new_map.py
FR = 0.025; fl = (P[:, 2] - FZ) < 0.04; fi = ((P[fl, 1] - gy0) / FR).astype(int); fj = ((P[fl, 0] - gx0) / FR).astype(int)
FH_, FW_ = GZ['free'].shape[0] * 2, GZ['free'].shape[1] * 2; ok = (fi >= 0) & (fi < FH_) & (fj >= 0) & (fj < FW_)
acc = np.zeros((FH_, FW_, 3)); n = np.zeros((FH_, FW_)); np.add.at(acc, (fi[ok], fj[ok]), C[fl][ok]); np.add.at(n, (fi[ok], fj[ok]), 1)
has = n > 0; FCOL = np.zeros((FH_, FW_, 3), np.uint8); FCOL[has] = (acc[has] / n[has, None]).astype(np.uint8)
for _ in range(3):
    num = cv2.blur(FCOL.astype(np.float32) * has[..., None], (5, 5)); den = cv2.blur(has.astype(np.float32), (5, 5)); g = (~has) & (den > 0.15)
    FCOL[g] = (num[g] / den[g, None]).astype(np.uint8); has = has | g
freeup = cv2.resize(GZ['free'].astype(np.uint8), (FW_, FH_), interpolation=cv2.INTER_NEAREST) > 0
med = (np.clip(Z['fcol'] * 0.92 + 0.08, 0, 1) * 255).astype(np.uint8); near_real = cv2.dilate(has.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; gap = freeup & ~has & near_real
FCOL[gap] = med; FLOOR = has | gap      # fill only small gaps (< ~10 cm) next to real floor, no halo
# ---- camera: look at the map centre from azimuth 135, elevation 40 (as map 1)
VIEW = os.environ.get('VIEW', 'nw'); AZD = {'nw': 135, 'ne': 45, 'sw': 225, 'se': 315}[VIEW]
W, H = 3000, 2000; AZ, EL, FOV = math.radians(AZD), math.radians(40), math.radians(38)
lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0); ctr = (lo + hi) / 2
fwd_out = np.array([math.cos(EL) * math.cos(AZ), math.cos(EL) * math.sin(AZ), math.sin(EL)])          # from centre towards camera
fz = -fwd_out; rt = np.cross(fz, [0, 0, 1]); rt /= np.linalg.norm(rt); up = np.cross(rt, fz)
f = (W / 2) / math.tan(FOV / 2)
def project(X, cam):
    d = X - cam; zc = d @ fz; return f * (d @ rt) / zc + W / 2, -f * (d @ up) / zc + H / 2, zc
# distance so that the cloud fills ~94% of the width
for dist in np.arange(10, 80, 0.5):
    cam = ctr + fwd_out * dist; u, v, zc = project(P[::50], cam)
    if (np.percentile(u, 99.7) - np.percentile(u, 0.3)) < 0.94 * W and (np.percentile(v, 99.7) - np.percentile(v, 0.3)) < 0.94 * H: break
u, v, zc = project(P, cam); shift_u = W / 2 - (np.percentile(u, 0.3) + np.percentile(u, 99.7)) / 2; shift_v = H / 2 - (np.percentile(v, 0.3) + np.percentile(v, 99.7)) / 2
img = np.full((H, W, 3), 255, np.uint8); zbuf = np.full((H, W), np.inf); filled = np.zeros((H, W), bool)
# floor: intersect each pixel ray with the floor plane
vv, uu = np.mgrid[0:H, 0:W]; dx = (uu + 0.5 - W / 2 - shift_u) / f; dy = -(vv + 0.5 - H / 2 - shift_v) / f
ray = fz[None, None, :] + dx[..., None] * rt[None, None, :] + dy[..., None] * up[None, None, :]
t = (FZ - 0.005 - cam[2]) / ray[..., 2]; gx = cam[0] + t * ray[..., 0]; gy = cam[1] + t * ray[..., 1]
ii = ((gy - gy0) / FR).astype(int); jj = ((gx - gx0) / FR).astype(int); okk = (t > 0) & (ii >= 0) & (ii < FH_) & (jj >= 0) & (jj < FW_)
sel = np.zeros_like(okk); sel[okk] = FLOOR[ii[okk], jj[okk]]
img[sel] = FCOL[ii[sel], jj[sel]]; zbuf[sel] = t[sel]; filled[sel] = True
# points: far first, splat size from distance, z-buffer against floor and nearer points
u = np.round(u + shift_u).astype(int); v = np.round(v + shift_v).astype(int)
s = np.clip(np.ceil(f * 0.016 / zc), 1, 6).astype(int); o = np.argsort(-zc)
for k in range(1, 7):
    m = o[s[o] == k]
    for ddx in range(k):
        for ddy in range(k):
            uu_ = u[m] + ddx - k // 2; vv_ = v[m] + ddy - k // 2; inn = (uu_ >= 0) & (uu_ < W) & (vv_ >= 0) & (vv_ < H)
            uu_, vv_, zz, cc = uu_[inn], vv_[inn], zc[m][inn], C[m][inn]
            vis = zz < zbuf[vv_, uu_] + 0.02
            img[vv_[vis], uu_[vis]] = cc[vis]; zbuf[vv_[vis], uu_[vis]] = np.minimum(zbuf[vv_[vis], uu_[vis]], zz[vis]); filled[vv_[vis], uu_[vis]] = True
mf = filled.astype(np.float32); fimg = img.astype(np.float32) * mf[..., None]
for k in (3, 5, 9):
    num = cv2.blur(fimg, (k, k)); den = cv2.blur(mf, (k, k)); hole = (mf == 0) & (den > 0.35)
    fimg[hole] = num[hole] / den[hole, None]; mf[hole] = 1
img = fimg.clip(0, 255).astype(np.uint8); img[mf == 0] = 255
ys, xs = np.where(mf > 0); img = img[max(0, ys.min() - 25):ys.max() + 25, max(0, xs.min() - 25):xs.max() + 25]; oy, ox = max(0, ys.min() - 25), max(0, xs.min() - 25)
cv2.imwrite(f'{OUT}/{VIEW}_pano_style_plain.png', img[:, :, ::-1])
# drive overlay (drawn on top, anti-aliased)
Tz = np.c_[T, np.full(len(T), FZ + 0.06)]; tu, tv, _ = project(Tz, cam); pts = np.c_[tu + shift_u - ox, tv + shift_v - oy]
ov = img[:, :, ::-1].copy(); seg = [pts[0]]
for a, b in zip(pts[:-1], pts[1:]):
    if np.linalg.norm(b - a) > 60: continue
    cv2.line(ov, tuple(np.round(a * 8).astype(int)), tuple(np.round(b * 8).astype(int)), (30, 30, 215), 7, cv2.LINE_AA, 3)
for p, col in ((pts[0], (50, 165, 30)), (pts[-1], (230, 80, 40))):
    cv2.circle(ov, tuple(np.round(p * 8).astype(int)), 15 * 8, (255, 255, 255), -1, cv2.LINE_AA, 3); cv2.circle(ov, tuple(np.round(p * 8).astype(int)), 12 * 8, col, -1, cv2.LINE_AA, 3)
img2 = ov[:, :, ::-1]; hh, ww = img2.shape[:2]
fig = plt.figure(figsize=(ww / 250, hh / 250 + 0.6), dpi=250); ax = fig.add_axes([0, 0.45 / (hh / 250 + 0.6), 1, (hh / 250) / (hh / 250 + 0.6)]); ax.imshow(img2); ax.axis('off')
fig.legend(handles=[Line2D([], [], color=(0.84, 0.12, 0.12), lw=4, label='joystick mapping drive (50.4 m)'), Line2D([], [], marker='o', ls='', color=(0.12, 0.65, 0.2), ms=11, label='start'),
                    Line2D([], [], marker='o', ls='', color=(0.16, 0.31, 0.9), ms=11, label='end')], loc='lower center', ncol=3, frameon=False, fontsize=11)
fig.savefig(f'{OUT}/{VIEW}_pano_style.png', dpi=250); fig.savefig(f'{OUT}/{VIEW}_pano_style.pdf'); print('ok', img.shape, 'camera dist', dist)

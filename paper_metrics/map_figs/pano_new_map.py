#!/usr/bin/env python3
"""360-degree (equirectangular) views of the cleaned 30 Nov map, same method as export_2026-07-23_latest/pano.py:
the coloured point cloud is projected around a virtual camera at 1.0 m above the floor, far points first, near points
splatted larger, small holes filled from neighbouring pixels. The floor is drawn as a continuous surface first
(colour from the map's own floor points on a 2.5 cm raster; free grid cells without floor points in the median floor colour). Stops are spread evenly along the joystick mapping drive.
Input: map_figs/clean_cloud.npz (from clean_map_nw.py). Output: map_figs/panoramas/pano_<k>.jpg + panos.json"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, json, numpy as np, cv2
R0 = (REPO_ROOT + ''); OUT = f'{R0}/paper_metrics/map_figs/panoramas'; os.makedirs(OUT, exist_ok=True)
Z = np.load(f'{R0}/paper_metrics/map_figs/clean_cloud.npz'); P = Z['P'].astype(np.float64); C = Z['C'][:, ::-1].copy()
GZ = np.load(f'{R0}/swab_new/data/grid.npz'); FZ = float(GZ['floor_z']); gres, gx0, gy0 = float(GZ['res']), float(GZ['x0']), float(GZ['y0'])
# continuous floor: 2.5 cm colour raster from the map's own floor points; free grid cells with no floor point get the median floor colour
FR = 0.025; fl = (P[:, 2] - FZ) < 0.04; fi = ((P[fl, 1] - gy0) / FR).astype(int); fj = ((P[fl, 0] - gx0) / FR).astype(int)
FH_, FW_ = GZ['free'].shape[0] * 2, GZ['free'].shape[1] * 2; ok = (fi >= 0) & (fi < FH_) & (fj >= 0) & (fj < FW_)
acc = np.zeros((FH_, FW_, 3)); n = np.zeros((FH_, FW_)); np.add.at(acc, (fi[ok], fj[ok]), C[fl][ok]); np.add.at(n, (fi[ok], fj[ok]), 1)
has = n > 0; FCOL = np.zeros((FH_, FW_, 3), np.uint8); FCOL[has] = (acc[has] / n[has, None]).astype(np.uint8)
for _ in range(3):   # spread real floor colour into small gaps
    num = cv2.blur(FCOL.astype(np.float32) * has[..., None], (5, 5)); den = cv2.blur(has.astype(np.float32), (5, 5)); g = (~has) & (den > 0.15)
    FCOL[g] = (num[g] / den[g, None]).astype(np.uint8); has = has | g
freeup = cv2.resize(GZ['free'].astype(np.uint8), (FW_, FH_), interpolation=cv2.INTER_NEAREST) > 0
med = (np.clip(Z['fcol'] * 0.92 + 0.08, 0, 1) * 255)[::-1].astype(np.uint8); fill = freeup & ~has; FCOL[fill] = med; FLOOR = has | freeup
T = np.loadtxt(f'{R0}/export_2026-11-30_new/latest_poses.txt', comments='#')
W, H = 4096, 2048; BG = np.array([43, 38, 34], np.uint8)          # dark slate (BGR) where nothing was mapped
def render(cam, name, maxr=25.0):
    d = P - cam; r = np.linalg.norm(d, axis=1); m = (r > 0.25) & (r < maxr); d, r, c = d[m], r[m], C[m]
    az = np.arctan2(d[:, 1], d[:, 0]); el = np.arcsin(d[:, 2] / r)
    u = ((np.pi - az) / (2 * np.pi) * W).astype(int) % W; v = ((np.pi / 2 - el) / np.pi * H).astype(int).clip(0, H - 1)
    o = np.argsort(-r); u, v, c, r = u[o], v[o], c[o], r[o]
    img = np.zeros((H, W, 3), np.uint8); filled = np.zeros((H, W), bool)
    vv_, uu_ = np.mgrid[H // 2 + 1:H, 0:W]; el_ = np.pi / 2 - (vv_ + 0.5) / H * np.pi; az_ = np.pi - (uu_ + 0.5) / W * 2 * np.pi
    t_ = (FZ - cam[2]) / np.sin(el_); gx = cam[0] + t_ * np.cos(el_) * np.cos(az_); gy = cam[1] + t_ * np.cos(el_) * np.sin(az_)
    ii_ = ((gy - gy0) / FR).astype(int); jj_ = ((gx - gx0) / FR).astype(int); okk = (ii_ >= 0) & (ii_ < FH_) & (jj_ >= 0) & (jj_ < FW_) & (t_ < maxr)
    sel_ = np.zeros_like(okk); sel_[okk] = FLOOR[ii_[okk], jj_[okk]]
    img[vv_[sel_], uu_[sel_]] = FCOL[ii_[sel_], jj_[sel_]]; filled[vv_[sel_], uu_[sel_]] = True
    for s, rr in ((5, 1.2), (4, 2.5), (3, 5.0), (2, 9.0), (1, 1e9)):
        sel = r < rr
        for dx in range(s):
            for dy in range(s):
                uu = (u[sel] + dx) % W; vv = (v[sel] + dy).clip(0, H - 1); img[vv, uu] = c[sel]; filled[vv, uu] = True
    mf = filled.astype(np.float32); f = img.astype(np.float32) * mf[..., None]
    for k in (5, 9, 15):
        num = cv2.blur(f, (k, k)); den = cv2.blur(mf, (k, k)); hole = (mf == 0) & (den > 0.2)
        f[hole] = num[hole] / den[hole, None]; mf[hole] = 1
    img = f.clip(0, 255).astype(np.uint8); img[mf == 0] = BG
    cv2.imwrite(f'{OUT}/{name}', cv2.resize(img, (3072, 1536), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 86])
    return int(m.sum())
L = np.r_[0, np.cumsum(np.hypot(*np.diff(T[:, 1:3], axis=0).T))]; meta = []
for k, s in enumerate(np.linspace(0, L[-1], 7)[:-1]):
    i = int(np.searchsorted(L, s)); cam = np.r_[T[i, 1:3], FZ + 1.0]; n = render(cam, f'pano_{k + 1}.jpg')
    yaw = float(np.degrees(2 * np.arctan2(T[i, 6], T[i, 7])))
    meta.append(dict(file=f'pano_{k + 1}.jpg', x=round(float(cam[0]), 2), y=round(float(cam[1]), 2), along_drive_m=round(float(s), 1), robot_yaw_deg=round(yaw, 1), points=n))
    print(meta[-1])
json.dump(meta, open(f'{OUT}/panos.json', 'w'), indent=1)

#!/usr/bin/env python3
"""Paper-style figure of stop 6 (frame 277, 1 Dec): what the travel camera sees vs the 30 Nov map.
Same geometry and thresholds as map_change_day2.py (copied functions), evaluated densely on one frame with the stop-6
alignment from stops.json. Read-only inputs; output: out_day2/map_change/stop6_drum_v2.{png,pdf}"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, json, numpy as np, cv2, yaml
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
R0 = (REPO_ROOT + ''); MAPD = f'{R0}/swab_new/data'; FR = f'{R0}/swab_day2/2026-12-01/frames'
OUT = f'{R0}/paper_metrics/out_day2/map_change'
FB = -0.132; FLOOR_MAP = json.load(open(f'{MAPD}/segments.json'))['floor_z']
CAM_P = np.array([0.35, 0.145, FB + 0.853]); CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
NEW_M, MAX_R = 0.12, 3.0; ZB = FLOOR_MAP - FB
X = np.load(os.environ['MAPXYZ']).astype(float); SEG = np.load(f'{MAPD}/seg_ids.npy')
G = cv2.imread(f'{MAPD}/map.pgm', -1); GY = yaml.safe_load(open(f'{MAPD}/map.yaml')); GRES, GO = GY['resolution'], GY['origin']
ST = next(s for s in json.load(open(f'{OUT}/stops.json'))['stops'] if s['stop'] == 6)
DX, DY = ST['loc_offset_m']; DYW = np.radians(ST['loc_offset_yaw_deg'])


def grid_free(xy):
    c = ((xy[:, 0] - GO[0]) / GRES).astype(int); r = G.shape[0] - 1 - ((xy[:, 1] - GO[1]) / GRES).astype(int)
    ok = (c >= 1) & (c < G.shape[1] - 1) & (r >= 1) & (r < G.shape[0] - 1); f = np.zeros(len(xy), bool)
    rr, cc = r[ok], c[ok]; m = np.ones(ok.sum(), bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1): m &= G[rr + dr, cc + dc] >= 250
    f[ok] = m; return f


def b2m(Xb, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw); return np.stack([c * Xb[:, 0] - s * Xb[:, 1] + x, s * Xb[:, 0] + c * Xb[:, 1] + y, Xb[:, 2] + ZB], 1)


m = json.load(open(f'{FR}/f277.json')); K = np.array(m['K']).reshape(3, 3); bp = m['base_pose_map']
D = cv2.imread(f'{FR}/f277_depth.png', -1) * 0.001
im = cv2.imread(f'{FR}/f277_raw.jpg'); im = im if im is not None else cv2.imread(f'{FR}/f277.jpg')
x, y, yw = bp[0] + DX, bp[1] + DY, bp[2] + DYW
vv, uu = np.mgrid[0:480, 0:640]; z = D; k = (z > 0.3) & (z < MAX_R + 0.5)
Xb = np.stack([(uu[k] - K[0, 2]) * z[k] / K[0, 0], (vv[k] - K[1, 2]) * z[k] / K[1, 1], z[k]], 1) @ CAM_R.T + CAM_P
keep = Xb[:, 0] > 0.75; Xb, vk, uk = Xb[keep], vv[k][keep], uu[k][keep]
Xm = b2m(Xb, x, y, yw); h = Xb[:, 2] - FB
near = np.where((np.abs(X[:, 0] - x) < 6) & (np.abs(X[:, 1] - y) < 6))[0]; d = cKDTree(X[near]).query(Xm)[0]
inr = np.linalg.norm(Xb - CAM_P, axis=1) < MAX_R
new = (d > NEW_M) & (h > 0.10) & (h < 1.8) & grid_free(Xm[:, :2]) & inr
same = (d < 0.05) & inr
def mask(sel, close=7, open_=5, min_area=600):
    M = np.zeros((480, 640), np.uint8); M[vk[sel], uk[sel]] = 1
    M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8)); M = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((open_, open_), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(M); out = np.zeros_like(M)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area: out[lab == i] = 1
    return out.astype(bool)
MN = mask(new, 9, 5, 1500); MS = mask(same, 5, 3, 300) & ~MN
print('new px', MN.sum(), 'same px', MS.sum())
rgb = im[:, :, ::-1].astype(float) / 255; gray = rgb.mean(2, keepdims=True); base = 0.35 * rgb + 0.65 * gray
ov = base.copy(); C_SAME = np.array([0.10, 0.62, 0.47]); C_NEW = np.array([0.90, 0.16, 0.16])
ov[MS] = 0.78 * ov[MS] + 0.22 * C_SAME
ov[MN] = 0.45 * rgb[MN] + 0.55 * C_NEW
ov = (np.clip(ov, 0, 1) * 255).astype(np.uint8)
cnt, _ = cv2.findContours(MN.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
ov = np.ascontiguousarray(ov); cv2.drawContours(ov, cnt, -1, (255, 255, 255), 4); cv2.drawContours(ov, cnt, -1, (200, 20, 20), 2)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw=dict(wspace=0.04))
axs[0].imshow(rgb); axs[0].set_title('(a) 1 Dec, travel camera at stop 6', loc='left', fontsize=12.5, weight='bold')
axs[1].imshow(ov); axs[1].set_title('(b) Compared with the 30 Nov map', loc='left', fontsize=12.5, weight='bold')
if len(cnt):
    c = max(cnt, key=cv2.contourArea); bx, by, bw, bh = cv2.boundingRect(c)
    axs[1].annotate('Yardbird drum:\nnot in the 30 Nov map', xy=(bx + bw * 0.45, by + bh * 0.35), xytext=(bx + 15, by - 110), fontsize=11, weight='bold',
                    color='#b00000', arrowprops=dict(arrowstyle='-|>', color='#b00000', lw=2), bbox=dict(fc='white', ec='#b00000', boxstyle='round,pad=0.3'))
    axs[1].annotate('second drum:\nmatches the map', xy=(bx + bw + 45, by + 45), xytext=(bx + bw + 20, by - 150), fontsize=10.5, weight='bold',
                    color='#0b6e50', arrowprops=dict(arrowstyle='-|>', color='#0b6e50', lw=2), bbox=dict(fc='white', ec='#0b6e50', boxstyle='round,pad=0.3'))
for ax in axs: ax.axis('off')
fig.legend(handles=[Patch(fc=C_SAME, alpha=.8, label='surface matches the 30 Nov map (within 5 cm)'),
                    Patch(fc=C_NEW, label='new: surface where the 30 Nov map had free floor')], loc='lower center', ncol=2, frameon=False, fontsize=10.5)
fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.08)
fig.savefig(f'{OUT}/stop6_drum_v2.png', dpi=200, bbox_inches='tight'); fig.savefig(f'{OUT}/stop6_drum_v2.pdf', bbox_inches='tight'); print('ok')

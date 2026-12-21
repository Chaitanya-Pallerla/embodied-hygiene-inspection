#!/usr/bin/env python3
"""Depth-confirmed close-up views of candidate swab points (photo review). Usage: spot_views.py <cid> [<cid> ...] -> output/spot_views_<cids>.jpg"""
import sys, json, numpy as np, cv2, yaml
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, __file__.rsplit('/', 1)[0]); from swab_common import EXPORT, DATA, OUT
cam = np.loadtxt(EXPORT + '/latest_camera_poses.txt', comments='#')
K = np.array(yaml.safe_load(open(f'{EXPORT}/latest_calib/{int(cam[0, 8])}.yaml').read().split('---', 1)[1])['camera_matrix']['data']).reshape(3, 3)
C = {c['cid']: c for c in json.load(open(DATA + '/candidates.json'))['candidates']}
rows = []
for cid in map(int, sys.argv[1:]):
    p = np.array(C[cid]['point']); hits = []
    for row in cam:
        pc = (p - row[1:4]) @ R.from_quat(row[4:8]).as_matrix()
        if pc[2] < 0.4: continue
        u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
        if not (60 < u < 580 and 60 < v < 380): continue
        d = cv2.imread(f'{EXPORT}/latest_depth/{int(row[8])}.png', -1)[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4].astype(float) * 0.001; d = d[d > 0]
        if len(d) and abs(np.median(d) - pc[2]) < max(0.08, 0.03 * pc[2]): hits.append((pc[2], int(row[8]), int(u), int(v)))
    hits.sort(); ims = []
    for z, n, u, v in hits[:3]:
        im = cv2.imread(f'{EXPORT}/latest_rgb/{n}.jpg'); r = max(6, int(K[0, 0] * 0.05 / z))
        cv2.rectangle(im, (u - r, v - r), (u + r, v + r), (0, 255, 255), 2); cv2.circle(im, (u, v), 3, (0, 0, 255), -1)
        cv2.putText(im, f'cand {cid}  kf {n}  {z:.1f} m', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2); ims.append(cv2.resize(im, (400, 300)))
    while len(ims) < 3: ims.append(np.zeros((300, 400, 3), np.uint8))
    rows.append(np.hstack(ims)); print(cid, C[cid]['label'], f'{len(hits)} depth-confirmed views')
out = f"{OUT}/spot_views_{'_'.join(sys.argv[1:])}.jpg"; cv2.imwrite(out, np.vstack(rows)); print(out)

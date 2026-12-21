#!/usr/bin/env python3
"""Stage 3: Set-of-Marks rendering. Projects every 3D segment into RGB keyframes (occlusion-checked
against the frame's own depth image), paints it in its segment colour and writes its numeric id.
These annotated images are what the VLM (Claude) looks at to name each segment.

Output: output/som/<node>.jpg, data/som_visibility.json  {segment_id: [[node, visible_px, u, v], ...]}
"""
import os, json, numpy as np, cv2, yaml
from scipy.spatial.transform import Rotation as R
from swab_common import *

segs = load_json('segments.json')['segments']
P, _ = read_ply_xyzrgb(os.path.join(DATA, 'proc_cloud.ply'))
seg = np.load(os.path.join(DATA, 'seg_ids.npy'))
cam = np.loadtxt(os.path.join(EXPORT, 'latest_camera_poses.txt'), comments='#')
K = np.array(yaml.safe_load(open(os.path.join(EXPORT, 'latest_calib', '%d.yaml' % int(cam[0, 8]))).read()
                            .split('---', 1)[1])['camera_matrix']['data']).reshape(3, 3)
os.makedirs(os.path.join(OUT, 'som'), exist_ok=True)
rng = np.random.default_rng(3); pal = (rng.random((len(segs), 3)) * 200 + 55).astype(np.uint8)  # same palette as stage 2

# keyframes: every ~1.2 m along the route
key = []; last = None
for row in cam:
    if last is None or np.linalg.norm(row[1:3] - last) > 1.2: key.append(row); last = row[1:3]
print('keyframes', len(key))

vis = {}
for row in key:
    nid = int(row[8]); Rw = R.from_quat(row[4:8]).as_matrix(); t = row[1:4]
    Pc = (P - t) @ Rw                      # world -> optical camera frame
    z = Pc[:, 2]; ok = (z > 0.2) & (z < 7) & (seg >= 0)
    u = np.round(K[0, 0] * Pc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Pc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
    ok &= (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    depth = cv2.imread(os.path.join(EXPORT, 'latest_depth', '%d.png' % nid), -1).astype(np.float32) * 0.001
    idx = np.where(ok)[0]
    d = depth[v[idx], u[idx]]
    idx = idx[(d > 0) & (np.abs(d - z[idx]) < 0.06 + 0.02 * z[idx])]       # visible, not occluded
    rgb = cv2.imread(os.path.join(EXPORT, 'latest_rgb', '%d.jpg' % nid))
    over = rgb.copy(); mask = np.zeros((480, 640), np.int32) - 1
    order = idx[np.argsort(-z[idx])]                                       # far first, near overwrites
    for i in order:
        s = seg[i]
        if segs[s]['kind'] == 'floor': continue
        r = max(2, int(6 / z[i]))
        cv2.circle(over, (u[i], v[i]), r, tuple(int(c) for c in pal[s][::-1]), -1); cv2.circle(mask, (u[i], v[i]), r, int(s), -1)
    out = cv2.addWeighted(over, 0.5, rgb, 0.5, 0)
    ids, cnt = np.unique(mask[mask >= 0], return_counts=True)
    for s, c in zip(ids, cnt):
        if c < 250: continue
        ys, xs = np.nonzero(mask == s); cx, cy = int(np.median(xs)), int(np.median(ys))
        vis.setdefault(int(s), []).append([nid, int(c), cx, cy])
        txt = str(s); (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (cx - 2, cy - th - 3), (cx + tw + 2, cy + 3), (0, 0, 0), -1)
        cv2.putText(out, txt, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, 'node %d' % nid, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imwrite(os.path.join(OUT, 'som', '%d.jpg' % nid), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
for s in vis: vis[s].sort(key=lambda r: -r[1])
save_json({'keyframes': [int(r[8]) for r in key], 'visibility': vis}, 'som_visibility.json')
print('segments visible in at least one keyframe:', len(vis), 'of', len(segs))

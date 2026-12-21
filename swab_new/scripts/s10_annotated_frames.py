#!/usr/bin/env python3
"""Stage 10: detection-style annotation of the RGB keyframes with the VLM (Claude) labels.

Every labelled 3D segment is projected into each keyframe, kept only where the frame's own depth image confirms it
is visible (no occluded points), turned into an instance mask, and drawn as: translucent class-coloured mask +
outline + bounding box + tag "class · Zone n · risk r". Selected swab patches in view are drawn as numbered
yellow squares. Outputs (new files only):
  output/annotated_frames/<node>.jpg      annotated keyframe (1280 x 960)
  data/frame_detections.json              per frame: [{segment, category, label, zone, risk, bbox_xywh (640x480 px), mask_px}]
  output/paper_figures/fig7_annotated_frames.{png,pdf}
"""
import os, sys, json, numpy as np, cv2, yaml
from scipy.spatial.transform import Rotation as R
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swab_common import *
from fig_style import GROUPS, group_of, hex2rgb

SKIP = {'floor', 'unknown', 'merged_structure', 'overhead_structure', 'wall'}   # context classes: not boxed
UP = 2                                                                           # draw at 2x for crisp text
OUTD = os.path.join(OUT, 'annotated_frames'); os.makedirs(OUTD, exist_ok=True)
labels = {l['id']: l for l in load_json('vlm_labels.json')['labels']}
P, _ = read_ply_xyzrgb(os.path.join(DATA, 'proc_cloud.ply')); seg = np.load(os.path.join(DATA, 'seg_ids.npy'))
cam = np.loadtxt(os.path.join(EXPORT, 'latest_camera_poses.txt'), comments='#')
K = np.array(yaml.safe_load(open(os.path.join(EXPORT, 'latest_calib', '%d.yaml' % int(cam[0, 8]))).read()
                            .split('---', 1)[1])['camera_matrix']['data']).reshape(3, 3)
keyframes = load_json('som_visibility.json')['keyframes']
rows = {int(r[8]): r for r in cam}
plan = load_json('swab_plan.json')['plan']; order = load_json('vla_decision.json')['execution_order']
spots = [(order.index(c['cid']) + 1, np.array(c['point']), np.array(c['normal'])) for c in plan]
GC = [tuple(int(v * 255) for v in hex2rgb(gg[1]))[::-1] for gg in GROUPS]       # BGR


def tag_text(l):
    return f"{l['category'].replace('_', ' ')} | Z{l['hygiene_zone']} | {l['risk_prior']:.2f}"


def ink_for(bgr):
    b, g, r = bgr; return (20, 20, 20) if 0.299 * r + 0.587 * g + 0.114 * b > 140 else (255, 255, 255)


dets = {}; stats = []
for nid in keyframes:
    row = rows[nid]; Rw = R.from_quat(row[4:8]).as_matrix(); t = row[1:4]
    Pc = (P - t) @ Rw; z = Pc[:, 2]; ok = (z > 0.2) & (z < 6.5) & (seg >= 0)
    u = np.round(K[0, 0] * Pc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Pc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
    ok &= (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    depth = cv2.imread(os.path.join(EXPORT, 'latest_depth', '%d.png' % nid), -1).astype(np.float32) * 0.001
    idx = np.where(ok)[0]; d = depth[v[idx], u[idx]]
    idx = idx[(d > 0) & (np.abs(d - z[idx]) < 0.06 + 0.02 * z[idx])]
    # instance id map: far first, near overwrites; splat radius ~ voxel footprint
    inst = np.full((480, 640), -1, np.int32)
    for i in idx[np.argsort(-z[idx])]:
        cv2.circle(inst, (u[i], v[i]), max(2, int(9 / z[i])), int(seg[i]), -1)
    rgb = cv2.imread(os.path.join(EXPORT, 'latest_rgb', '%d.jpg' % nid))
    big = cv2.resize(rgb, (640 * UP, 480 * UP), interpolation=cv2.INTER_CUBIC); over = big.copy()
    items = []
    for s in np.unique(inst[inst >= 0]):
        l = labels.get(int(s))
        if l is None or l['category'] in SKIP: continue
        m = (inst == s).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n_, cc, st, _ = cv2.connectedComponentsWithStats(m)
        if n_ <= 1: continue
        keepc = [k for k in range(1, n_) if st[k, cv2.CC_STAT_AREA] >= 120]
        m = np.isin(cc, keepc).astype(np.uint8)
        area = int(m.sum())
        if area < 450: continue
        x, y, w, h = cv2.boundingRect(m)
        items.append((area, int(s), l, m, (x, y, w, h)))
    items.sort(key=lambda r: -r[0])
    taken = []
    for area, s, l, m, (x, y, w, h) in items:                      # masks: big first so small ones stay visible
        col = GC[group_of(l['category'])]; mb = cv2.resize(m, (640 * UP, 480 * UP), interpolation=cv2.INTER_NEAREST).astype(bool)
        over[mb] = (0.5 * over[mb] + 0.5 * np.array(col)).astype(np.uint8)
        cnts, _ = cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(over, cnts, -1, col, 2, cv2.LINE_AA)
    for area, s, l, m, (x, y, w, h) in items:                      # boxes + tags on top
        col = GC[group_of(l['category'])]; X, Y, Wb, Hb = x * UP, y * UP, w * UP, h * UP
        cv2.rectangle(over, (X, Y), (X + Wb, Y + Hb), (255, 255, 255), 4); cv2.rectangle(over, (X, Y), (X + Wb, Y + Hb), col, 2)
        txt = tag_text(l); fs = 0.62; (tw, th), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        tx, ty = min(X, 640 * UP - tw - 8), Y - 6
        if ty - th - 6 < 0: ty = Y + th + 10
        for _ in range(12):                                         # nudge down until the tag does not overlap
            r_ = (tx, ty - th - 6, tx + tw + 8, ty + 4)
            if not any(not (r_[2] < q[0] or r_[0] > q[2] or r_[3] < q[1] or r_[1] > q[3]) for q in taken): break
            ty += th + 10
        taken.append((tx, ty - th - 6, tx + tw + 8, ty + 4))
        cv2.rectangle(over, (tx, ty - th - 6), (tx + tw + 8, ty + 4), col, -1)
        cv2.putText(over, txt, (tx + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, ink_for(col), 2, cv2.LINE_AA)
        dets.setdefault(str(nid), []).append({'segment': s, 'category': l['category'], 'label': l['label'], 'zone': l['hygiene_zone'],
                                              'risk': l['risk_prior'], 'bbox_xywh': [x, y, w, h], 'mask_px': area})
    # selected swab patches visible in this frame (depth-checked)
    for n, p, nrm in spots:
        pc = (p - t) @ Rw
        if pc[2] < 0.3: continue
        pu, pv = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
        if not (0 <= pu < 640 and 0 <= pv < 480): continue
        dd = depth[int(pv), int(pu)]
        if dd == 0 or abs(dd - pc[2]) > 0.15: continue
        r = max(6, int(K[0, 0] * 0.05 / pc[2])) * UP; c = (int(pu * UP), int(pv * UP))
        cv2.rectangle(over, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), (0, 0, 0), 5); cv2.rectangle(over, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), (0, 196, 255), 3)
        cv2.circle(over, (c[0] + r + 16, c[1] - r - 16), 15, (255, 255, 255), -1); cv2.circle(over, (c[0] + r + 16, c[1] - r - 16), 15, (0, 0, 0), 2)
        cv2.putText(over, str(n), (c[0] + r + 9, c[1] - r - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(over, f'keyframe {nid}', (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(over, f'keyframe {nid}', (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUTD, f'{nid}.jpg'), over, [cv2.IMWRITE_JPEG_QUALITY, 92])
    stats.append((nid, len(items), len({group_of(it[2]['category']) for it in items})))
save_json({'image_size': [640, 480], 'source': 'VLM labels (claude-session-vlm) projected from 3D segments, depth-checked',
           'frames': dets}, 'frame_detections.json')
print('annotated', len(stats), 'frames;', sum(s[1] for s in stats), 'object instances')

# ------------------------------------------------------------------ paper figure: 6 most informative frames
chosen = []; seen_area = []
for nid, n, ng in sorted(stats, key=lambda s: -(s[2] * 3 + s[1])):
    if n < 3: continue
    pose = rows[nid][1:3]
    if any(np.linalg.norm(pose - q) < 2.5 for q in seen_area): continue          # spread over the plant
    chosen.append(nid); seen_area.append(pose)
    if len(chosen) == 6: break
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'savefig.dpi': 300, 'pdf.fonttype': 42})
fig, axs = plt.subplots(2, 3, figsize=(7.16, 3.95), gridspec_kw=dict(wspace=0.02, hspace=0.03))
for ax, nid, t in zip(axs.flat, chosen, 'abcdef'):
    ax.imshow(cv2.cvtColor(cv2.imread(os.path.join(OUTD, f'{nid}.jpg')), cv2.COLOR_BGR2RGB)); ax.set_axis_off()
    ax.text(0.01, 0.99, f'({t})', transform=ax.transAxes, va='top', fontsize=8, fontweight='bold', color='white',
            bbox=dict(fc='black', ec='none', pad=1.5, alpha=0.75))
for ax in list(axs.flat)[len(chosen):]: ax.set_axis_off()
hs = [Patch(fc=GROUPS[i][1], label=GROUPS[i][0]) for i in range(5)] + [Patch(fc='#ffc400', ec='black', label='Selected swab patch (order no.)')]
fig.subplots_adjust(left=0, right=1, top=1, bottom=0.12)
lax = fig.add_axes([0.0, 0.0, 1.0, 0.11]); lax.set_axis_off()
lax.legend(handles=hs, loc='center', ncol=3, frameon=False, fontsize=6.5, handlelength=1.0, columnspacing=1.2)
# caption for the paper (tag format, how masks are made) lives in README_figures.md, not in the image
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, 'paper_figures', f'fig7_annotated_frames.{ext}'), bbox_inches='tight', pad_inches=0.03, facecolor='white')
print('fig7 frames', chosen)

# ------------------------------------------------------------------ copy to the web viewer (new folder swab/frames/)
import shutil
WEBF = os.path.join(EXPORT, 'web_viewer', 'swab', 'frames'); os.makedirs(WEBF, exist_ok=True)
for nid, n, _ in stats: shutil.copy(os.path.join(OUTD, f'{nid}.jpg'), os.path.join(WEBF, f'{nid}.jpg'))
json.dump([{'node': nid, 'objects': n} for nid, n, _ in stats if n > 0], open(os.path.join(WEBF, 'index.json'), 'w'))
print('web gallery:', WEBF)

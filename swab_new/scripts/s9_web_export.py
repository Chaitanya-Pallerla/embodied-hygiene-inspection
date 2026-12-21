#!/usr/bin/env python3
"""Stage 9: export the swab-planning scene for the web viewer (no ROS needed).

Writes ONLY into ../export_2026-07-23_latest/web_viewer/swab/ (a new folder):
  sem.bin     semantic cloud: n x (uint16 xyz quantised, uint8 group id, uint16 segment id)
  scene.json  groups, segments, candidates, plan, A* paths, mission timeline (base pose + arm link
              positions at 10 Hz, replaying the same motion sequence as s7_rviz_sim_node.py)
  img/        the candidate photos used to justify each selected spot
The mission replay re-uses the RViz node's logic (stow -> drive A* -> pre-approach 10 cm off -> approach along the
normal -> 5-pass 10x10 cm raster -> retract), so the web playback and RViz show the same motion.
"""
import os, sys, math, shutil, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swab_common import *
from s6_decision_engine_paths import astar_path
from fig_style import GROUPS, group_of

WEB = os.path.join(EXPORT, 'web_viewer', 'swab'); os.makedirs(os.path.join(WEB, 'img'), exist_ok=True)
HZ = 10.0

labels = {l['id']: l for l in load_json('vlm_labels.json')['labels']}
segs = load_json('segments.json')['segments']
cands = load_json('candidates.json')['candidates']
plan = {c['cid']: c for c in load_json('swab_plan.json')['plan']}
dec = load_json('vla_decision.json')
order = dec['execution_order']
g = np.load(os.path.join(DATA, 'grid.npz'))
GH, gx0, gy0, gres = g['ground'], float(g['gx0']), float(g['gy0']), float(g['gres'])


def ground_z(x, y):
    i = int(np.clip((x - gx0) / gres, 0, GH.shape[1] - 1)); j = int(np.clip((y - gy0) / gres, 0, GH.shape[0] - 1))
    return float(GH[j, i])


# ------------------------------------------------------------------ semantic cloud
P, _ = read_ply_xyzrgb(os.path.join(DATA, 'proc_cloud.ply')); seg = np.load(os.path.join(DATA, 'seg_ids.npy'))
keep = np.arange(0, len(P), 2); P, seg = P[keep], seg[keep]
gid = np.full(len(P), len(GROUPS) - 1, np.uint8)               # last group = unlabelled
for sid, l in labels.items():
    gid[seg == sid] = group_of(l['category'])
lo = P.min(0); sc = (P.max(0) - lo) / 65535.0
qp = np.round((P - lo) / sc).astype('<u2')
sid16 = np.where(seg < 0, 65535, seg).astype('<u2')
with open(os.path.join(WEB, 'sem.bin'), 'wb') as f:
    f.write(qp.tobytes()); f.write(gid.tobytes()); f.write(sid16.tobytes())

# ------------------------------------------------------------------ mission replay (same sequence as s7)
A = ArmModel()
state = {'q': np.array(CFG['home'], float), 'base': list(load_json('swab_plan.json')['start']) + [0.0]}
frames, events, trails = [], [], []
cur_spot = [-1]; phase = ['start']


def base_T():
    x, y, yaw = state['base']; return pose_from_xy_yaw(x, y, yaw, ground_z(x, y) + 0.163)


def snap(contact=False):
    x, y, yaw = state['base']; F = A.fk_all(state['q'])
    pts = [F[0][:3, 3]] + [M[:3, 3] for M in F[1:]]
    pts = [[round(float(v), 4) for v in p] for p in pts]
    tipw = (base_T() @ F[-1])[:3, 3]
    if contact: trails[-1].append([round(float(v), 4) for v in tipw])
    frames.append({'b': [round(x, 3), round(y, 3), round(yaw, 4), round(ground_z(x, y) + 0.163, 3)], 'a': pts,
                   's': cur_spot[0], 'p': phase[0], 'tr': len(trails[-1]) if trails else 0})


def move_joints(qg, vmax=0.8, record=False):
    q0 = state['q'].copy(); d = (np.array(qg) - q0 + np.pi) % (2 * np.pi) - np.pi
    T = max(np.max(np.abs(d)) / vmax, 0.3); n = int(T * HZ)
    for i in range(1, n + 1):
        s = i / n; s = 3 * s * s - 2 * s ** 3; state['q'] = q0 + d * s; snap(record)


def drive(path, yaw_goal, v=0.5, w=0.8):
    for p in [np.array(p) for p in path[1:]]:
        while True:
            x, y, yaw = state['base']; d = p - np.array([x, y]); dist = np.linalg.norm(d)
            if dist < 0.03: break
            th = math.atan2(d[1], d[0]); e = (th - yaw + np.pi) % (2 * np.pi) - np.pi
            yaw += np.clip(e, -w / HZ, w / HZ)
            if abs(e) < 0.6: x += min(v / HZ, dist) * math.cos(th); y += min(v / HZ, dist) * math.sin(th)
            state['base'] = [x, y, yaw]; snap()
    while True:
        e = (yaw_goal - state['base'][2] + np.pi) % (2 * np.pi) - np.pi
        if abs(e) < 0.01: break
        state['base'][2] += np.clip(e, -w / HZ, w / HZ); snap()


def ik_local(p, n, seed):
    r = A.ik(np.linalg.inv(base_T()) @ tool_goal_from_surface(p, n), [seed, CFG['home']], iters=80)
    return None if r is None else r[0]


notes = dec.get('per_spot_notes', {}); zov = dec.get('zone_override', {})
spots = []
trails.append([])
for k in range(int(2 * HZ)): snap()
for i, cid in enumerate(order):
    c = plan[cid]; cur_spot[0] = i
    phase[0] = 'stow'; events.append([len(frames), i, 'stow arm']); move_joints(CFG['home'])
    path = astar_path(state['base'][:2], c['base'][:2]) or [state['base'][:2], c['base'][:2]]
    phase[0] = 'drive'; events.append([len(frames), i, 'driving to base pose (A* on drivable grid)']); drive(path, c['base'][2])
    p, n = np.array(c['point']), np.array(c['normal'])
    qc = ik_local(p, n, np.array(c['q']));  qc = np.array(c['q']) if qc is None else qc
    qp = ik_local(p + n * 0.10, n, qc);    qp = qc if qp is None else qp
    phase[0] = 'pre'; events.append([len(frames), i, 'pre-approach: swab 10 cm off the surface']); move_joints(qp)
    phase[0] = 'approach'; events.append([len(frames), i, 'approach along the surface normal']); move_joints(qc, 0.25, True)
    err = float(np.linalg.norm((base_T() @ A.fk(state['q']))[:3, 3] - p))
    u = np.cross(n, [0, 0, 1.0]); u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-3 else np.array([1.0, 0, 0]); v = np.cross(n, u)
    phase[0] = 'swab'; events.append([len(frames), i, 'swabbing 10 x 10 cm raster (5 passes)']); seed = qc
    for kk, sv in enumerate(np.linspace(-0.05, 0.05, 5)):
        for su in ((-0.05, 0.05) if kk % 2 == 0 else (0.05, -0.05)):
            q = ik_local(p + su * u + sv * v, n, seed)
            if q is not None: move_joints(q, 0.3, True); seed = q
    phase[0] = 'retract'; events.append([len(frames), i, 'retract and log sample']); move_joints(qp, 0.4, True)
    trails.append([])
    img = None
    if c.get('image') and os.path.exists(os.path.join(ROOT, c['image'])):
        img = f'img/{cid}.jpg'; shutil.copy(os.path.join(ROOT, c['image']), os.path.join(WEB, img))
    spots.append({'n': i + 1, 'cid': cid, 'label': c['label'], 'category': c['category'], 'zone': int(zov.get(str(cid), c['hygiene_zone'])),
                  'zone_engine': c['hygiene_zone'], 'risk': c['risk'], 'feasibility': c['feasibility'], 'utility': c['utility'],
                  'manipulability': c['manipulability'], 'clearance_m': c['clearance_m'], 'corners': c['raster_corners_ok'],
                  'point': c['point'], 'normal': c['normal'], 'base': c['base'], 'path': path, 'img': img,
                  'contact_err_mm': round(err * 1000, 2), 'vla_note': notes.get(str(cid), ''), 'justification': c['justification'],
                  'risk_modifiers': c['risk_modifiers'], 'travel_m': c['travel_m']})
phase[0] = 'done'; cur_spot[0] = -1; events.append([len(frames), -1, 'mission complete: %d swabs' % len(order)])
move_joints(CFG['home'])
for k in range(int(2 * HZ)): snap()

# ------------------------------------------------------------------ drivable-area overlay (RGBA PNG, row 0 = min y)
import cv2
ov = np.zeros(g['traversable'].shape + (4,), np.uint8)
ov[g['traversable']] = (235, 235, 235, 85)         # BGRA: drivable for the Husky base (neutral, so it never
                                                    # competes with the segment colours; obstacles are shown by the points)
cv2.imwrite(os.path.join(WEB, 'grid.png'), ov)

# ------------------------------------------------------------------ scene.json
cats = {}
for l in labels.values(): cats.setdefault(l['category'], 0); cats[l['category']] += 1
scene = {
    'lo': lo.tolist(), 'sc': sc.tolist(), 'n': int(len(P)), 'floor_z': float(g['floor_z']), 'hz': HZ,
    'grid': {'x0': float(g['x0']), 'y0': float(g['y0']), 'res': float(g['res']), 'w': int(g['traversable'].shape[1]), 'h': int(g['traversable'].shape[0])},
    'groups': [{'name': gname, 'light': cl, 'dark': cd, 'cats': cs} for gname, cl, cd, cs in GROUPS],
    'segments': {int(s['id']): {'label': labels[s['id']]['label'], 'cat': labels[s['id']]['category'], 'zone': labels[s['id']]['hygiene_zone'],
                                'risk': labels[s['id']]['risk_prior'], 'src': labels[s['id']].get('source', '')} for s in segs},
    'candidates': [{'cid': c['cid'], 'p': [round(v, 3) for v in c['point']], 'r': bool(c['reachable']), 'risk': c['risk_prior'],
                    'z': c['hygiene_zone'], 'label': c['label'], 'h': round(c['height_above_floor'], 2),
                    'why': c.get('fail_reason', '')} for c in cands],
    'spots': spots, 'events': events, 'frames': frames, 'trails': [t for t in trails if t],
    'decision': {k: dec[k] for k in ('justification', 'abort_conditions', 'action_plan', 'rejected') if k in dec},
    'stats': {'segments': len(segs), 'vlm_labelled': sum(1 for l in labels.values() if l.get('source') == 'claude-session-vlm'),
              'candidates': len(cands), 'reachable': sum(c['reachable'] for c in cands)},
}
with open(os.path.join(WEB, 'scene.json'), 'w') as f: json.dump(scene, f, separators=(',', ':'))
print('points', len(P), 'frames', len(frames), f'({len(frames) / HZ:.0f} s)', 'contact err mm', [s['contact_err_mm'] for s in spots])
print('written to', WEB, sorted(os.listdir(WEB)))

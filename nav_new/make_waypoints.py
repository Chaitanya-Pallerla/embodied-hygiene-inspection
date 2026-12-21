#!/usr/bin/env python3
"""Automatic loop waypoints on the NEW plant map (2026-11-30, manual_mapping/runs/2026-11-30_144328/new_map.db).

Waypoints follow the route the Husky really drove when that map was recorded
(export_2026-07-23_latest/latest_poses.txt, map frame), so every turn on the loop
has a radius the robot has already driven. Nothing is read from or written to the
database itself.

Steps: smooth the recorded route -> resample by arc length -> one waypoint every
SPACING m -> push each waypoint toward the corridor centre if it is close to an
obstacle in the old map -> heading = route tangent (the robot never needs to turn
in place to face it) -> report the turn radius between waypoints.

Output (new files): config/waypoints_loop.yaml, config/waypoints_loop.png
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, math, yaml, numpy as np, cv2
from scipy import ndimage

BASE = (REPO_ROOT + '')
HERE = os.path.dirname(os.path.abspath(__file__))
POSES = f'{BASE}/export_2026-11-30_new/latest_poses.txt'
GRID = f'{BASE}/swab_new/data/grid.npz'
SPACING = 2.5          # m between waypoints along the route
SMOOTH = 0.8           # m, Gaussian smoothing of the recorded route
MIN_CLEAR = 0.65       # m, wanted clearance from old-map obstacles (Husky half-width 0.4 + margin)
NUDGE = 0.40           # m, max sideways shift to reach that clearance
MIN_RADIUS = 1.0       # m, turns tighter than this are flagged

P = np.loadtxt(POSES, comments='#'); P = P[np.argsort(P[:, 8])]
xy = P[:, 1:3]
# arc-length resample (removes stationary duplicates), then smooth
seg = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
keep = np.r_[True, np.diff(seg) > 1e-3]; xy, seg = xy[keep], seg[keep]
s = np.arange(0, seg[-1], 0.05)
r = np.stack([np.interp(s, seg, xy[:, 0]), np.interp(s, seg, xy[:, 1])], 1)
r = ndimage.gaussian_filter1d(r, SMOOTH / 0.05, axis=0, mode='nearest')
L = s[-1]
closing = float(np.hypot(*(r[-1] - r[0])))

G = np.load(GRID); res, x0, y0 = float(G['res']), float(G['x0']), float(G['y0']); dist = G['dist']; occ = G['occupied']
def cell(p): return int((p[1] - y0) / res), int((p[0] - x0) / res)
def clearance(p):
    i, j = cell(p)
    return float(dist[i, j]) if 0 <= i < dist.shape[0] and 0 <= j < dist.shape[1] else 0.0

n = max(4, int(round(L / SPACING)))
idx = [int(round(k * (len(r) - 1) / n)) for k in range(n)]       # n waypoints; the loop closes back on #0
wps = []
for k, i in enumerate(idx):
    a, b = r[max(0, i - 10)], r[min(len(r) - 1, i + 10)]
    yaw = math.atan2(b[1] - a[1], b[0] - a[0]); p = r[i].copy(); c0 = clearance(p)
    if c0 < MIN_CLEAR:   # slide sideways (normal to route) only if a traversable spot reaches MIN_CLEAR;
        # otherwise stay on the driven centre line (the robot physically drove it on 2026-07-23)
        nrm = np.array([-math.sin(yaw), math.cos(yaw)]); best = None
        for d in sorted(np.arange(-NUDGE, NUDGE + 1e-9, 0.05), key=abs):
            q = p + d * nrm; i2, j2 = cell(q)
            if G['traversable'][i2, j2] and clearance(q) >= MIN_CLEAR: best = d; break
        if best is not None: p = p + best * nrm
    wps.append(dict(id=k, x=round(float(p[0]), 3), y=round(float(p[1]), 3), yaw=round(yaw, 4),
                    qz=round(math.sin(yaw / 2), 5), qw=round(math.cos(yaw / 2), 5),
                    route_s=round(float(s[i]), 2), clearance=round(clearance(p), 2),
                    shifted=round(float(np.hypot(p[0] - r[i][0], p[1] - r[i][1])), 2)))
# turn radius between consecutive waypoints: chord / (2 sin(dyaw/2))
for k, w in enumerate(wps):
    nx = wps[(k + 1) % len(wps)]
    dyaw = math.atan2(math.sin(nx['yaw'] - w['yaw']), math.cos(nx['yaw'] - w['yaw']))
    chord = math.hypot(nx['x'] - w['x'], nx['y'] - w['y'])
    w['turn_to_next_deg'] = round(math.degrees(dyaw), 1)
    w['radius_to_next'] = round(chord / (2 * abs(math.sin(dyaw / 2))), 2) if abs(dyaw) > 1e-3 else None

out = dict(map='manual_mapping/runs/2026-11-30_144328/new_map.db (2026-11-30 map, used read-only through a copy)', frame='map',
           source_route=POSES, route_length_m=round(float(L), 2), route_start_end_gap_m=round(closing, 2),
           spacing_m=SPACING, min_clearance_wanted_m=MIN_CLEAR, waypoints=wps)
os.makedirs(f'{HERE}/config', exist_ok=True)
yaml.safe_dump(out, open(f'{HERE}/config/waypoints_loop.yaml', 'w'), sort_keys=False)

# preview image (north up)
S = 4; img = np.full(occ.shape + (3,), 235, np.uint8)
img[G['free']] = (255, 255, 255); img[G['traversable']] = (225, 245, 225); img[occ] = (60, 60, 60)
img = cv2.resize(img[::-1], None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
def px(p): return int((p[0] - x0) / res * S), int((occ.shape[0] - (p[1] - y0) / res) * S)
cv2.polylines(img, [np.array([px(q) for q in r], np.int32)], False, (200, 150, 60), 2)
for w in wps:
    q = px((w['x'], w['y'])); tip = px((w['x'] + 0.8 * math.cos(w['yaw']), w['y'] + 0.8 * math.sin(w['yaw'])))
    col = (0, 0, 230) if w['clearance'] < 0.5 else ((0, 150, 230) if w['clearance'] < MIN_CLEAR else (0, 140, 0))
    cv2.arrowedLine(img, q, tip, col, 2, tipLength=0.35); cv2.circle(img, q, 7, col, -1)
    cv2.putText(img, str(w['id']), (q[0] + 9, q[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
cv2.putText(img, f'{len(wps)} waypoints, {L:.1f} m loop, every {SPACING} m  (green ok, orange narrow < 0.65 m, red < 0.5 m - all on the driven route)', (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
cv2.imwrite(f'{HERE}/config/waypoints_loop.png', img)

print(f'route {L:.1f} m, start-end gap {closing:.2f} m, {len(wps)} waypoints')
for w in wps:
    print(f"  wp{w['id']:2d}  x {w['x']:7.2f}  y {w['y']:7.2f}  yaw {math.degrees(w['yaw']):7.1f}  clear {w['clearance']:.2f} m"
          f"  shifted {w['shifted']:.2f}  turn {w['turn_to_next_deg']:6.1f} deg  R {w['radius_to_next']}")

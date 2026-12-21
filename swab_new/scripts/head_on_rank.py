#!/usr/bin/env python3
"""Re-rank swab candidates for a CAMERA-VERIFIED touch (2026-11-30, after spot 3).

A candidate counts only if there is a base pose where ALL hold:
  1. the robot faces the target and the target is inside the head-camera image, not behind the arm's tool holder
     (bottom-right occluder) - so the VLA can correct drift and the VLM can see the contact;
  2. IK reaches it comfortably (manipulability >= 0.2);
  3. arm >= 5 cm from mapped structure, robot self-collision rules (front/sides only, chassis, cabinet, mast);
  4. no overhang: the base footprint and 0.45 m in front of the bumper are free in the nav map (table tops count);
Ranked by risk^2 x feasibility x proximity to the robot. Output: data/head_on_ranking.json
Usage: head_on_rank.py <robot_x> <robot_y>
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import sys, math, json, numpy as np, cv2
from scipy import ndimage
rx, ry = float(sys.argv[1]), float(sys.argv[2])
sys.argv = ['x']
exec(open(__file__.replace('head_on_rank.py', 'route_base_poses.py')).read().split("for sp in F['spots']:")[0])
NAV = REPO_ROOT + '/nav_new/config/'
y_ = open(NAV + 'nav_map.yaml').read(); NM = cv2.imread(NAV + 'nav_map.pgm', 0)[::-1]
mx, my = [float(v) for v in y_.split('origin: [')[1].split(']')[0].split(',')[:2]]
OCC = NM == 0; DST = ndimage.distance_transform_edt(~OCC) * 0.05


def occ_at(x, y):
    i, j = int((y - my) / 0.05), int((x - mx) / 0.05)
    return True if not (0 <= i < OCC.shape[0] and 0 <= j < OCC.shape[1]) else bool(OCC[i, j])


def park_ok(bx, by, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    for ax in np.arange(-0.55, 0.50 + 0.45 + 1e-6, 0.05):          # body + 0.45 m in front of the bumper
        for ay in np.arange(-0.39, 0.391, 0.05):
            if occ_at(bx + ax * c - ay * s, by + ax * s + ay * c): return False
    return True


def visible(uv):   # inside the image and not behind the tool holder (bottom-right occluder seen in the live images)
    u, v = uv
    return not (v > 370 and u > 300)


C = [c for c in json.load(open(DATA + '/candidates.json'))['candidates'] if c['reachable']]
ex = json.load(open(DATA + '/excluded_candidates.json'))['excluded']
lab = {l['id']: l for l in json.load(open(DATA + '/vlm_labels.json'))['labels']}
C = [c for c in C if str(c['cid']) not in ex and c['normal'][2] > -0.1 and c['category'] not in ('cart', 'tote', 'waste_container', 'container_stack')]  # movable things excluded
print('candidates to test:', len(C))
out = []
for c in C:
    tgt = np.array(c['point']); n = np.array(c['normal']); h = c['height_above_floor']; G = tool_goal_from_surface(tgt, n); best = None
    for rr in np.arange(0.7, 1.31, 0.05):
        for th in np.radians(np.arange(0, 360, 10)):
            bx, by = tgt[0] - rr * math.cos(th), tgt[1] - rr * math.sin(th)
            if DST[int((by - my) / 0.05), int((bx - mx) / 0.05)] < 0.40: continue
            for dyaw in np.radians([-15, -5, 5, 15]):
                yaw = th + dyaw
                if not park_ok(bx, by, yaw): continue
                Tb = pose_from_xy_yaw(bx, by, yaw, S.ground_z(bx, by) + S.BASE_LINK_ABOVE_FLOOR)
                tb = (np.linalg.inv(Tb) @ np.r_[tgt, 1])[:3]
                uv = in_view(np.array([tb[0], tb[1], FLOOR_BL + h]), margin=40)
                if uv is None or not visible(uv): continue
                r = A.ik(np.linalg.inv(Tb) @ G, S.SEEDS, iters=60)
                if r is None or r[1] < 0.2: continue
                ok, cl = S.arm_collision_free(r[0], Tb, tgt)
                if not ok or cl < 0.05 or not body_ok(r[0], Tb, tb): continue
                sc = r[1] * min(1, cl / 0.15)
                if best is None or sc > best['score']:
                    best = dict(base=[round(bx, 3), round(by, 3), round(float(yaw), 4)], pixel=[int(uv[0]), int(uv[1])], manip=round(r[1], 3), clear=round(float(cl), 3),
                                score=round(float(sc), 3), q=np.round(r[0], 4).tolist(), target_bl=np.round(tb, 3).tolist(), dist_target=round(float(rr), 2))
        if best and best['score'] > 0.3: break
    if best:
        risk = lab.get(c['segment'], {}).get('risk_prior', 0.3); d = math.hypot(best['base'][0] - rx, best['base'][1] - ry)
        out.append(dict(cid=c['cid'], label=c['label'], category=c['category'], zone=c.get('hygiene_zone', lab.get(c['segment'], {}).get('zone')), risk=risk,
                        height=round(h, 2), travel_m=round(d, 2), utility=round(risk ** 2 * best['score'] * math.exp(-d / 8.0), 4), pose=best))
out.sort(key=lambda o: -o['utility'])
json.dump(dict(robot=[rx, ry], n_tested=len(C), n_ok=len(out), ranking=out), open(DATA + '/head_on_ranking.json', 'w'), indent=1)
print('camera-verifiable candidates:', len(out))
for o in out[:12]:
    p = o['pose']
    print(f"cand {o['cid']:4d} Z{o['zone']} risk {o['risk']:.2f} h {o['height']:.2f} | {o['label'][:42]:42s} | base ({p['base'][0]:.2f},{p['base'][1]:.2f}) hdg {math.degrees(p['base'][2]):6.1f} | "
          f"px {p['pixel']} manip {p['manip']} clear {p['clear']} | travel {o['travel_m']} m | util {o['utility']}")

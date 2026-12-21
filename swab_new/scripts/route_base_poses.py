#!/usr/bin/env python3
"""Route-constrained base poses for the chosen swab spots (no in-place rotation rule).

For each spot, search poses ON the driven route (export latest_poses, smoothed), heading = route tangent,
with small lateral offsets (+-0.15 m), and keep those where the swab tip reaches the target with IK and
the arm is collision-free (same checks as stage 5). The robot can reach such a pose just by following the
route forward, so it never has to turn on the spot. Output: data/route_base_poses.json
"""
import sys, math, json, numpy as np
from scipy import ndimage
sys.argv = ['x']
import s5_reachability as S
from swab_common import tool_goal_from_surface, pose_from_xy_yaw, CFG, EXPORT, DATA
S.init(); A = S.A
F = json.load(open(DATA + '/final_4_spots.json'))
P = np.loadtxt(EXPORT + '/latest_poses.txt', comments='#')[:, 1:3]
seg = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; s = np.arange(0, seg[-1], 0.05)
R = ndimage.gaussian_filter1d(np.stack([np.interp(s, seg, P[:, 0]), np.interp(s, seg, P[:, 1])], 1), 6, axis=0, mode='nearest')
H = np.arctan2(np.gradient(R[:, 1]), np.gradient(R[:, 0]))
sh = A.joints[0][0][:3, 3]; out = []
FLOOR_BL = -0.132        # floor in base_link (URDF base_footprint)
# head camera, CORRECTED extrinsic (floor fit 2026-11-30: 0.853 m above floor, pitch 5.16 deg down, roll -0.64 deg)
from scipy.spatial.transform import Rotation as Rot
import yaml
CAM_P = np.array([0.35, 0.145, FLOOR_BL + 0.853])
CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
_cam = np.loadtxt(EXPORT + '/latest_camera_poses.txt', comments='#')
KC = np.array(yaml.safe_load(open(f'{EXPORT}/latest_calib/{int(_cam[0, 8])}.yaml').read().split('---', 1)[1])['camera_matrix']['data']).reshape(3, 3)


def in_view(p_bl, margin=60):
    c = CAM_R.T @ (p_bl - CAM_P)
    if c[2] < 0.5: return None
    u, v = KC[0, 0] * c[0] / c[2] + KC[0, 2], KC[1, 1] * c[1] / c[2] + KC[1, 2]
    return (u, v) if (margin < u < 640 - margin and margin < v < 480 - 40) else None


def body_ok(q, Tb, tgt_bl):
    """Robot self-collision (missing from stage 5): target >= 12 cm outside the Husky footprint, and no arm/swab
    point inside the chassis (floor..0.30 m), the UR cabinet (rear half, up to 0.85 m) or the camera mast."""
    if abs(tgt_bl[0]) < 0.62 and abs(tgt_bl[1]) < 0.46: return False
    if tgt_bl[0] < 0.05: return False        # operator rule: work only in FRONT and at the SIDES, never behind
    F = A.fk_all(q); pts = [M[:3, 3] for M in F]
    tip = F[-1] @ np.array([0, 0, CFG['swab_tool_length'], 1.0]); pts.append(tip[:3])
    dense = []
    for a, b in zip(pts[1:-1], pts[2:]):                  # skip the mount segment
        for t in np.linspace(0, 1, 8): dense.append(a + t * (b - a))
    for p in dense:
        x, y, z = p
        if x < -0.10: return False                                              # no arm/swab point behind the robot
        if abs(x) < 0.55 and abs(y) < 0.39 and z < 0.30: return False            # chassis + 5 cm
        if -0.55 < x < 0.10 and abs(y) < 0.35 and z < 0.85: return False         # UR control cabinet (rear)
        if np.hypot(x - 0.35, y - 0.145) < 0.10 and z < 1.0: return False        # camera mast
    return True

for sp in F['spots']:
    tgt = np.array(sp['point']); n = np.array(sp['normal']); G = tool_goal_from_surface(tgt, n)
    near = np.where(np.hypot(R[:, 0] - tgt[0], R[:, 1] - tgt[1]) < 1.6)[0]
    best = []
    for k in near[::2]:
        for lat in (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3):
            bx = R[k, 0] - lat * math.sin(H[k]); by = R[k, 1] + lat * math.cos(H[k])
            Tb = pose_from_xy_yaw(bx, by, H[k], S.ground_z(bx, by) + S.BASE_LINK_ABOVE_FLOOR)
            if np.linalg.norm(tgt + n * CFG['swab_tool_length'] - (Tb @ np.r_[sh, 1])[:3]) > CFG['arm_reach'] - 0.03: continue
            r = A.ik(np.linalg.inv(Tb) @ G, S.SEEDS, iters=60)
            if r is None: continue
            ok, clear = S.arm_collision_free(r[0], Tb, tgt)
            tgt_bl = (np.linalg.inv(Tb) @ np.r_[tgt, 1])[:3]
            h = sp['height_above_floor']; uv = in_view(np.array([tgt_bl[0], tgt_bl[1], FLOOR_BL + h]))   # floor-relative height
            if ok and uv is not None and body_ok(r[0], Tb, tgt_bl): best.append(dict(route_s=round(float(s[k]), 2), lateral=lat, base=[round(bx, 3), round(by, 3), round(float(H[k]), 4)],
                                    q=np.round(r[0], 4).tolist(), manipulability=round(r[1], 3), clearance=round(float(clear), 3), pixel=[int(uv[0]), int(uv[1])]))
    best.sort(key=lambda b: (abs(b['lateral']), -b['manipulability'] * min(1, b['clearance'] / 0.15)))
    out.append(dict(order=sp['order'], cid=sp['cid'], label=sp['label'], n_options=len(best), options=best[:5]))
    b = best[0] if best else None
    print(f"spot {sp['order']} cand {sp['cid']:3d}: {len(best):3d} route poses" + (f" | best at route s={b['route_s']} m, base ({b['base'][0]:.2f},{b['base'][1]:.2f}) heading {math.degrees(b['base'][2]):.0f} deg, lateral {b['lateral']}, manip {b['manipulability']}, clear {b['clearance']}" if b else " | NONE"))
json.dump(dict(route_length=round(float(s[-1]), 2), spots=out), open(DATA + '/route_base_poses.json', 'w'), indent=1)

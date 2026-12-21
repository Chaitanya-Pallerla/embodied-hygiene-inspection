#!/usr/bin/env python3
"""Swab spots chosen by Claude in travel-pose frames (2026-12-01).

  spot_tools.py pick F U V "label" [top|side|auto]   frame F, pixel (U,V) -> 3D point + surface normal (live depth plane fit)
                                                     -> map coordinates; new spot id 1001, 1002, ... in <day>/spots.json
  spot_tools.py target ID [TILT]                     at the spot: map point -> base_link with the CURRENT pose; writes
                                                     nav_new/runs/latest/touch_<ID>/look.json (live=True) for arm_touch.py plan
                                                     TILT (deg, up-facing surfaces only): swab tilted toward the robot
  spot_tools.py list
Camera pose = calibrated travel-pose extrinsic (same numbers as arm_touch.py: 0.853 m above the floor, pitch 5.16 deg).
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, json, time, math, numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot

DAY = (REPO_ROOT + '/swab_day2/' + time.strftime('%Y-%m-%d')); FR = f'{DAY}/frames'; SP = f'{DAY}/spots.json'
FLOOR_BL = -0.132
CAM_P = np.array([0.35, 0.145, FLOOR_BL + 0.853])
CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()


def load(): return json.load(open(SP)) if os.path.exists(SP) else {}


def save(S): json.dump(S, open(SP, 'w'), indent=1)


def deproject(u, v, D, K):
    z = D[v, u] * 0.001; return CAM_P + CAM_R @ np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])


cmd = sys.argv[1]
if cmd == 'pick':
    F, U, V, label = int(sys.argv[2]), int(float(sys.argv[3])), int(float(sys.argv[4])), sys.argv[5]; kind = sys.argv[6] if len(sys.argv) > 6 else 'auto'
    b = f'{FR}/f{F:03d}'; meta = json.load(open(b + '.json')); K = np.array(meta['K']).reshape(3, 3)
    if 'cam_R' in meta: Rc, Pc = np.array(meta['cam_R']), np.array(meta['cam_P'])          # arm not in travel pose: FK camera pose stored with the frame
    elif meta['in_travel_pose']: Rc, Pc = CAM_R, CAM_P
    else: raise SystemExit('frame was not taken in the travel pose and has no FK camera pose')
    D = cv2.imread(b + '_depth.png', -1)
    w = D[V - 3:V + 4, U - 3:U + 4].astype(float); w = w[w > 0]
    if not len(w): raise SystemExit('no depth at that pixel')
    z = float(np.median(w)) * 0.001; p = Pc + Rc @ np.array([(U - K[0, 2]) * z / K[0, 0], (V - K[1, 2]) * z / K[1, 1], z])
    # local plane fit: pixels whose 3D point lies within 4 cm of p
    r = max(6, int(K[0, 0] * 0.04 / z)); vv, uu = np.mgrid[max(0, V - r):min(480, V + r + 1), max(0, U - r):min(640, U + r + 1)]
    dd = D[vv, uu].astype(float) * 0.001; ok = dd > 0
    P = (Pc[:, None] + Rc @ np.vstack([(uu[ok] - K[0, 2]) * dd[ok] / K[0, 0], (vv[ok] - K[1, 2]) * dd[ok] / K[1, 1], dd[ok]])).T
    P = P[np.linalg.norm(P - p, axis=1) < 0.04]
    n = np.linalg.svd(P - P.mean(0))[2][2] if len(P) > 20 else np.array([0, 0, 1.0])
    if n @ (Pc - p) < 0: n = -n                                               # face the camera
    if kind == 'top' or (kind == 'auto' and abs(n[2]) > 0.8): n = np.array([0, 0, 1.0]); kind = 'top'
    elif kind == 'side' or kind == 'auto':
        n = np.array([n[0], n[1], 0.0]); kind = 'side'
        if len(P) < 40 or np.linalg.norm(n) < 0.3:                               # thin object (leg) / poor fit: face the camera horizontally
            n = np.array([Pc[0] - p[0], Pc[1] - p[1], 0.0])
        n /= np.linalg.norm(n)
    x, y, yaw = meta['base_pose_map']; c, s = math.cos(yaw), math.sin(yaw)
    pm = [x + c * p[0] - s * p[1], y + s * p[0] + c * p[1]]; nm = [c * n[0] - s * n[1], s * n[0] + c * n[1], n[2]]
    S = load(); sid = str(max([int(k) for k in S] + [1000]) + 1)
    S[sid] = dict(id=int(sid), label=label, frame=F, pixel=[U, V], depth_m=round(z, 3), surface=kind, point_bl_at_frame=np.round(p, 4).tolist(),
                  height_above_floor=round(float(p[2] - FLOOR_BL), 3), normal_bl_at_frame=np.round(n, 3).tolist(),
                  point_map_xy=np.round(pm, 3).tolist(), normal_map=np.round(nm, 3).tolist(), base_pose_at_frame=meta['base_pose_map'],
                  plane_points=int(len(P)), camera_pose_source=meta.get('camera_pose_source', 'travel-pose calibration'), picked_t=time.time())
    save(S)
    im = cv2.imread(b + '_raw.jpg'); cv2.circle(im, (U, V), 14, (0, 220, 255), 3); cv2.circle(im, (U, V), 3, (0, 0, 255), -1)
    cv2.putText(im, f'spot {sid}: {label}', (8, 24), 0, 0.6, (0, 255, 255), 2); cv2.imwrite(f'{DAY}/spot_{sid}_pick.jpg', im)
    print(json.dumps(S[sid]))

elif cmd == 'target':
    import rospy, tf2_ros
    sid = sys.argv[2]; tilt = float(sys.argv[3]) if len(sys.argv) > 3 else None; sp = load()[sid]
    rospy.init_node('spot_target', anonymous=True); tfb = tf2_ros.Buffer(); tf2_ros.TransformListener(tfb); rospy.sleep(1.0)
    t = tfb.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(2)).transform; q = t.rotation
    x, y = t.translation.x, t.translation.y; yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)); c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = sp['point_map_xy'][0] - x, sp['point_map_xy'][1] - y
    tb = np.array([dx * c + dy * s, -dx * s + dy * c, FLOOR_BL + sp['height_above_floor']]); nm = sp['normal_map']
    nb = np.array([nm[0] * c + nm[1] * s, -nm[0] * s + nm[1] * c, nm[2]])
    if sp['surface'] == 'top' and tilt:
        tl = math.radians(tilt); dr = -tb[:2] / np.linalg.norm(tb[:2]); nb = np.array([dr[0] * math.sin(tl), dr[1] * math.sin(tl), math.cos(tl)])
    nb = nb / np.linalg.norm(nb)
    RUN = os.path.realpath((REPO_ROOT + '/nav_new/runs/latest')); OUT = f'{RUN}/touch_{sid}'; os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f'{OUT}/vla.json'): os.rename(f'{OUT}/vla.json', f'{OUT}/vla.json.old_{int(time.time())}')
    json.dump(dict(live=True, base_pose=[x, y, yaw], planned_target_bl=tb.tolist(), normal_bl=nb.tolist(), tilt_deg=tilt, source='swab_day2 spot ' + sid,
                   label=sp['label']), open(f'{OUT}/look.json', 'w'), indent=1)
    print('target_bl', np.round(tb, 3).tolist(), 'normal_bl', np.round(nb, 3).tolist(), 'range', round(float(np.hypot(*tb[:2])), 2), 'm ->', OUT)

elif cmd == 'list':
    for k, v in load().items(): print(k, v['label'], 'frame', v['frame'], v['surface'], 'map', v['point_map_xy'], 'h', v['height_above_floor'])

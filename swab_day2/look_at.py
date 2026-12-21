#!/usr/bin/env python3
"""Point the wrist camera at a 3D spot (e.g. INSIDE a drum) from a stand-off, 2026-12-01.

  look_at.py plan X Y H ELEV D [frames]   X,Y base_link (m), H height above floor (m) of the spot to look at;
                                          ELEV = viewing elevation (deg, 90 = straight down); D = swab-tip stand-off (m)
  look_at.py run  X Y H ELEV D [frames]   move there (slow), then save a frame with the FK camera pose; the arm STAYS
The camera looks along the swab (the swab tip projects near the image centre), so the tool is posed as if it were about to
touch the spot from distance D along the viewing direction. Path: joint interpolation from the current pose, checked against
the robot body / floor / behind rules and depth from the live view + remembered frames (self-filtered, border excluded).
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, json, time, math, numpy as np, cv2, yaml, rospy, actionlib, tf2_ros
from sensor_msgs.msg import JointState, Image, CompressedImage, CameraInfo
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from trajectory_msgs.msg import JointTrajectoryPoint
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import cKDTree
ROOT = (REPO_ROOT + ''); sys.path.insert(0, f'{ROOT}/swab_new/scripts')
_a = sys.argv; sys.argv = ['x']
from swab_common import ArmModel, CFG, tool_goal_from_surface
import s5_reachability as S5
sys.argv = _a
A = ArmModel(); JN = CFG['joint_names']; FB = -0.132; CLEAR = 0.06; VMAX = 0.25
DAY = f'{ROOT}/swab_day2/' + time.strftime('%Y-%m-%d'); FR = f'{DAY}/frames'
CAM_P = np.array([0.35, 0.145, FB + 0.853]); CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
QT = np.array(yaml.safe_load(open(f'{ROOT}/husky_arm/poses/travel_pose.yaml'))['positions_rad']); TC = np.eye(4); TC[:3, :3] = CAM_R; TC[:3, 3] = CAM_P
CO = np.linalg.inv(A.fk_all(QT)[6]) @ TC
cmd = sys.argv[1]; X, Y, H, EL, D = map(float, sys.argv[2:7]); frames = sys.argv[7].split(',') if len(sys.argv) > 7 else []
rospy.init_node('look_at', anonymous=True)


def qnow():
    m = rospy.wait_for_message('/ur/joint_states', JointState, 3); d = dict(zip(m.name, m.position)); return np.array([d[n] for n in JN])


def pts(q):
    F = A.fk_all(np.array(q)); p = [M[:3, 3] for M in F]
    return np.array([a + t * (b - a) for a, b in zip(p[1:-1], p[2:]) for t in np.linspace(0, 1, 10)] + [(F[6] @ CO)[:3, 3]])


def cloud(D_, K, R, P, q):
    D_ = D_[::2, ::2].astype(float) * 0.001; vv, uu = np.mgrid[0:480:2, 0:640:2]; mm = (D_ > 0.15) & (D_ < 3.0) & (vv >= 8) & (vv < 472) & (uu >= 8) & (uu < 632); z = D_[mm]
    Q = np.stack([(uu[mm] - K[0, 2]) * z / K[0, 0], (vv[mm] - K[1, 2]) * z / K[1, 1], z], 1) @ R.T + P
    return Q[cKDTree(pts(q)).query(Q)[0] > 0.08]


q0 = qnow(); K = np.array(rospy.wait_for_message('/camera/color/camera_info', CameraInfo, 5).K).reshape(3, 3)
dm = rospy.wait_for_message('/camera/aligned_depth_to_color/image_raw', Image, 5); T0 = A.fk_all(q0)[6] @ CO
C = [cloud(np.frombuffer(dm.data, np.uint16).reshape(480, 640), K, T0[:3, :3], T0[:3, 3], q0)]
for f in frames:
    m = json.load(open(f'{FR}/{f}.json')); d = dict(zip(m['joint_names'], m['q'])); qf = np.array([d[n] for n in JN])
    R, P = (np.array(m['cam_R']), np.array(m['cam_P'])) if 'cam_R' in m else (CAM_R, CAM_P)
    C.append(cloud(cv2.imread(f'{FR}/{f}_depth.png', -1), K, R, P, qf))
C = np.vstack(C); nb = cKDTree(C).query_ball_point(C, 0.03, return_length=True); C = C[nb >= 5]; tree = cKDTree(C)

spot = np.array([X, Y, FB + H]); hd = -spot[:2] / np.linalg.norm(spot[:2]); e = math.radians(EL)
az = math.radians(float(os.environ.get('AZ', '0')))                                # rotate the viewing side about the vertical (+ = camera further LEFT)
hd = np.array([hd[0] * math.cos(az) - hd[1] * math.sin(az), hd[0] * math.sin(az) + hd[1] * math.cos(az)])
n = np.array([hd[0] * math.cos(e), hd[1] * math.cos(e), math.sin(e)])            # from the spot back toward the robot, raised by ELEV
T = tool_goal_from_surface(spot + D * n, n); best = None
for sd in [q0, QT] + list(S5.SEEDS):
    r = A.ik(T, [sd], iters=150)
    if r is None: continue
    q = np.array(r[0], float)
    for i in range(6): q[i] = q0[i] + math.atan2(math.sin(q[i] - q0[i]), math.cos(q[i] - q0[i]))
    dmax = float(np.abs(q - q0).max())
    if best is None or dmax < best[1]: best = (q, dmax)
if best is None: raise SystemExit('no IK for that view')
q1 = best[0]; worst = 9.0; start = min(tree.query(p)[0] for p in pts(q0)); wclose = None
VIA = [q0 + np.radians([float(x) for x in v.split(',')]) for v in os.environ.get('VIA', '').split(';') if v.strip()]   # joint-delta via-points (deg, from now)
WPS = [q0] + VIA + [q1]
for s in np.linspace(0, len(WPS) - 1, 40 * (len(WPS) - 1)):
    k = min(int(s), len(WPS) - 2); qs = WPS[k] + (s - k) * (WPS[k + 1] - WPS[k])
    for p in pts(qs):
        x, y, z = p
        b = 'behind' if x < -0.10 else 'chassis' if (abs(x) < 0.55 and abs(y) < 0.39 and z < 0.30) else 'UR cabinet' if (-0.55 < x < 0.10 and abs(y) < 0.35 and z < 0.48) else 'floor' if z < FB + 0.05 else None
        if b: raise SystemExit(f'path hits the {b} at s={s:.2f}')
        dd, jj = tree.query(p)
        if dd < worst: worst, wclose = dd, (round(float(s), 2), np.round(C[jj], 2).tolist(), np.round(p, 2).tolist())
tip = A.fk(q1)[:3, 3]; Tc = A.fk_all(q1)[6] @ CO
print(f'view: tip at {np.round(tip, 3).tolist()} (h {tip[2] - FB:.2f} m), camera at {np.round(Tc[:3, 3], 3).tolist()} looking {np.round(Tc[:3, 2], 2).tolist()}')
print(f'joint change deg {np.round(np.degrees(q1 - q0), 1).tolist()} | path min clearance {worst:.3f} m (now {start:.3f}) at s, surface, arm point {wclose} | depth points {len(C)}')
ok = worst >= min(CLEAR, start - 0.005); print('OK' if ok else 'TOO CLOSE')
if cmd == 'run' and ok:
    cl = actionlib.SimpleActionClient('/ur/ur_arm_scaled_pos_joint_traj_controller/follow_joint_trajectory', FollowJointTrajectoryAction); cl.wait_for_server(rospy.Duration(5))
    g = FollowJointTrajectoryGoal(); g.trajectory.joint_names = JN; Tm = 0.0
    for qa, qb in zip(WPS[:-1], WPS[1:]):
        Tm += max(4.0, float(np.abs(qb - qa).max()) / VMAX); pt = JointTrajectoryPoint(); pt.positions = list(map(float, qb)); pt.velocities = [0.0] * 6
        pt.time_from_start = rospy.Duration(Tm); g.trajectory.points.append(pt)
    cl.send_goal(g); cl.wait_for_result(rospy.Duration(Tm + 20))
    print('move state', cl.get_state()); rospy.sleep(0.8)
    rgb = rospy.wait_for_message('/camera/color/image_raw/compressed', CompressedImage, 5); dd = rospy.wait_for_message('/camera/aligned_depth_to_color/image_raw', Image, 5)
    im = cv2.imdecode(np.frombuffer(rgb.data, np.uint8), 1); Dn = np.frombuffer(dd.data, np.uint16).reshape(480, 640).copy(); q = qnow(); Tq = A.fk_all(q)[6] @ CO
    tfb = tf2_ros.Buffer(); tf2_ros.TransformListener(tfb); rospy.sleep(0.5)
    try:
        t = tfb.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(1)).transform; qq = t.rotation
        pose = [t.translation.x, t.translation.y, math.atan2(2 * (qq.w * qq.z + qq.x * qq.y), 1 - 2 * (qq.y * qq.y + qq.z * qq.z))]
    except Exception: pose = None
    nf = max([int(f[1:4]) for f in os.listdir(FR) if f.startswith('f') and f.endswith('.json')] + [0]) + 1; b = f'{FR}/f{nf:03d}'
    cv2.imwrite(b + '_raw.jpg', im); cv2.imwrite(b + '_depth.png', Dn); gi = im.copy()
    for gx in range(0, 640, 80): cv2.line(gi, (gx, 0), (gx, 480), (90, 90, 90), 1); cv2.putText(gi, str(gx), (gx + 2, 470), 0, 0.4, (255, 255, 255), 1)
    for gy in range(0, 480, 80): cv2.line(gi, (0, gy), (640, gy), (90, 90, 90), 1); cv2.putText(gi, str(gy), (2, gy + 12), 0, 0.4, (255, 255, 255), 1)
    cv2.putText(gi, f'f{nf:03d} look_at', (470, 24), 0, 0.6, (0, 255, 255), 2); cv2.imwrite(b + '.jpg', gi)
    json.dump(dict(frame=nf, t=time.time(), view=f'look_at {X} {Y} {H} elev {EL} D {D}', base_pose_map=pose, q=q.tolist(), joint_names=JN, in_travel_pose=False, K=K.ravel().tolist(),
                   cam_R=Tq[:3, :3].tolist(), cam_P=Tq[:3, 3].tolist(), camera_pose_source='FK'), open(b + '.json', 'w'), indent=1)
    print(f'f{nf:03d} saved')

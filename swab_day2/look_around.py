#!/usr/bin/env python3
"""Camera look-around with the WRIST ONLY (2026-12-01, operator suggestion): new views without moving the base.

  look_around.py plan            check every view (no motion): FK of swab tip / tool / camera along the path vs robot body,
                                 floor, behind-the-robot rule and live depth points (>= CLEAR m), print the result
  look_around.py run [names]     for each passing view: travel -> view (slow), save a frame with the FK camera pose,
                                 view -> travel; frames go to <day>/frames like frame_grabber.py (fNNN, with cam_R/cam_P)
Views are offsets from the travel pose on wrist_1 (camera tilt) and wrist_2 (camera pan). Shoulder/elbow never move.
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
from swab_common import ArmModel, CFG
sys.argv = _a
A = ArmModel(); JN = CFG['joint_names']
DAY = f'{ROOT}/swab_day2/' + time.strftime('%Y-%m-%d'); FR = f'{DAY}/frames'
FLOOR_BL = -0.132; CLEAR = 0.10; VMAX = 0.25
CAM_P = np.array([0.35, 0.145, FLOOR_BL + 0.853])
CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
QT = np.array(yaml.safe_load(open(f'{ROOT}/husky_arm/poses/travel_pose.yaml'))['positions_rad'])
TC = np.eye(4); TC[:3, :3] = CAM_R; TC[:3, 3] = CAM_P; CAM_ON = np.linalg.inv(A.fk_all(QT)[6]) @ TC
VIEWS = {'down20': (20, 0), 'down35': (35, 0), 'up20': (-20, 0), 'left30': (0, 30), 'right30': (0, -30), 'down20_left30': (20, 30), 'down20_right30': (20, -30), 'up45': (-45, 0), 'up30': (-30, 0)}


def cam(q): T = A.fk_all(q)[6] @ CAM_ON; return T[:3, :3], T[:3, 3]


def pts(q):
    F = A.fk_all(q); P = [M[:3, 3] for M in F]
    seg = [a + t * (b - a) for a, b in zip(P[3:-1], P[4:]) for t in np.linspace(0, 1, 6)]     # wrist_1 onward (the parts that move)
    return np.array(seg + [cam(q)[1]])


def body(p):
    x, y, z = p
    if x < -0.10: return 'behind the robot'
    if abs(x) < 0.55 and abs(y) < 0.39 and z < 0.30: return 'chassis'
    if -0.55 < x < 0.10 and abs(y) < 0.35 and z < 0.48: return 'UR cabinet'
    if z < FLOOR_BL + 0.05: return 'floor'


rospy.init_node('look_around', anonymous=True)
q_now = lambda: (lambda m: np.array([dict(zip(m.name, m.position))[n] for n in JN]))(rospy.wait_for_message('/ur/joint_states', JointState, 3))
K = np.array(rospy.wait_for_message('/camera/color/camera_info', CameraInfo, 5).K).reshape(3, 3)


def live_cloud(q):
    d = rospy.wait_for_message('/camera/aligned_depth_to_color/image_raw', Image, 5)
    D = np.frombuffer(d.data, np.uint16).reshape(d.height, d.width)[::3, ::3].astype(float) * 0.001
    vv, uu = np.mgrid[0:d.height:3, 0:d.width:3]; m = (D > 0.25) & (D < 3.0); z = D[m]; Rc, Pc = cam(q)
    P = np.stack([(uu[m] - K[0, 2]) * z / K[0, 0], (vv[m] - K[1, 2]) * z / K[1, 1], z], 1) @ Rc.T + Pc
    own = pts(q); P = P[cKDTree(own).query(P)[0] > 0.08]                                   # drop the arm / swab itself
    for f in [x for x in os.environ.get('EXTRA_FRAMES', '').split(',') if x]:              # remembered views (same base pose): e.g. f110 saw the near pipe
        m = json.load(open(f'{FR}/{f}.json')); Dx = cv2.imread(f'{FR}/{f}_depth.png', -1)[::3, ::3].astype(float) * 0.001; mx = (Dx > 0.15) & (Dx < 3.0); zx = Dx[mx]
        Q = np.stack([(uu[mx] - K[0, 2]) * zx / K[0, 0], (vv[mx] - K[1, 2]) * zx / K[1, 1], zx], 1) @ np.array(m['cam_R']).T + np.array(m['cam_P'])
        P = np.vstack([P, Q[cKDTree(own).query(Q)[0] > 0.08]]); print('extra obstacle points from', f, len(Q), flush=True)
    return P


def check(q0, name, cloud):
    t1, p2 = VIEWS[name]; q = q0.copy(); q[3] += math.radians(t1); q[4] += math.radians(p2)
    tree = cKDTree(cloud) if len(cloud) else None; worst = 9.0
    for s in np.linspace(0, 1, 15):
        qs = q0 + s * (q - q0)
        for p in pts(qs):
            b = body(p)
            if b: return q, f'FAIL {b} at {s:.2f}', worst
            if tree is not None: worst = min(worst, tree.query(p)[0])
    start = min(tree.query(p)[0] for p in pts(q0)) if tree is not None else 9.0               # clearance the arm already has where it is now
    if worst < min(CLEAR, start - 0.005): return q, f'FAIL {worst:.3f} m from a live depth point (now {start:.3f})', worst
    if worst < CLEAR: print(f'  note {name}: path min {worst:.3f} m is not closer than the current pose ({start:.3f} m)', flush=True)
    Rc, Pc = cam(q); f = Rc[:, 2]
    return q, f'ok, camera looks dir ({f[0]:+.2f},{f[1]:+.2f},{f[2]:+.2f}), tip at {np.round(A.fk(q)[:3, 3], 2).tolist()}', worst


def send(q, T, label):
    cl = actionlib.SimpleActionClient('/ur/ur_arm_scaled_pos_joint_traj_controller/follow_joint_trajectory', FollowJointTrajectoryAction)
    if not cl.wait_for_server(rospy.Duration(5)): raise SystemExit('trajectory controller not available')
    g = FollowJointTrajectoryGoal(); g.trajectory.joint_names = JN; p = JointTrajectoryPoint()
    p.positions = list(map(float, q)); p.velocities = [0.0] * 6; p.time_from_start = rospy.Duration(T); g.trajectory.points.append(p)
    cl.send_goal(g); cl.wait_for_result(rospy.Duration(T + 15)); ok = cl.get_state() == 3; print(label, 'ok' if ok else 'FAILED', flush=True); return ok


def save_frame(q, name):
    tfb = tf2_ros.Buffer(); tf2_ros.TransformListener(tfb); rospy.sleep(0.8)
    rgb = rospy.wait_for_message('/camera/color/image_raw/compressed', CompressedImage, 5); d = rospy.wait_for_message('/camera/aligned_depth_to_color/image_raw', Image, 5)
    im = cv2.imdecode(np.frombuffer(rgb.data, np.uint8), 1); D = np.frombuffer(d.data, np.uint16).reshape(d.height, d.width).copy()
    try:
        t = tfb.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(1)).transform; qq = t.rotation
        pose = [t.translation.x, t.translation.y, math.atan2(2 * (qq.w * qq.z + qq.x * qq.y), 1 - 2 * (qq.y * qq.y + qq.z * qq.z))]
    except Exception: pose = None
    n = max([int(f[1:4]) for f in os.listdir(FR) if f.startswith('f') and f.endswith('.json')] + [0]) + 1; b = f'{FR}/f{n:03d}'
    cv2.imwrite(b + '_raw.jpg', im); cv2.imwrite(b + '_depth.png', D); g = im.copy()
    for gx in range(0, 640, 80): cv2.line(g, (gx, 0), (gx, 480), (90, 90, 90), 1); cv2.putText(g, str(gx), (gx + 2, 470), 0, 0.4, (255, 255, 255), 1)
    for gy in range(0, 480, 80): cv2.line(g, (0, gy), (640, gy), (90, 90, 90), 1); cv2.putText(g, str(gy), (2, gy + 12), 0, 0.4, (255, 255, 255), 1)
    cv2.putText(g, f'f{n:03d} {name}', (470, 24), 0, 0.6, (0, 255, 255), 2); cv2.imwrite(b + '.jpg', g)
    Rc, Pc = cam(q_now())
    json.dump(dict(frame=n, t=time.time(), view=name, base_pose_map=pose, q=q_now().tolist(), joint_names=JN, in_travel_pose=False, K=K.ravel().tolist(),
                   cam_R=Rc.tolist(), cam_P=Pc.tolist(), camera_pose_source='FK (camera rides on the wrist)'), open(b + '.json', 'w'), indent=1)
    print(f'f{n:03d}', name, flush=True)


q0 = q_now()
if np.abs(q0 - QT).max() > math.radians(3): raise SystemExit('arm is not in the travel pose - look-around starts from travel only')
cloud = live_cloud(q0)
names = sys.argv[2:] if len(sys.argv) > 2 else list(VIEWS)
res = {n: check(q0, n, cloud) for n in names}
for n, (q, msg, w) in res.items(): print(f'{n:15s} clearance {w:.2f} m  {msg}', flush=True)
if sys.argv[1] == 'run':
    for n, (q, msg, w) in res.items():
        if not msg.startswith('ok'): continue
        T = max(3.0, float(np.abs(q - q0).max()) / VMAX)
        if not send(q, T, f'travel->{n}'): break
        save_frame(q, n)
        if not send(q0, T, f'{n}->travel'): break
    print('back in travel pose' if np.abs(q_now() - q0).max() < math.radians(1) else 'NOT back in travel pose', flush=True)

#!/usr/bin/env python3
"""Step-by-step swab touch on the real UR5e with VLA drift correction and VLM verification (2026-11-30).

Every arm motion is a separate sub-command so the operator approves each one. Everything is recorded in
<run>/touch_<cid>/ (images, JSON decisions, wrench + joint logs) for the paper.

  arm_touch.py <cid> camcheck        live image with the FK swab tip projected (camera <-> arm consistency check)
  arm_touch.py <cid> look            arm stowed: live RGB-D, planned target projected -> vla_input.jpg   (VLA input)
  arm_touch.py <cid> correct U V "reason"   VLA decision: the target is at pixel (U,V) -> corrected 3D target from live depth
  arm_touch.py <cid> plan [planned|corrected]   IK pre-touch (tip 10 cm above along the normal) + contact; path checks
  arm_touch.py <cid> pre             MOVE: travel pose -> pre-touch (slow joint move, checked path)
  arm_touch.py <cid> touch           MOVE: force-guarded approach along the normal (stop at 5 N or 4 cm past nominal)
  arm_touch.py <cid> shot "tag"      live image (VLM verification input), e.g. contact
  arm_touch.py <cid> verify "verdict" "reason"   VLM decision recorded
  arm_touch.py <cid> retract         MOVE: back along the normal to pre-touch, then to the saved travel pose

Safety rules built in (operator rules from 2026-11-30): arm works only in FRONT and at the SIDES of the Husky (no point
behind x = -0.10 m), never through the chassis / UR cabinet / camera mast, target >= 12 cm outside the footprint,
joint commands unwrapped to the nearest equivalent angle (no cable wind-up), slow joint speeds.
Heights come from the floor (map heights are offset by the camera-height error); live camera uses the floor-calibrated
extrinsic (0.853 m above floor, pitch 5.16 deg, roll -0.64 deg).
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, sys, json, time, math, numpy as np, cv2, yaml
import rospy, tf2_ros, actionlib
from sensor_msgs.msg import JointState, Image, CompressedImage
from geometry_msgs.msg import WrenchStamped
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from trajectory_msgs.msg import JointTrajectoryPoint
from std_srvs.srv import Trigger
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.argv_saved = list(sys.argv); sys.argv = ['x']
import s5_reachability as S                                  # map cloud, ground height, collision check
from swab_common import ArmModel, CFG, DATA, EXPORT, tool_goal_from_surface, pose_from_xy_yaw
sys.argv = sys.argv_saved
S.init(); A = S.A
JN = CFG['joint_names']
FLOOR_BL = -0.132
CAM_P = np.array([0.35, 0.145, FLOOR_BL + 0.853])
CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
_c = np.loadtxt(EXPORT + '/latest_camera_poses.txt', comments='#')
K = np.array(yaml.safe_load(open(f'{EXPORT}/latest_calib/{int(_c[0, 8])}.yaml').read().split('---', 1)[1])['camera_matrix']['data']).reshape(3, 3)
PRE_D, MAX_PAST, F_STOP, STEP = 0.10, 0.04, 5.0, 0.005
# The RealSense is MOUNTED ON THE ARM (operator, 2026-11-30). Its calibrated pose (floor fit) holds in the TRAVEL pose;
# its offset on the arm is fixed relative to wrist_2 or wrist_3 (not known which) -> both hypotheses are checked.
_QT = np.array(yaml.safe_load(open((REPO_ROOT + '/husky_arm/poses/travel_pose.yaml')))['positions_rad'])
_FT = A.fk_all(_QT); _TC = np.eye(4); _TC[:3, :3] = CAM_R; _TC[:3, 3] = CAM_P
CAM_ON = {k: np.linalg.inv(_FT[k]) @ _TC for k in (4, 5, 6)}          # fk_all index 4 = wrist_2 joint frame, 5 = wrist_3
CAM_RADIUS = 0.10


def camera_points(q):
    F = A.fk_all(q); return [(F[k] @ T)[:3, 3] for k, T in CAM_ON.items()]   # all mount hypotheses checked
VMAX = 0.25                                                  # rad/s for joint moves

cid = int(sys.argv[1]); cmd = sys.argv[2]; args = sys.argv[3:]
_sp = [s for s in json.load(open(DATA + '/final_4_spots.json'))['spots'] if s['cid'] == cid]
spot = _sp[0] if _sp else dict(cid=cid, label='operator-added live target', point=[0, 0, 0], normal=[0, 0, 1], height_above_floor=0.0)   # e.g. 900 = deboning cone
RUN = os.path.realpath((REPO_ROOT + '/nav_new/runs/latest'))
OUT = f'{RUN}/touch_{cid}'; os.makedirs(OUT, exist_ok=True)
LOG = open(f'{OUT}/log.jsonl', 'a')
rospy.init_node(f'arm_touch_{cid}', anonymous=True)
tfb = tf2_ros.Buffer(); tf2_ros.TransformListener(tfb); rospy.sleep(1.0)


def log(event, **kw):
    kw.update(event=event, t=time.time(), ros_t=rospy.get_time()); LOG.write(json.dumps(kw) + '\n'); LOG.flush(); print(event, json.dumps(kw)[:400])


def jload(n, default=None):
    p = f'{OUT}/{n}'; return json.load(open(p)) if os.path.exists(p) else default


def jsave(n, o): json.dump(o, open(f'{OUT}/{n}', 'w'), indent=1)


def q_now():
    m = rospy.wait_for_message('/ur/joint_states', JointState, 3); d = dict(zip(m.name, m.position))
    return np.array([d[n] for n in JN])


def base_pose():
    t = tfb.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(2)).transform; q = t.rotation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)); return t.translation.x, t.translation.y, yaw


def Tb_map(x, y, yaw): return pose_from_xy_yaw(x, y, yaw, S.ground_z(x, y) + S.BASE_LINK_ABOVE_FLOOR)


def planned_target_bl():
    x, y, yaw = base_pose(); c, s = math.cos(yaw), math.sin(yaw); p = np.array(spot['point']); n = np.array(spot['normal'])
    dx, dy = p[0] - x, p[1] - y
    tb = np.array([dx * c + dy * s, -dx * s + dy * c, FLOOR_BL + spot['height_above_floor']])
    nb = np.array([n[0] * c + n[1] * s, -n[0] * s + n[1] * c, n[2]])
    return tb, nb / np.linalg.norm(nb), (x, y, yaw)


def cam_now():
    T = A.fk_all(q_now())[6] @ CAM_ON[6]; return T[:3, :3], T[:3, 3]          # rides with the tool (swab fixed in the image)


def project(p_bl, Rc=None, Pc=None):
    Rc = CAM_R if Rc is None else Rc; Pc = CAM_P if Pc is None else Pc
    c = Rc.T @ (p_bl - Pc)
    return None if c[2] < 0.1 else (K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2], c[2])


def grab():
    rgb = rospy.wait_for_message('/camera/color/image_raw/compressed', CompressedImage, 5)
    d = rospy.wait_for_message('/camera/aligned_depth_to_color/image_raw', Image, 5)
    im = cv2.imdecode(np.frombuffer(rgb.data, np.uint8), 1); D = np.frombuffer(d.data, np.uint16).reshape(d.height, d.width).copy()
    return im, D


def body_ok(q):
    F = A.fk_all(q); pts = [M[:3, 3] for M in F]
    dense = [a + t * (b - a) for a, b in zip(pts[1:-1], pts[2:]) for t in np.linspace(0, 1, 8)]
    for c in camera_points(q):                                                       # camera body on the arm
        if c[0] < -0.10 + CAM_RADIUS or (abs(c[0]) < 0.55 + CAM_RADIUS and abs(c[1]) < 0.39 + CAM_RADIUS and c[2] < 0.30 + CAM_RADIUS): return 'camera (on arm) vs robot body'
    for x, y, z in dense:
        if x < -0.10: return 'behind the robot'
        if abs(x) < 0.55 and abs(y) < 0.39 and z < 0.30: return 'chassis'
        if -0.55 < x < 0.10 and abs(y) < 0.35 and z < 0.48: return 'UR cabinet'      # top < 0.48 m: the real travel pose rests the elbow at 0.59 m above it
        if z < FLOOR_BL + 0.02: return 'floor'
    return None


def unwrap(q_sol, q_ref):
    """nearest equivalent joint angles to q_ref (UR joints are +-360 deg): no needless full turns / cable wind-up"""
    q = np.array(q_sol, float).copy()
    for i in range(6):
        q[i] = q_ref[i] + math.atan2(math.sin(q[i] - q_ref[i]), math.cos(q[i] - q_ref[i]))
        if abs(q[i]) > 2 * math.pi - 0.05: q[i] -= math.copysign(2 * math.pi, q[i])
    return q


def ik_near(T, q_ref):
    seeds = [q_ref] + list(S.SEEDS)
    best = None
    for sd in seeds:
        r = A.ik(T, [sd], iters=100)
        if r is None: continue
        q = unwrap(r[0], q_ref); d = float(np.abs(q - q_ref).max())
        if best is None or d < best[1]: best = (q, d, r[1])
    return best


def send(qs, durs, label):
    """joint trajectory through waypoints qs with cumulative times durs (s)"""
    cl = actionlib.SimpleActionClient('/ur/ur_arm_scaled_pos_joint_traj_controller/follow_joint_trajectory', FollowJointTrajectoryAction)
    if not cl.wait_for_server(rospy.Duration(5)): raise SystemExit('trajectory controller not available (External Control playing?)')
    g = FollowJointTrajectoryGoal(); g.trajectory.joint_names = JN
    for q, t in zip(qs, durs):
        p = JointTrajectoryPoint(); p.positions = list(map(float, q)); p.velocities = [0.0] * 6; p.time_from_start = rospy.Duration(t); g.trajectory.points.append(p)
    log('move_start', label=label, n=len(qs), duration=durs[-1]); cl.send_goal(g); cl.wait_for_result(rospy.Duration(durs[-1] + 20))
    st = cl.get_state(); r = cl.get_result(); log('move_end', label=label, state=int(st), error_code=getattr(r, 'error_code', None))
    return st == 3


def joint_move(q_from, q_to, label):
    dq = np.abs(np.array(q_to) - np.array(q_from)).max(); T = max(3.0, dq / VMAX)
    return send([q_to], [T], label)


def wrench():
    w = rospy.wait_for_message('/ur/wrench', WrenchStamped, 2).wrench.force; return np.array([w.x, w.y, w.z])


# ------------------------------------------------------------------ commands
if cmd == 'camcheck':
    im, _ = grab(); q = q_now(); F = A.fk_all(q); tip = F[-1][:3, 3]; t0 = F[-2][:3, 3]
    for p, col, name in ((tip, (0, 0, 255), 'swab tip (FK)'), (t0, (255, 0, 0), 'tool0 (FK)')):
        pr = project(p)
        if pr and 0 <= pr[0] < 640 and 0 <= pr[1] < 480: cv2.circle(im, (int(pr[0]), int(pr[1])), 6, col, 2); cv2.putText(im, name, (int(pr[0]) + 8, int(pr[1])), 0, 0.5, col, 1)
    cv2.imwrite(f'{OUT}/camcheck.jpg', im); log('camcheck', tip_bl=np.round(tip, 3).tolist(), tip_px=[round(v, 1) for v in (project(tip) or (0, 0, 0))[:2]])

elif cmd == 'look':
    tb, nb, pose = planned_target_bl(); im, D = grab(); pr = project(tb)
    cv2.imwrite(f'{OUT}/vla_input_raw.jpg', im); cv2.imwrite(f'{OUT}/vla_input_depth.png', D)
    if pr:
        u, v = int(pr[0]), int(pr[1]); r = max(8, int(K[0, 0] * 0.05 / pr[2]))
        cv2.rectangle(im, (u - r, v - r), (u + r, v + r), (0, 255, 255), 2); cv2.circle(im, (u, v), 4, (0, 0, 255), -1)
        cv2.putText(im, f"planned target cand {cid} ({pr[2]:.2f} m)", (8, 24), 0, 0.6, (0, 255, 255), 2)
    for gx in range(0, 640, 80): cv2.putText(im, str(gx), (gx + 2, 470), 0, 0.4, (255, 255, 255), 1); cv2.line(im, (gx, 0), (gx, 480), (80, 80, 80), 1)
    for gy in range(0, 480, 80): cv2.putText(im, str(gy), (2, gy + 12), 0, 0.4, (255, 255, 255), 1); cv2.line(im, (0, gy), (640, gy), (80, 80, 80), 1)
    cv2.imwrite(f'{OUT}/vla_input.jpg', im)
    jsave('look.json', dict(base_pose=pose, planned_target_bl=tb.tolist(), normal_bl=nb.tolist(), planned_pixel=[round(pr[0], 1), round(pr[1], 1)] if pr else None, q=q_now().tolist()))
    log('look', planned_target_bl=np.round(tb, 3).tolist(), planned_pixel=[round(pr[0], 1), round(pr[1], 1)] if pr else None, base_pose=[round(v, 3) for v in pose])

elif cmd == 'set_target':
    # live target given directly (from live depth analysis): X Y (base_link, m), H (height above floor, m), TILT (deg toward the robot)
    X, Y, H, TILT = map(float, args[:4]); reason = args[4] if len(args) > 4 else ''
    tb = np.array([X, Y, FLOOR_BL + H]); tl = math.radians(TILT)
    dirr = -np.array([X, Y]) / np.hypot(X, Y)                                         # horizontal direction toward the robot
    nb = np.array([dirr[0] * math.sin(tl), dirr[1] * math.sin(tl), math.cos(tl)])      # up-facing surface, swab tilted toward the robot
    im, D = grab(); pr = project(tb); cv2.imwrite(f'{OUT}/vla_input_raw.jpg', im); cv2.imwrite(f'{OUT}/vla_input_depth.png', D)
    if pr and 0 <= pr[0] < 640 and 0 <= pr[1] < 480:
        u, v = int(pr[0]), int(pr[1]); cv2.rectangle(im, (u - 14, v - 14), (u + 14, v + 14), (0, 255, 255), 2); cv2.circle(im, (u, v), 4, (0, 0, 255), -1)
    cv2.putText(im, f'live target: top surface {H:.2f} m, swab tilt {TILT:.0f} deg', (8, 24), 0, 0.6, (0, 255, 255), 2); cv2.imwrite(f'{OUT}/vla_input.jpg', im)
    jsave('look.json', dict(live=True, base_pose=base_pose(), planned_target_bl=tb.tolist(), normal_bl=nb.tolist(), tilt_deg=TILT, reason=reason,
                            planned_pixel=[round(pr[0], 1), round(pr[1], 1)] if pr else None, q=q_now().tolist()))
    for f_ in ('vla.json',):
        if os.path.exists(f'{OUT}/{f_}'): os.rename(f'{OUT}/{f_}', f'{OUT}/{f_}.old')
    log('set_target', target_bl=np.round(tb, 3).tolist(), normal_bl=np.round(nb, 3).tolist(), tilt=TILT, reason=reason)

elif cmd == 'look_wrist':
    # VLA input from the wrist camera at the CURRENT arm pose (camera pose from FK); target = map target or plan target
    L = jload('look.json'); tb = np.array(jload('plan.json')['target_bl']); Rc, Pc = cam_now(); im, D = grab(); pr = project(tb, Rc, Pc)
    cv2.imwrite(f'{OUT}/vla_wrist_raw.jpg', im); cv2.imwrite(f'{OUT}/vla_wrist_depth.png', D)
    live_d = None
    if pr and 0 <= pr[0] < 640 and 0 <= pr[1] < 480:
        w = D[int(pr[1]) - 3:int(pr[1]) + 4, int(pr[0]) - 3:int(pr[0]) + 4].astype(float) * 0.001; w = w[w > 0]; live_d = float(np.median(w)) if len(w) else None
        u, v = int(pr[0]), int(pr[1]); cv2.rectangle(im, (u - 14, v - 14), (u + 14, v + 14), (0, 255, 255), 2); cv2.circle(im, (u, v), 4, (0, 0, 255), -1)
    cv2.putText(im, f'planned target (wrist cam) depth exp {pr[2] if pr else 0:.2f} / live {live_d}', (8, 24), 0, 0.55, (0, 255, 255), 2)
    for gx in range(0, 640, 80): cv2.putText(im, str(gx), (gx + 2, 470), 0, 0.4, (255, 255, 255), 1); cv2.line(im, (gx, 0), (gx, 480), (80, 80, 80), 1)
    for gy in range(0, 480, 80): cv2.putText(im, str(gy), (2, gy + 12), 0, 0.4, (255, 255, 255), 1); cv2.line(im, (0, gy), (640, gy), (80, 80, 80), 1)
    cv2.imwrite(f'{OUT}/vla_wrist.jpg', im)
    jsave('look_wrist.json', dict(cam_R=Rc.tolist(), cam_P=Pc.tolist(), q=q_now().tolist(), planned_target_bl=tb.tolist(), planned_pixel=[round(pr[0], 1), round(pr[1], 1)] if pr else None, expected_depth=round(pr[2], 3) if pr else None, live_depth=live_d))
    log('look_wrist', planned_pixel=[round(pr[0], 1), round(pr[1], 1)] if pr else None, expected_depth=round(pr[2], 3) if pr else None, live_depth=live_d)

elif cmd == 'live_look':
    # target from LIVE sensors (map is offset here): front-lidar leg cluster + chosen height above the floor
    from sensor_msgs.msg import LaserScan
    H = float(args[0]) if args else 0.75; pts = []
    for _ in range(10):
        sc = rospy.wait_for_message('/front/scan_filtered', LaserScan, 5); r = np.array(sc.ranges); a = sc.angle_min + np.arange(len(r)) * sc.angle_increment; ok = np.isfinite(r)
        x = r[ok] * np.cos(a[ok]) + 0.461; y = r[ok] * np.sin(a[ok]); m = (x > 0.6) & (x < 1.6) & (np.abs(y) < 0.4); pts += list(zip(x[m], y[m]))
    P = np.array(pts); face = P.mean(0); ctr = face + 0.025 * face / np.linalg.norm(face)
    nb = np.r_[-face / np.linalg.norm(face), 0.0]                         # surface normal faces the robot
    tb = np.r_[face, FLOOR_BL + H]
    im, D = grab(); pr = project(tb); cv2.imwrite(f'{OUT}/vla_input_raw.jpg', im); cv2.imwrite(f'{OUT}/vla_input_depth.png', D)
    live_d = None
    if pr and 0 <= pr[0] < 640 and 0 <= pr[1] < 480:
        w = D[int(pr[1]) - 3:int(pr[1]) + 4, int(pr[0]) - 3:int(pr[0]) + 4].astype(float) * 0.001; w = w[w > 0]; live_d = float(np.median(w)) if len(w) else None
        u, v = int(pr[0]), int(pr[1]); cv2.rectangle(im, (u - 14, v - 14), (u + 14, v + 14), (0, 255, 255), 2); cv2.circle(im, (u, v), 4, (0, 0, 255), -1)
        cv2.putText(im, f'live target: leg at {H:.2f} m (depth exp {pr[2]:.2f} / live {live_d if live_d is None else round(live_d, 2)})', (8, 24), 0, 0.55, (0, 255, 255), 2)
    for gx in range(0, 640, 80): cv2.putText(im, str(gx), (gx + 2, 470), 0, 0.4, (255, 255, 255), 1); cv2.line(im, (gx, 0), (gx, 480), (80, 80, 80), 1)
    for gy in range(0, 480, 80): cv2.putText(im, str(gy), (2, gy + 12), 0, 0.4, (255, 255, 255), 1); cv2.line(im, (0, gy), (640, gy), (80, 80, 80), 1)
    cv2.imwrite(f'{OUT}/vla_input.jpg', im)
    jsave('look.json', dict(live=True, base_pose=base_pose(), planned_target_bl=tb.tolist(), normal_bl=nb.tolist(), leg_centre_bl=ctr.tolist(), lidar_points=len(P),
                            planned_pixel=[round(pr[0], 1), round(pr[1], 1)] if pr else None, expected_depth=round(pr[2], 3) if pr else None, live_depth=live_d, q=q_now().tolist()))
    log('live_look', target_bl=np.round(tb, 3).tolist(), pixel=[round(pr[0], 1), round(pr[1], 1)] if pr else None, expected_depth=round(pr[2], 3) if pr else None, live_depth=live_d)

elif cmd == 'correct':
    L = jload('look.json'); u, v = float(args[0]), float(args[1]); reason = args[2] if len(args) > 2 else ''
    WR = len(args) > 3 and args[3] == 'wrist'; Rc, Pc = (np.array(jload('look_wrist.json')['cam_R']), np.array(jload('look_wrist.json')['cam_P'])) if WR else (CAM_R, CAM_P)
    if WR: L = dict(L, planned_target_bl=jload('look_wrist.json')['planned_target_bl'])
    D = cv2.imread(f'{OUT}/{"vla_wrist_depth" if WR else "vla_input_depth"}.png', -1).astype(float) * 0.001
    w = D[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4]; w = w[w > 0]
    if not len(w): raise SystemExit('no depth at that pixel')
    z = float(np.median(w)); pc = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]); pb = Rc @ pc + Pc
    d = pb - np.array(L['planned_target_bl'])
    jsave('vla.json', dict(pixel=[u, v], depth=z, corrected_target_bl=pb.tolist(), planned_target_bl=L['planned_target_bl'], correction_m=d.tolist(),
                           correction_norm_mm=round(1000 * float(np.linalg.norm(d)), 1), reason=reason, model='claude-opus-5-5 (Claude Code session) as VLA'))
    im = cv2.imread(f'{OUT}/{"vla_wrist" if WR else "vla_input"}.jpg'); cv2.drawMarker(im, (int(u), int(v)), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
    cv2.putText(im, f'VLA corrected ({1000 * np.linalg.norm(d):.0f} mm)', (8, 48), 0, 0.6, (0, 255, 0), 2); cv2.imwrite(f'{OUT}/vla_decision.jpg', im)
    log('vla_correct', pixel=[u, v], corrected_target_bl=np.round(pb, 3).tolist(), correction_mm=np.round(1000 * d, 1).tolist(), reason=reason)

elif cmd == 'plan':
    which = args[0] if args else 'corrected'; L = jload('look.json'); V = jload('vla.json')
    tb = np.array(V['corrected_target_bl'] if which == 'corrected' and V else L['planned_target_bl']); nb = np.array(L['normal_bl'])
    if abs(tb[0]) < 0.62 and abs(tb[1]) < 0.46: raise SystemExit('target inside/too close to the Husky footprint')
    if tb[0] < 0.05: raise SystemExit('target behind the robot centre - not allowed')
    L = L or {}
    q0 = q_now(); x, y, yaw = base_pose(); Tb = Tb_map(x, y, yaw)
    LIVE = bool(L.get('live'))
    if LIVE:   # obstacles = live depth points (real table), excluding the contact neighbourhood
        D = rospy.wait_for_message('/camera/aligned_depth_to_color/image_raw', Image, 5); D = np.frombuffer(D.data, np.uint16).reshape(480, 640)[::3, ::3].astype(float) * 0.001
        vv, uu = np.mgrid[0:480:3, 0:640:3]; mm = (D > 0.6) & (D < 3.0); z = D[mm]          # < 0.6 m = the arm/swab itself
        _Rc, _Pc = cam_now()                                                           # camera is on the arm: use its CURRENT pose
        Pc = np.stack([(uu[mm] - K[0, 2]) * z / K[0, 0], (vv[mm] - K[1, 2]) * z / K[1, 1], z], 1) @ _Rc.T + _Pc
        Pc = Pc[(Pc[:, 2] > FLOOR_BL + 0.05) & (np.linalg.norm(Pc - tb, axis=1) > 0.10)]
        _F0 = A.fk_all(q0); _p0 = [M[:3, 3] for M in _F0]
        _self = np.array([a_ + t_ * (b_ - a_) for a_, b_ in zip(_p0[1:-1], _p0[2:]) for t_ in np.linspace(0, 1, 12)] + camera_points(q0))
        from scipy.spatial import cKDTree
        Pc = Pc[cKDTree(_self).query(Pc)[0] > 0.10]                                     # drop points on the arm itself
        LT = cKDTree(Pc); log('live_obstacles', n=len(Pc))
        def live_clear(q):
            F = A.fk_all(q); pts = [M[:3, 3] for M in F]; dmin = 9
            for a_, b_ in zip(pts[1:-1], pts[2:]):
                for t_ in np.linspace(0, 1, 10): dmin = min(dmin, LT.query(a_ + t_ * (b_ - a_))[0])
            for c_ in camera_points(q): dmin = min(dmin, LT.query(c_)[0] - (CAM_RADIUS - 0.055))   # camera = bigger sphere
            return dmin
    Tpre = tool_goal_from_surface(tb + PRE_D * nb, nb); Tcon = tool_goal_from_surface(tb, nb)
    pre = ik_near(Tpre, q0)
    if pre is None: raise SystemExit('no IK for the pre-touch pose')
    path = [q0 + (pre[0] - q0) * t for t in np.linspace(0, 1, 25)]
    for i, q in enumerate(path):
        bad = body_ok(q)
        if bad: raise SystemExit(f'path step {i}: arm would hit the {bad}')
        if LIVE:
            dl = live_clear(q)
            if dl < 0.06: raise SystemExit(f'path step {i}: arm {dl:.3f} m from a live depth point (needs >= 0.06)')
        else:
            tgt_map = (Tb @ np.r_[tb, 1])[:3]; ok, clear = S.arm_collision_free(q, Tb, tgt_map)
            if not ok and i < 24: raise SystemExit(f'path step {i}: arm too close to mapped structure ({clear:.2f} m)')
    # approach line: IK every 5 mm from pre to 4 cm past nominal contact (checked now, executed by "touch")
    line = []; qp = pre[0]
    for dd in np.arange(PRE_D, -MAX_PAST - 1e-9, -STEP):
        r = ik_near(tool_goal_from_surface(tb + dd * nb, nb), qp)
        if r is None or r[1] > 0.3: raise SystemExit(f'approach line not continuous at {dd * 100:.1f} cm')
        qp = r[0]; line.append(dict(d=round(float(dd), 4), q=qp.tolist()))
        if LIVE and dd > 0.03 and live_clear(qp) < 0.04: raise SystemExit(f'approach line: arm too close to live structure at {dd * 100:.1f} cm')
    tip_pre = A.fk(pre[0])[:3, 3]
    jsave('plan.json', dict(target=which, target_bl=tb.tolist(), normal_bl=nb.tolist(), base_pose=[x, y, yaw], q_travel=q0.tolist(), q_pre=pre[0].tolist(),
                            manip_pre=pre[2], max_joint_change_deg=round(math.degrees(pre[1]), 1), approach_line=line, tip_pre_bl=tip_pre.tolist()))
    log('plan', target=which, target_bl=np.round(tb, 3).tolist(), q_pre_deg=np.round(np.degrees(pre[0]), 1).tolist(),
        max_joint_change_deg=round(math.degrees(pre[1]), 1), approach_steps=len(line))

elif cmd == 'pre':
    P = jload('plan.json'); q0 = q_now()
    if np.abs(q0 - np.array(P['q_travel'])).max() > math.radians(3): raise SystemExit('arm not where the plan started - re-plan')
    joint_move(q0, P['q_pre'], 'travel->pre')

elif cmd == 'touch':
    P = jload('plan.json'); q = q_now()
    if np.abs(q - np.array(P['q_pre'])).max() > math.radians(2): raise SystemExit('arm not at pre-touch - run pre first')
    try: rospy.ServiceProxy('/ur/ur_hardware_interface/zero_ftsensor', Trigger)(); log('ft_zeroed')
    except Exception as e: log('ft_zero_failed', err=str(e))
    rospy.sleep(0.5); wl = open(f'{OUT}/wrench_touch.csv', 'w'); wl.write('t,d_m,fx,fy,fz,fn\n'); nb = np.array(P['normal_bl'])
    line = P['approach_line']; contact = None
    # fast part: straight to 2 cm above nominal in one slow move
    k2 = min(range(len(line)), key=lambda i: abs(line[i]['d'] - 0.02))
    send([l['q'] for l in line[1:k2 + 1]], [3.0 * (i + 1) / k2 for i in range(k2)], 'approach to 2 cm')
    for l in line[k2 + 1:]:
        send([l['q']], [0.6], f"creep d={l['d'] * 100:.1f} cm"); rospy.sleep(0.15)
        f = wrench(); fn = float(-f @ nb)                                          # force pushing back along the normal
        wl.write(f"{time.time()},{l['d']},{f[0]:.2f},{f[1]:.2f},{f[2]:.2f},{fn:.2f}\n"); wl.flush()
        if np.linalg.norm(f) > F_STOP: contact = dict(d=l['d'], force=f.tolist(), fn=fn); break
    log('touch_result', contact=contact, stopped_at_d=l['d'])
    jsave('touch.json', dict(contact=contact, stopped_at_d=l['d'], q_contact=q_now().tolist()))

elif cmd == 'shot':
    tag = args[0] if args else 'shot'; im, D = grab(); cv2.imwrite(f'{OUT}/{tag}.jpg', im); cv2.imwrite(f'{OUT}/{tag}_depth.png', D); log('shot', tag=tag)

elif cmd == 'verify':
    verdict, reason = args[0], (args[1] if len(args) > 1 else '')
    jsave('vlm.json', dict(verdict=verdict, reason=reason, model='claude-opus-5-5 (Claude Code session) as VLM', image='contact.jpg')); log('vlm_verify', verdict=verdict, reason=reason)

elif cmd == 'retract':
    P = jload('plan.json'); q = q_now(); line = P['approach_line']
    # back up the approach line to pre-touch, then to the travel pose
    k = min(range(len(line)), key=lambda i: np.abs(np.array(line[i]['q']) - q).max())
    back = [np.array(l['q']) for l in reversed(line[:k + 1])]
    if back: send(back, [0.5 * (i + 1) + 1.0 for i in range(len(back))], 'retract to pre')
    joint_move(q_now(), P['q_travel'], 'pre->travel')
else:
    raise SystemExit('unknown command')

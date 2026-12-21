#!/usr/bin/env python3
"""Raise the tool straight up (same orientation) by DZ metres, in small Cartesian steps solved by IK (2026-12-01).
  raise_tool.py plan DZ [frames]    check only
  raise_tool.py run  DZ [frames]    check, then move slowly
Check: robot body / floor / behind rules + clearance of every arm point to depth from the given remembered frames (and the
live view), self-filtered, border excluded; the rim position is trusted from the travel-pose frame (floor-calibrated).
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, json, math, numpy as np, cv2, yaml, rospy, actionlib
from sensor_msgs.msg import JointState, Image, CameraInfo
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from trajectory_msgs.msg import JointTrajectoryPoint
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import cKDTree
ROOT = (REPO_ROOT + ''); sys.path.insert(0, f'{ROOT}/swab_new/scripts')
_a = sys.argv; sys.argv = ['x']
from swab_common import ArmModel, CFG
sys.argv = _a
A = ArmModel(); JN = CFG['joint_names']; FB = -0.132; CLEAR = 0.06; FR = f'{ROOT}/swab_day2/2026-12-01/frames'
CAM_P = np.array([0.35, 0.145, FB + 0.853]); CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
QT = np.array(yaml.safe_load(open(f'{ROOT}/husky_arm/poses/travel_pose.yaml'))['positions_rad']); TC = np.eye(4); TC[:3, :3] = CAM_R; TC[:3, 3] = CAM_P
CO = np.linalg.inv(A.fk_all(QT)[6]) @ TC
cmd, DZ = sys.argv[1], float(sys.argv[2]); frames = sys.argv[3].split(',') if len(sys.argv) > 3 else []
rospy.init_node('raise_tool', anonymous=True)
m = rospy.wait_for_message('/ur/joint_states', JointState, 3); d = dict(zip(m.name, m.position)); q0 = np.array([d[n] for n in JN])
K = np.array(rospy.wait_for_message('/camera/color/camera_info', CameraInfo, 5).K).reshape(3, 3)


def pts(q):
    F = A.fk_all(np.array(q)); p = [M[:3, 3] for M in F]
    return np.array([a + t * (b - a) for a, b in zip(p[1:-1], p[2:]) for t in np.linspace(0, 1, 10)] + [(F[6] @ CO)[:3, 3]])


def cloud(Dm, R, P, q):
    Dm = Dm[::2, ::2].astype(float) * 0.001; vv, uu = np.mgrid[0:480:2, 0:640:2]; mm = (Dm > 0.15) & (Dm < 3.0) & (vv >= 8) & (vv < 472) & (uu >= 8) & (uu < 632); z = Dm[mm]
    Q = np.stack([(uu[mm] - K[0, 2]) * z / K[0, 0], (vv[mm] - K[1, 2]) * z / K[1, 1], z], 1) @ R.T + P
    return Q[cKDTree(pts(q)).query(Q)[0] > 0.08]


dm = rospy.wait_for_message('/camera/aligned_depth_to_color/image_raw', Image, 5); T0 = A.fk_all(q0)[6] @ CO
C = [cloud(np.frombuffer(dm.data, np.uint16).reshape(480, 640), T0[:3, :3], T0[:3, 3], q0)]
for f in frames:
    mf = json.load(open(f'{FR}/{f}.json')); df = dict(zip(mf['joint_names'], mf['q'])); qf = np.array([df[n] for n in JN])
    R, P = (np.array(mf['cam_R']), np.array(mf['cam_P'])) if 'cam_R' in mf else (CAM_R, CAM_P)
    C.append(cloud(cv2.imread(f'{FR}/{f}_depth.png', -1), R, P, qf))
C = np.vstack(C); nb = cKDTree(C).query_ball_point(C, 0.03, return_length=True); C = C[nb >= 5]; tree = cKDTree(C)
Tt = A.fk(q0); qs = [q0]; q = q0.copy(); n = max(2, int(abs(DZ) / 0.02))
for k in range(1, n + 1):
    T = Tt.copy(); T[2, 3] += DZ * k / n; T[0, 3] += float(os.environ.get('DX', '0')) * k / n; r = A.ik(T, [q], iters=150)   # DX: also move back (-) / forward (+)
    if r is None: raise SystemExit(f'no IK at {DZ * k / n:.3f} m up')
    qn = np.array(r[0], float)
    for i in range(6): qn[i] = q[i] + math.atan2(math.sin(qn[i] - q[i]), math.cos(qn[i] - q[i]))
    if np.abs(qn - q).max() > math.radians(15): raise SystemExit(f'IK jump {np.degrees(np.abs(qn - q).max()):.0f} deg at step {k}')
    qs.append(qn); q = qn
worst = 9.0; start = min(tree.query(p)[0] for p in pts(q0))
for qa, qb in zip(qs[:-1], qs[1:]):
    for s in np.linspace(0, 1, 5):
        for p in pts(qa + s * (qb - qa)):
            x, y, z = p
            b = 'behind' if x < -0.10 else 'chassis' if (abs(x) < 0.55 and abs(y) < 0.39 and z < 0.30) else 'UR cabinet' if (-0.55 < x < 0.10 and abs(y) < 0.35 and z < 0.48) else 'floor' if z < FB + 0.05 else None
            if b: raise SystemExit(f'path hits the {b}')
            worst = min(worst, tree.query(p)[0])
tip0, tip1 = A.fk(q0)[:3, 3], A.fk(qs[-1])[:3, 3]; end = min(tree.query(p)[0] for p in pts(qs[-1]))
print(f'tip {np.round(tip0, 3).tolist()} -> {np.round(tip1, 3).tolist()} (h {tip0[2] - FB:.2f} -> {tip1[2] - FB:.2f} m); joint change deg {np.round(np.degrees(qs[-1] - q0), 1).tolist()}')
print(f'clearance now {start:.3f} m, path min {worst:.3f} m, at the end {end:.3f} m')
ok = worst >= min(CLEAR, start - 0.005); print('OK' if ok else 'TOO CLOSE')
if cmd == 'run' and ok:
    cl = actionlib.SimpleActionClient('/ur/ur_arm_scaled_pos_joint_traj_controller/follow_joint_trajectory', FollowJointTrajectoryAction); cl.wait_for_server(rospy.Duration(5))
    g = FollowJointTrajectoryGoal(); g.trajectory.joint_names = JN; t = 0.0
    for qa, qb in zip(qs[:-1], qs[1:]):
        t += max(0.6, float(np.abs(qb - qa).max()) / 0.15); p = JointTrajectoryPoint(); p.positions = list(map(float, qb)); p.velocities = [0.0] * 6; p.time_from_start = rospy.Duration(t); g.trajectory.points.append(p)
    cl.send_goal(g); cl.wait_for_result(rospy.Duration(t + 20)); print('move state', cl.get_state())

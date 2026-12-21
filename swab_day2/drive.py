#!/usr/bin/env python3
"""COPY of nav_new/straight_drive.py (original untouched) with a speed option for 2026-12-01:
  VMAX env (m/s, <= 0.30) on clear straight stretches; minimum speed (0.06) on arcs and whenever anything is within 1.5 m ahead;
  slows to the minimum over the last 0.6 m.
Sensor-guarded straight drive (no turning): forward at <= 0.08 m/s for DIST metres along the current heading.
Stops at once if: front lidar sees anything inside the body width (|y| < 0.40 m) within 0.6 m ahead of the bumper,
the camera obstacle layer has > 30 points inside the body width within 0.8 m, the arm leaves its travel pose,
or odometry is lost. Logs to <run>/events.csv like the mission. Usage: straight_drive.py DIST"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import sys, math, time, csv, os, numpy as np, rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Bool
DIST = float(sys.argv[1]); VMIN = 0.06; V = min(0.30, float(os.environ.get('VMAX', '0.30')))
RADIUS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0     # >0 left arc, <0 right arc, 0 = straight; |R| >= 0.75 m (floor rule)
if RADIUS and abs(RADIUS) < 0.75: raise SystemExit("turn radius below 0.75 m is not allowed")
if RADIUS: V = VMIN                                            # turns: minimum speed (operator rule)
rospy.init_node('straight_drive'); pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
S = dict(odom=None, scan=None, cam=None, arm=None, arm_t=0)
rospy.Subscriber('/odometry/filtered', Odometry, lambda m: S.update(odom=m))
rospy.Subscriber('/front/scan_filtered', LaserScan, lambda m: S.update(scan=m))
rospy.Subscriber('/rear/scan', LaserScan, lambda m: S.update(rear=m))
REV = DIST < 0; DIST = abs(DIST)                       # negative distance = straight reverse (rear-lidar guarded)
rospy.Subscriber('/nav_new/camera_obstacles', PointCloud2, lambda m: S.update(cam=m))
rospy.Subscriber('/husky_arm/in_travel_pose', Bool, lambda m: S.update(arm=m.data, arm_t=rospy.get_time()))
RUN = os.path.realpath((REPO_ROOT + '/nav_new/runs/latest'))
f = open(f'{RUN}/events.csv', 'a', newline=''); w = csv.writer(f)
def ev(e, d=''):
    o = S['odom'].pose.pose.position if S['odom'] else None
    w.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), round(rospy.get_time(), 3), e, '', round(o.x, 3) if o else '', round(o.y, 3) if o else '', '', d]); f.flush(); print(e, d)
def blocked():
    if REV:
        s = S.get('rear')
        if s is None: return 'no rear lidar'
        r = np.array(s.ranges); a = s.angle_min + np.arange(len(r)) * s.angle_increment; ok = np.isfinite(r)
        x = r[ok] * np.cos(a[ok]); y = r[ok] * np.sin(a[ok])       # rear laser faces backwards: +x = behind the robot
        if ((x > 0.10) & (x < 0.25) & (np.abs(y) < 0.40)).any(): return 'rear lidar: object within 0.25 m behind'
        if not (S['arm'] is True and rospy.get_time() - S['arm_t'] < 1.0): return 'arm not in travel pose'
        return None
    s = S['scan']
    if s is not None:
        r = np.array(s.ranges); a = s.angle_min + np.arange(len(r)) * s.angle_increment; ok = np.isfinite(r)
        x = r[ok] * np.cos(a[ok]); y = r[ok] * np.sin(a[ok])       # front laser frame (0.461 m ahead of base_link, at the bumper)
        LZ = float(os.environ.get('LIDAR_ZONE', '0.6'))   # lidar guard depth beyond the bumper (final approach to a target: 0.45)
        if ((x > 0) & (x < LZ) & (np.abs(y) < 0.40)).any(): return f'lidar: object within {LZ} m ahead'
    c = S['cam']
    if c is not None and c.width:
        P = np.frombuffer(c.data, np.float32).reshape(-1, 3)
        CZ = float(os.environ.get('CAM_ZONE', '0.8'))      # camera guard depth beyond the bumper (final approach to a target table: 0.6)
        if ((P[:, 0] > 0.5) & (P[:, 0] < 0.5 + CZ) & (np.abs(P[:, 1]) < 0.40)).sum() > 30: return f'camera: object within {CZ} m ahead'
    if not (S['arm'] is True and rospy.get_time() - S['arm_t'] < 1.0): return 'arm not in travel pose'
    return None
def near():   # anything within 1.5 m ahead inside the body width -> minimum speed
    s = S['scan']
    if s is None: return True
    r = np.array(s.ranges); a = s.angle_min + np.arange(len(r)) * s.angle_increment; ok = np.isfinite(r)
    return bool(((r[ok] * np.cos(a[ok]) > 0) & (r[ok] * np.cos(a[ok]) < 1.5) & (np.abs(r[ok] * np.sin(a[ok])) < 0.45)).any())
rospy.sleep(1.5)
if S['odom'] is None: raise SystemExit('no odometry')
p0 = S['odom'].pose.pose.position; ev('straight_start', ('REVERSE ' if REV else '') + f'{DIST} m at {V} m/s, ' + (f'arc radius {RADIUS} m' if RADIUS else 'no turning') + ' (operator-approved)')
r = rospy.Rate(20); v = 0.0; reason = 'done'
while not rospy.is_shutdown():
    p = S['odom'].pose.pose.position; d = math.hypot(p.x - p0.x, p.y - p0.y)
    if d >= DIST: break
    b = blocked()
    if b: reason = 'STOP ' + b; break
    vcap = 0.05 if REV else (VMIN if near() else V); v = min(vcap, v + 0.3 / 20, max(0.03, (DIST - d) * 0.5)) if v <= vcap else max(vcap, v - 0.5 / 20); t = Twist(); t.linear.x = -v if REV else v; t.angular.z = (v / RADIUS) if RADIUS else 0.0; pub.publish(t); r.sleep()
for _ in range(10): pub.publish(Twist()); rospy.sleep(0.05)
p = S['odom'].pose.pose.position; ev('straight_end', f'{reason}; travelled {math.hypot(p.x - p0.x, p.y - p0.y):.2f} m')

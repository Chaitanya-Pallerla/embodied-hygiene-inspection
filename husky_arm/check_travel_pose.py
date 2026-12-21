#!/usr/bin/env python3
"""Read-only safety gate: is the UR5e in the saved travel pose (poses/travel_pose.yaml)?

The Husky must only drive while this returns OK. Nothing is commanded: the script only
subscribes to /ur/joint_states.

  ./check_travel_pose.py            one check; exit code 0 = in travel pose, 1 = not, 2 = no arm data
  ./check_travel_pose.py --watch    keep checking and publish std_msgs/Bool on /husky_arm/in_travel_pose (5 Hz)
  ./check_travel_pose.py --tol 1.0  per-joint tolerance in degrees (default 2.0)

Joint angles are compared directly, without wrapping by 360 deg: on a UR a joint that is
360 deg off is a different cable state, so it does not count as the same pose.
"""
import argparse, math, os, sys, time
import yaml, rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

HERE = os.path.dirname(os.path.abspath(__file__))
P = yaml.safe_load(open(os.path.join(HERE, 'poses', 'travel_pose.yaml')))
TARGET = dict(zip(P['joint_names'], P['positions_rad']))

ap = argparse.ArgumentParser()
ap.add_argument('--tol', type=float, default=2.0, help='per-joint tolerance, degrees')
ap.add_argument('--still', type=float, default=0.01, help='max joint speed counted as stopped, rad/s')
ap.add_argument('--watch', action='store_true')
a = ap.parse_args(rospy.myargv()[1:])

last = {'msg': None, 't': 0.0}
def cb(m): last['msg'] = m; last['t'] = time.time()


def evaluate():
    m = last['msg']
    if m is None or time.time() - last['t'] > 1.0:
        return None, 'no arm data on /ur/joint_states (is the UR driver running?)'
    pos, vel = dict(zip(m.name, m.position)), dict(zip(m.name, m.velocity or [0.0] * len(m.name)))
    rows, ok = [], True
    for n, tgt in TARGET.items():
        if n not in pos: return None, f'joint {n} missing from /ur/joint_states'
        err = math.degrees(pos[n] - tgt); moving = abs(vel.get(n, 0.0)) > a.still
        good = abs(err) <= a.tol and not moving; ok &= good
        rows.append(f"  {'ok ' if good else 'BAD'} {n.replace('ur_arm_', ''):22s} now {math.degrees(pos[n]):9.2f}  "
                    f"travel {math.degrees(tgt):9.2f}  diff {err:+7.2f} deg{'  (moving)' if moving else ''}")
    return ok, '\n'.join(rows)


rospy.init_node('check_travel_pose', anonymous=not a.watch, disable_signals=not a.watch)
rospy.Subscriber('/ur/joint_states', JointState, cb)

if not a.watch:
    t0 = time.time()
    while last['msg'] is None and time.time() - t0 < 5: time.sleep(0.05)
    ok, txt = evaluate()
    if ok is None: print('NO DATA:', txt); sys.exit(2)
    print(txt)
    print(f"\n{'IN TRAVEL POSE - safe to drive' if ok else 'NOT IN TRAVEL POSE - do not drive'} (tolerance {a.tol} deg)")
    sys.exit(0 if ok else 1)

pub = rospy.Publisher('/husky_arm/in_travel_pose', Bool, queue_size=1, latch=True)
prev, r = 'start', rospy.Rate(5)
while not rospy.is_shutdown():
    ok, txt = evaluate()
    pub.publish(Bool(bool(ok)))
    state = 'no data' if ok is None else ('in travel pose' if ok else 'NOT in travel pose')
    if state != prev: rospy.loginfo('arm: %s', state if ok is not False else state + '\n' + txt); prev = state
    r.sleep()

#!/usr/bin/env python3
"""Last safety layer between the planner and the Husky (move_base -> this -> /cmd_vel -> twist_mux).

Hard rules (the floor friction is very high; spinning shakes the Husky + UR5e and can damage the motors):
  * NO in-place rotation: if forward speed < V_TURN_MIN the turn rate is forced to 0
  * turning radius >= R_MIN (|wz| <= vx / R_MIN) and |wz| <= W_MAX
  * forward only (no reversing), vx <= V_MAX
  * soft acceleration limits on both vx and wz
  * only drives while ARMED (the mission arms it) AND the UR5e is in its travel pose
    (/husky_arm/in_travel_pose == true, fresh); otherwise it ramps to a stop
  * raw command older than 0.5 s -> ramp to a stop
The joystick (twist_mux priority 10) always overrides this (priority 1).
Every clipped command is counted and published on /loop_mission/guard_state for the evaluation logs.
"""
import json, rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, String

V_MAX, V_TURN_MIN = 0.30, 0.06      # m/s
W_MAX, R_MIN = 0.20, 0.75           # rad/s, m
A_V, A_W = 0.30, 0.40               # m/s^2, rad/s^2 (normal)
A_V_STOP = 0.50                     # m/s^2 when stopping for a safety reason
RATE = 20.0

rospy.init_node('cmd_vel_guard')
pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
st_pub = rospy.Publisher('/loop_mission/guard_state', String, queue_size=1)
S = dict(raw=None, raw_t=0.0, armed=False, arm_pose=None, arm_t=0.0)
C = dict(spin_blocked=0, radius_limited=0, wmax_limited=0, vmax_limited=0, reverse_blocked=0, stops_arm=0, stops_disarmed=0)
rospy.Subscriber('/loop_mission/cmd_vel_raw', Twist, lambda m: S.update(raw=m, raw_t=rospy.get_time()))
rospy.Subscriber('/loop_mission/armed', Bool, lambda m: S.update(armed=m.data))
rospy.Subscriber('/husky_arm/in_travel_pose', Bool, lambda m: S.update(arm_pose=m.data, arm_t=rospy.get_time()))

vx = wz = 0.0; was_driving = False; last_reason = ''; dt = 1.0 / RATE; r = rospy.Rate(RATE)
while not rospy.is_shutdown():
    now = rospy.get_time()
    arm_ok = S['arm_pose'] is True and now - S['arm_t'] < 1.0
    fresh = S['raw'] is not None and now - S['raw_t'] < 0.5
    reason = 'ok'
    if not S['armed']: reason = 'disarmed'
    elif not arm_ok: reason = 'arm not in travel pose' if S['arm_pose'] is False else 'no arm data'
    elif not fresh: reason = 'no planner command'
    if reason == 'ok':
        tv, tw = S['raw'].linear.x, S['raw'].angular.z
        if tv < 0: tv = 0.0; C['reverse_blocked'] += 1
        if tv > V_MAX: tv = V_MAX; C['vmax_limited'] += 1
        a_v = A_V
    else:
        tv, tw, a_v = 0.0, 0.0, A_V_STOP
        if was_driving and reason == 'arm not in travel pose': C['stops_arm'] += 1
        if was_driving and reason == 'disarmed': C['stops_disarmed'] += 1
    vx += max(-a_v * dt, min(a_v * dt, tv - vx))
    # turning limits are applied to the ACTUAL forward speed after ramping
    if vx < V_TURN_MIN:
        if abs(tw) > 1e-3: C['spin_blocked'] += 1
        tw = 0.0
    else:
        lim = min(W_MAX, vx / R_MIN)
        if abs(tw) > lim:
            C['radius_limited' if vx / R_MIN < W_MAX else 'wmax_limited'] += 1
            tw = max(-lim, min(lim, tw))
    wz += max(-A_W * dt, min(A_W * dt, tw - wz))
    if vx < V_TURN_MIN: wz = 0.0                      # final hard rule, no exceptions
    else: wz = max(-min(W_MAX, vx / R_MIN), min(min(W_MAX, vx / R_MIN), wz))
    driving = vx > 1e-3
    if driving or was_driving:                           # publish only while moving or bringing to a stop,
        t = Twist(); t.linear.x = vx; t.angular.z = wz   # so the joystick/teleop is never blocked when idle
        pub.publish(t)
    was_driving = driving
    if reason != last_reason: rospy.loginfo('[guard] %s', reason); last_reason = reason
    st_pub.publish(String(json.dumps(dict(state=reason, vx=round(vx, 3), wz=round(wz, 3), **C))))
    r.sleep()

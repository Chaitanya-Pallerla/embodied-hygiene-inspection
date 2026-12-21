#!/usr/bin/env python3
"""Loop mission on the original plant map (no in-place rotation, gentle turns).

Waits for, in order:
  1. move_base
  2. localization on the OLD map (/rtabmap/localization_pose from the localization instance)
  3. the UR5e in travel pose (/husky_arm/in_travel_pose == true)
  4. an explicit GO from the user (/loop_mission/go, std_msgs/Empty  -> ./go.sh)
Then:
  * picks the waypoint ahead of the robot AND the loop direction that matches the robot's current
    heading (forward or reversed loop), so the robot never has to turn around on the spot
  * sends the waypoints one after another; the next goal is sent when the robot is within SWITCH_R
    of the current one, so it keeps rolling instead of stopping at every waypoint
  * move_base re-plans every 2 s and the local costmap avoids new objects (dynamic obstacle avoidance)
  * a failed waypoint: clear costmaps + retry once, then skip it; MAX_SKIPS in a row -> safe stop
  * arms cmd_vel_guard only while running; disarms on finish/stop/shutdown
Logs every event to <run_dir>/events.csv and /loop_mission/events (for evaluation).
Stop at any time: ./stop.sh  (or joystick, which always overrides).
"""
import csv, json, math, os, time, yaml, rospy, actionlib, tf2_ros
from actionlib_msgs.msg import GoalStatus
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from geometry_msgs.msg import PoseWithCovarianceStamped
from rtabmap_msgs.msg import Info
from std_msgs.msg import Bool, Empty, String
from std_srvs.srv import Empty as EmptySrv

rospy.init_node('loop_mission')
HERE = os.path.dirname(os.path.abspath(__file__))
WP_FILE = rospy.get_param('/loop_mission/waypoints', os.path.join(HERE, 'config', 'waypoints_loop.yaml'))
RUN_DIR = rospy.get_param('/loop_mission/run_dir', os.path.join(HERE, 'runs', 'manual'))
LOOPS = int(rospy.get_param('/loop_mission/loops', 1))
ONE_WAY = bool(rospy.get_param('/loop_mission/one_way', False))   # drive the list once, in order, to its last pose (e.g. a swab pose)
SWITCH_R, AHEAD_DEG, SEARCH_R, MAX_SKIPS, GOAL_TIMEOUT = 0.8, 60.0, 6.0, 2, 120.0

os.makedirs(RUN_DIR, exist_ok=True)
WPS = yaml.safe_load(open(WP_FILE))['waypoints']
tfb = tf2_ros.Buffer(); tf2_ros.TransformListener(tfb)
armed_pub = rospy.Publisher('/loop_mission/armed', Bool, queue_size=1, latch=True)
status_pub = rospy.Publisher('/mission/status', String, queue_size=10)
ev_pub = rospy.Publisher('/loop_mission/events', String, queue_size=50)
S = dict(manual=False, loc=None, loc_t=-1e9, matches=0, arm=None, arm_t=0.0, go=False, stop=False)
# REAL localization only: an accepted loop closure / proximity match against the old map.
# (/rtabmap/localization_pose is also published from the pose saved in the database, so it proves nothing.)
def info_cb(m):
    if m.loopClosureId > 0 or m.proximityDetectionId > 0:
        S.update(loc=m, loc_t=rospy.get_time(), matches=S['matches'] + 1)
        rospy.loginfo('[mission] old-map match accepted (loop %d, proximity %d) - total %d', m.loopClosureId, m.proximityDetectionId, S['matches'])
rospy.Subscriber('/rtabmap/info', Info, info_cb)
# operator accepts the current pose (set with RViz 2D Pose Estimate) as localization; logged as 'manual'
rospy.Subscriber('/loop_mission/confirm_localization', Empty, lambda m: S.update(manual=True))
def localized(): return S['manual'] or rospy.get_time() - S['loc_t'] < LOC_FRESH
LOC_FRESH = 60.0   # s: an accepted match must be this recent when the mission starts
rospy.Subscriber('/husky_arm/in_travel_pose', Bool, lambda m: S.update(arm=m.data, arm_t=rospy.get_time()))
rospy.Subscriber('/loop_mission/go', Empty, lambda m: S.update(go=True))
rospy.Subscriber('/loop_mission/stop', Empty, lambda m: S.update(stop=True))
ev_f = open(os.path.join(RUN_DIR, 'events.csv'), 'a', newline=''); ev_w = csv.writer(ev_f)
if ev_f.tell() == 0: ev_w.writerow(['wall_time', 'ros_time', 'event', 'wp', 'x', 'y', 'yaw_deg', 'detail'])


def pose():
    try:
        t = tfb.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(1.0)).transform
        q = t.rotation
        return t.translation.x, t.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    except Exception:
        return None


def event(name, wp='', detail=''):
    p = pose() or (float('nan'),) * 3
    row = [time.strftime('%Y-%m-%d %H:%M:%S'), round(rospy.get_time(), 3), name, wp,
           round(p[0], 3), round(p[1], 3), round(math.degrees(p[2]), 1), detail]
    ev_w.writerow(row); ev_f.flush(); ev_pub.publish(String(json.dumps(row)))
    status_pub.publish(String(f'{name} {wp} {detail}'.strip())); rospy.loginfo('[mission] %s %s %s', name, wp, detail)


def wait_for(cond, what, period=1.0):
    t0 = time.time(); said = False
    while not rospy.is_shutdown() and not S['stop'] and not cond():
        if not said or time.time() - t0 > 15: event('waiting', detail=what); said = True; t0 = time.time()
        rospy.sleep(period)
    return not (rospy.is_shutdown() or S['stop'])


def ang(a): return math.atan2(math.sin(a), math.cos(a))


def plan_order(p):
    """waypoint order starting ahead of the robot, in the loop direction matching its heading."""
    best = None
    for direction in (+1, -1):
        for w in WPS:
            dx, dy = w['x'] - p[0], w['y'] - p[1]; d = math.hypot(dx, dy)
            heading = w['yaw'] if direction > 0 else ang(w['yaw'] + math.pi)
            if d > SEARCH_R or d < 0.5: continue
            if abs(math.degrees(ang(math.atan2(dy, dx) - p[2]))) > AHEAD_DEG: continue      # waypoint is in front
            if abs(math.degrees(ang(heading - p[2]))) > AHEAD_DEG: continue                # route runs our way
            if best is None or d < best[0]: best = (d, direction, w['id'])
    if best is None: return None, None
    _, direction, start = best; n = len(WPS)
    if ONE_WAY:
        if direction < 0: return None, None                                                   # one-way lists are driven forward only
        return direction, WPS[[w['id'] for w in WPS].index(start):]
    order = [WPS[(start + direction * k) % n] for k in range(n)] * LOOPS + [WPS[start]]      # close the loop
    return direction, order


def goal_of(w, direction):
    yaw = w['yaw'] if direction > 0 else ang(w['yaw'] + math.pi)
    g = MoveBaseGoal(); g.target_pose.header.frame_id = 'map'; g.target_pose.header.stamp = rospy.Time.now()
    g.target_pose.pose.position.x, g.target_pose.pose.position.y = w['x'], w['y']
    g.target_pose.pose.orientation.z, g.target_pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return g


def clear_costmaps():
    try: rospy.ServiceProxy('/move_base/clear_costmaps', EmptySrv)()
    except Exception as e: rospy.logwarn('clear_costmaps failed: %s', e)


def shutdown():
    armed_pub.publish(Bool(False))
    try: client.cancel_all_goals()
    except Exception: pass
    event('disarmed_on_exit'); ev_f.close()


client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
armed_pub.publish(Bool(False))
rospy.on_shutdown(shutdown)
event('started', detail=f'{len(WPS)} waypoints from {WP_FILE}, loops={LOOPS}')
if not wait_for(lambda: client.wait_for_server(rospy.Duration(1)), 'move_base'): raise SystemExit
if not wait_for(lambda: localized() and pose() is not None, 'REAL localization on the old map: set 2D Pose Estimate in RViz where the robot is'): raise SystemExit
event('localized', detail=('MANUAL operator confirmation of the RViz pose' if S['manual'] and S['matches'] == 0 else f"{S['matches']} accepted old-map matches"))
if not wait_for(lambda: S['arm'] is True and rospy.get_time() - S['arm_t'] < 1.0, 'arm in travel pose (External Control playing?)'): raise SystemExit
if not wait_for(lambda: S['go'], 'GO command (./go.sh)'): raise SystemExit
if not localized():
    if not wait_for(localized, 'fresh old-map match before driving'): raise SystemExit

p = pose(); direction, order = plan_order(p)
if order is None:
    event('refused', detail='no waypoint ahead with the loop running the same way as the robot faces; '
                            'drive the robot onto the route by joystick, facing along it, then ./go.sh again')
    raise SystemExit
event('plan', detail=f"direction {'forward' if direction > 0 else 'reversed'}, start wp{order[0]['id']}, {len(order)} goals")
armed_pub.publish(Bool(True)); event('armed')

skips = 0; k = 0
while k < len(order) and not rospy.is_shutdown() and not S['stop']:
    w = order[k]; last = k == len(order) - 1
    if last and ONE_WAY:
        try:
            import dynamic_reconfigure.client
            dynamic_reconfigure.client.Client('/move_base/DWAPlannerROS', timeout=5).update_configuration({'xy_goal_tolerance': 0.12})
            event('final_tolerance', f"wp{w['id']}", 'xy 0.12 m')
        except Exception as e: event('final_tolerance_failed', detail=str(e))
    for attempt in (1, 2):
        client.send_goal(goal_of(w, direction)); t0 = time.time(); event('goal_sent', f"wp{w['id']}", f'attempt {attempt}')
        result = None
        while not rospy.is_shutdown() and not S['stop']:
            st = client.get_state(); p = pose()
            if p and not last and math.hypot(w['x'] - p[0], w['y'] - p[1]) < SWITCH_R: result = 'passed'; break
            if st == GoalStatus.SUCCEEDED: result = 'reached'; break
            if st in (GoalStatus.ABORTED, GoalStatus.REJECTED, GoalStatus.LOST): result = 'failed'; break
            if time.time() - t0 > GOAL_TIMEOUT: client.cancel_goal(); result = 'timeout'; break
            rospy.sleep(0.1)
        if result in ('passed', 'reached'):
            event(result, f"wp{w['id']}", f'{time.time() - t0:.1f}s'); skips = 0; break
        if S['stop'] or rospy.is_shutdown(): break
        event(result or 'stopped', f"wp{w['id']}", f'attempt {attempt}')
        clear_costmaps()
    else:
        skips += 1; event('skipped', f"wp{w['id']}", f'{skips} in a row')
        if skips >= MAX_SKIPS: event('safe_stop', detail=f'{MAX_SKIPS} waypoints in a row failed'); break
    k += 1

armed_pub.publish(Bool(False)); client.cancel_all_goals()
event('finished' if k >= len(order) else 'stopped', detail=f'{k}/{len(order)} goals')

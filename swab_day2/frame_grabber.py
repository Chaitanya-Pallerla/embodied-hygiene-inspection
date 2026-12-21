#!/usr/bin/env python3
"""Every PERIOD s (default 20) save the camera view for swab-spot selection (2026-12-01).

<day>/frames/f<NNN>_raw.jpg     RGB as seen
<day>/frames/f<NNN>.jpg         RGB with an 80 px pixel grid (what Claude looks at to pick a swab spot)
<day>/frames/f<NNN>_depth.png   aligned depth (uint16 mm)
<day>/frames/f<NNN>.json        time, map pose of base_link, arm joints, in-travel-pose flag
The camera rides on the arm; in the travel pose its calibrated pose in base_link is CAM_R / CAM_P (spot_tools.py).
Usage: frame_grabber.py [PERIOD]        (also: frame_grabber.py once  -> a single frame now)
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, json, time, math, numpy as np, cv2, rospy, tf2_ros
from sensor_msgs.msg import CompressedImage, Image, JointState, CameraInfo
from std_msgs.msg import Bool

DAY = (REPO_ROOT + '/swab_day2/' + time.strftime('%Y-%m-%d')); FR = f'{DAY}/frames'; os.makedirs(FR, exist_ok=True)
ONCE = len(sys.argv) > 1 and sys.argv[1] == 'once'; PERIOD = 20.0 if ONCE or len(sys.argv) < 2 else float(sys.argv[1])
rospy.init_node('frame_grabber', anonymous=True); tfb = tf2_ros.Buffer(); tf2_ros.TransformListener(tfb)
S = dict(travel=None, travel_t=0)
rospy.Subscriber('/husky_arm/in_travel_pose', Bool, lambda m: S.update(travel=m.data, travel_t=rospy.get_time()))
K = list(rospy.wait_for_message('/camera/color/camera_info', CameraInfo, 10).K)
rospy.sleep(1.0)


def nxt():
    n = [int(f[1:4]) for f in os.listdir(FR) if f.startswith('f') and f.endswith('.json')]; return max(n) + 1 if n else 1


def grab():
    t0 = time.time()
    rgb = rospy.wait_for_message('/camera/color/image_raw/compressed', CompressedImage, 5)
    d = rospy.wait_for_message('/camera/aligned_depth_to_color/image_raw', Image, 5)
    js = rospy.wait_for_message('/ur/joint_states', JointState, 3)
    im = cv2.imdecode(np.frombuffer(rgb.data, np.uint8), 1); D = np.frombuffer(d.data, np.uint16).reshape(d.height, d.width).copy()
    try:
        t = tfb.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(1)).transform; q = t.rotation
        pose = [t.translation.x, t.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))]
    except Exception: pose = None
    n = nxt(); b = f'{FR}/f{n:03d}'
    cv2.imwrite(b + '_raw.jpg', im); cv2.imwrite(b + '_depth.png', D)
    g = im.copy()
    for gx in range(0, 640, 80): cv2.line(g, (gx, 0), (gx, 480), (90, 90, 90), 1); cv2.putText(g, str(gx), (gx + 2, 470), 0, 0.4, (255, 255, 255), 1)
    for gy in range(0, 480, 80): cv2.line(g, (0, gy), (640, gy), (90, 90, 90), 1); cv2.putText(g, str(gy), (2, gy + 12), 0, 0.4, (255, 255, 255), 1)
    cv2.putText(g, f'f{n:03d}', (560, 24), 0, 0.6, (0, 255, 255), 2); cv2.imwrite(b + '.jpg', g)
    travel = bool(S['travel']) and rospy.get_time() - S['travel_t'] < 2.0
    json.dump(dict(frame=n, t=time.time(), stamp=rgb.header.stamp.to_sec(), base_pose_map=pose, q=list(js.position), joint_names=list(js.name),
                   in_travel_pose=travel, K=K, grab_ms=round(1000 * (time.time() - t0), 1)), open(b + '.json', 'w'), indent=1)
    print(f'f{n:03d}', 'pose', None if pose is None else [round(v, 3) for v in pose], 'travel' if travel else 'ARM NOT IN TRAVEL POSE', flush=True)


if ONCE: grab()
else:
    while not rospy.is_shutdown():
        try: grab()
        except Exception as e: print('grab failed:', e, flush=True)
        rospy.sleep(PERIOD)

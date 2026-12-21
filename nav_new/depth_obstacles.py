#!/usr/bin/env python3
"""Camera obstacle layer for move_base (new file). Live depth -> obstacle points in base_link.

Why: the existing local costmap only used the 2D front lidar, so anything above/below the scan plane
(table tops, cart frames, hanging hoses, low bins) was invisible to obstacle avoidance.

Uses the TILT-CORRECTED camera mount measured from the floor on 2026-11-30
(export_2026-11-30_new/camera_tilt_correction.txt: pitch 5.16 deg down, roll -0.64 deg, 0.853 m above floor),
so the floor is not mistaken for an obstacle at distance.

Publishes (5 Hz, base_link):
  /nav_new/camera_obstacles  points 0.12-1.6 m above the floor   (marking)
  /nav_new/camera_floor      floor points (clearing only, so removed objects disappear from the costmap)
Ignores depth closer than 0.45 m (the swab/tool on the arm is 0.24-0.31 m from the camera) and beyond 4 m.
"""
import numpy as np, rospy, struct
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from scipy.spatial.transform import Rotation as R

CAM_XYZ = np.array([0.35, 0.145, 0.89])           # optical origin in base_link (as exported)
FLOOR_Z = 0.89 - 0.853                             # floor height in base_link (camera 0.853 m above floor)
MIN_D, MAX_D, STEP = 0.60, 4.0, 4                  # m: < 0.60 m is the robot itself (swab 0.24-0.31 m, arm tool holder ~0.49 m from the camera); lidar covers the near zone
OB_LO, OB_HI = 0.12, 1.0                           # obstacle band above the floor: robot incl. arm in travel pose + camera mast is ~0.9 m tall; overhead shackle tips (1.12+ m) are passed underneath
# base_link <- optical rotation: level mount + measured correction (camera_link rpy -0.64, +5.16, -0.03 deg)
R_LINK = R.from_euler('xyz', np.radians([-0.64, 5.16, -0.03]))
R_OPT = R.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])
ROT = (R_LINK * R_OPT).as_matrix()

rospy.init_node('depth_obstacles')
pub_ob = rospy.Publisher('/nav_new/camera_obstacles', PointCloud2, queue_size=1)
pub_fl = rospy.Publisher('/nav_new/camera_floor', PointCloud2, queue_size=1)
K = rospy.wait_for_message('/camera/color/camera_info', CameraInfo, 15).K
fx, fy, cx, cy = K[0], K[4], K[2], K[5]
FIELDS = [PointField('x', 0, 7, 1), PointField('y', 4, 7, 1), PointField('z', 8, 7, 1)]
last = [0.0]


def cloud(P, stamp):
    m = PointCloud2(); m.header.frame_id = 'base_link'; m.header.stamp = stamp
    m.height, m.width = 1, len(P); m.fields = FIELDS; m.is_bigendian = False
    m.point_step, m.row_step = 12, 12 * len(P); m.is_dense = True; m.data = P.astype(np.float32).tobytes()
    return m


def cb(img):
    if (img.header.stamp.to_sec() - last[0]) < 0.2: return          # 5 Hz
    last[0] = img.header.stamp.to_sec()
    d = np.frombuffer(img.data, np.uint16).reshape(img.height, img.width)[::STEP, ::STEP].astype(np.float32) * 0.001
    v, u = np.mgrid[0:img.height:STEP, 0:img.width:STEP]
    m = (d > MIN_D) & (d < MAX_D); z = d[m]
    pc = np.stack([(u[m] - cx) * z / fx, (v[m] - cy) * z / fy, z], 1)
    P = pc @ ROT.T + CAM_XYZ
    h = P[:, 2] - FLOOR_Z
    # floors here slope up to ~0.3 m toward drains/walls: obstacles only >= 0.25 m above the floor and within 2.5 m
    # (the front lidar at 0.19 m covers low objects); floor clearing uses a +-0.12 m band so sloped floor clears old marks
    rng = np.hypot(P[:, 0], P[:, 1])
    pub_ob.publish(cloud(P[(h > 0.25) & (h < OB_HI) & (rng < 2.5)], img.header.stamp))
    pub_fl.publish(cloud(P[np.abs(h) < 0.12][::2], img.header.stamp))


rospy.Subscriber('/camera/aligned_depth_to_color/image_raw', Image, cb, queue_size=1, buff_size=2 ** 24)
rospy.loginfo('depth_obstacles: tilt-corrected camera, floor at base_link z=%.3f', FLOOR_Z)
rospy.spin()

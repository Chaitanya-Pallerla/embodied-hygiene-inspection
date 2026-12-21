#!/bin/bash
# After a restart: tell the localization where the robot was (config/last_pose.json), like RViz 2D Pose Estimate.
REPO_ROOT="${SWAB_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"; export REPO_ROOT
source /opt/ros/noetic/setup.bash; source "${ROBOT_ENV:-$REPO_ROOT/robot_env.bash}"   # ROS_MASTER_URI / ROS_IP, see robot_env.example.bash
python3 - <<'PY'
import json, rospy
from geometry_msgs.msg import PoseWithCovarianceStamped
d=json.load(open(''+__import__('os').environ['REPO_ROOT']+'/nav_new/config/last_pose.json'))
rospy.init_node('send_last_pose',anonymous=True); pub=rospy.Publisher('/rtabmap/initialpose',PoseWithCovarianceStamped,queue_size=1,latch=True); rospy.sleep(1.0)
m=PoseWithCovarianceStamped(); m.header.frame_id='map'; m.header.stamp=rospy.Time.now()
m.pose.pose.position.x,m.pose.pose.position.y=d['x'],d['y']; m.pose.pose.orientation.z,m.pose.pose.orientation.w=d['qz'],d['qw']
m.pose.covariance[0]=m.pose.covariance[7]=0.05; m.pose.covariance[35]=0.03
pub.publish(m); rospy.sleep(1.0); print('sent saved pose (%.2f, %.2f, %.0f deg) saved %s'%(d['x'],d['y'],d['yaw_deg'],d['saved']))
PY

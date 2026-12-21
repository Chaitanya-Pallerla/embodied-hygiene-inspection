#!/bin/bash
# Start driving (the mission still refuses unless localized on the old map and the arm is in travel pose)
REPO_ROOT="${SWAB_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"; export REPO_ROOT
source /opt/ros/noetic/setup.bash; source "${ROBOT_ENV:-$REPO_ROOT/robot_env.bash}"   # ROS_MASTER_URI / ROS_IP, see robot_env.example.bash
rostopic pub -1 /loop_mission/go std_msgs/Empty "{}" && echo "GO sent - watch: tail -f $(dirname "$0")/runs/latest/mission.log"

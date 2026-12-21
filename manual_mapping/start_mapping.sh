#!/bin/bash
# Manual joystick mapping into a NEW database (~/.ros/rtabmap.db is never touched).  Stop + save: ./stop_mapping.sh
REPO_ROOT="${SWAB_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"; export REPO_ROOT
H="$(cd "$(dirname "$0")" && pwd)"
source /opt/ros/noetic/setup.bash; source ~/catkin_ws/devel/setup.bash; source "${ROBOT_ENV:-$REPO_ROOT/robot_env.bash}"   # ROS_MASTER_URI / ROS_IP, see robot_env.example.bash
export DISPLAY=${DISPLAY:-:1}
ping -c1 -W1 "${ROBOT_IP:?set ROBOT_IP in robot_env.bash}" >/dev/null || { echo "Husky not reachable - check the Ethernet cable/switch"; exit 1; }
timeout 6 rostopic echo -n1 /odometry/filtered/header >/dev/null 2>&1 || { echo "no Husky odometry on the laptop master - start the robot ROS master first (see README)"; exit 1; }
RUN="$H/runs/$(date +%Y-%m-%d_%H%M%S)"; mkdir -p "$RUN"; cp -p "$H/manual_mapping.launch" "$RUN/"
nohup roslaunch "$H/manual_mapping.launch" run_dir:="$RUN" > "$RUN/mapping.log" 2>&1 &
echo $! > "$RUN/mapping.pid"; ln -sfn "$RUN" "$H/runs/latest"
echo "mapping into $RUN/new_map.db  -  drive with the joystick; stop + save with ./stop_mapping.sh"

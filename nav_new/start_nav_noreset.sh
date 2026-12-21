#!/bin/bash
# Navigation stack on the NEW map.  One-way to a pose:  WP=config/route_to_spot3.yaml ONE_WAY=true ./start_nav.sh The robot does NOT move until ./go.sh (and localization + arm travel pose are OK).
REPO_ROOT="${SWAB_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"; export REPO_ROOT
set -e
H="$(cd "$(dirname "$0")" && pwd)"; LOOPS=${1:-1}
MAP="${MAP_DB:-$REPO_ROOT/maps/new_map.db}"   # RTAB-Map database (download, see README)
source /opt/ros/noetic/setup.bash; source ~/catkin_ws/devel/setup.bash; source "${ROBOT_ENV:-$REPO_ROOT/robot_env.bash}"   # ROS_MASTER_URI / ROS_IP, see robot_env.example.bash
export DISPLAY=${DISPLAY:-:1}
timeout 5 rostopic echo -n1 /odometry/filtered/header >/dev/null 2>&1 || { echo "no Husky odometry - start the robot ROS master first (see README)"; exit 1; }
RUN="$H/runs/$(date +%Y-%m-%d_%H%M%S)"; mkdir -p "$RUN/config"
cp -p "$MAP" "$RUN/map_loc_copy.db"; md5sum "$MAP" > "$RUN/map_md5_before.txt"
cp -p "$H"/config/* "$H"/*.py "$H"/nav_new_noreset.launch "$RUN/config/"
nohup roslaunch "$H/nav_new_noreset.launch" run_dir:="$RUN" loc_db:="$RUN/map_loc_copy.db" > "$RUN/stack.log" 2>&1 & echo $! > "$RUN/stack.pid"; sleep 8
nohup python3 "$H/depth_obstacles.py" > "$RUN/depth_obstacles.log" 2>&1 & echo $! > "$RUN/obst.pid"
nohup python3 $REPO_ROOT/husky_arm/check_travel_pose.py --watch > "$RUN/travel_pose.log" 2>&1 & echo $! > "$RUN/watch.pid"
nohup python3 "$H/cmd_vel_guard.py" > "$RUN/guard.log" 2>&1 & echo $! > "$RUN/guard.pid"
nohup python3 "$H/waypoint_markers.py" > "$RUN/markers.log" 2>&1 & echo $! > "$RUN/markers.pid"
rosparam set /loop_mission/run_dir "$RUN"; rosparam set /loop_mission/loops $LOOPS; rosparam set /loop_mission/waypoints "${WP:-$H/config/waypoints_loop.yaml}"; rosparam set /loop_mission/one_way ${ONE_WAY:-false}
nohup python3 "$H/loop_mission.py" > "$RUN/mission.log" 2>&1 & echo $! > "$RUN/mission.pid"
nohup rviz -d "$H/config/nav_new.rviz" > "$RUN/rviz.log" 2>&1 & echo $! > "$RUN/rviz.pid"
ln -sfn "$RUN" "$H/runs/latest"; echo "nav stack started: $RUN   (GO: ./go.sh  STOP: ./stop.sh  END: ./stop.sh --all)"

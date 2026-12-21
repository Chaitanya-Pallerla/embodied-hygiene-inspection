#!/bin/bash
# ./stop.sh        stop driving now (robot ramps to a stop, everything keeps running/recording)
# ./stop.sh --all  stop driving and shut the whole stack down cleanly (new_map.db and eval.bag are saved)
REPO_ROOT="${SWAB_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"; export REPO_ROOT
H="$(cd "$(dirname "$0")" && pwd)"
source /opt/ros/noetic/setup.bash; source "${ROBOT_ENV:-$REPO_ROOT/robot_env.bash}"   # ROS_MASTER_URI / ROS_IP, see robot_env.example.bash
rostopic pub -1 /loop_mission/armed std_msgs/Bool "data: false" >/dev/null 2>&1 &
rostopic pub -1 /loop_mission/stop std_msgs/Empty "{}" >/dev/null 2>&1 &
rosservice call /move_base/cancel 2>/dev/null; rostopic pub -1 /move_base/cancel actionlib_msgs/GoalID "{}" >/dev/null 2>&1
wait; echo "driving stopped"
if [ "$1" == "--all" ]; then
  RUN=$(readlink -f "$H/runs/latest")
  for f in mission guard watch obst markers rviz; do [ -f "$RUN/$f.pid" ] && kill -INT $(cat "$RUN/$f.pid") 2>/dev/null; done
  sleep 2; [ -f "$RUN/stack.pid" ] && kill -INT $(cat "$RUN/stack.pid") 2>/dev/null
  echo "shutting down ..."; for i in $(seq 60); do kill -0 $(cat "$RUN/stack.pid") 2>/dev/null || break; sleep 1; done
  md5sum "$MAP" > "$RUN/map_md5_after.txt"
  ls -la "$RUN"; cat "$RUN"/map_md5_*.txt
fi

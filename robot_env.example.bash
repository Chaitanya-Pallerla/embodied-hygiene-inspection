# Copy to robot_env.bash and fill in your own values. robot_env.bash is git-ignored, never commit it.
# Every robot script sources it (or the file named in $ROBOT_ENV).
export ROS_MASTER_URI=http://<ros-master-host>:11311   # machine running roscore
export ROS_IP=<this-computer-ip>                       # address of this computer on the robot network
unset ROS_HOSTNAME
export ROBOT_IP=<robot-ip>                             # used only for a reachability ping before mapping
# export MAP_DB=/path/to/new_map.db                    # RTAB-Map database used by nav_new/start_nav.sh

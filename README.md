# Irostech AGV Navigation

This is a ROS 2 (Humble) navigation stack using:
- A* global planner
- Potential field local planner
- Adaptive PID controller

## ▶️ How to Run

Make sure your workspace is built and sourced:

```bash
colcon build --symlink-install
source install/setup.bash
ros2 launch irostech_agv_nav navigation_launch.py


# How to run Stack of the AGV, starting from sourcing the workspace as ROS2 
naufalzn@nzn-VirtualBox:~/Git_Repos/agv_warehouse$ source /opt/ros/humble/setup.bash 
naufalzn@nzn-VirtualBox:~/Git_Repos/agv_warehouse$ source install/setup.bash 
naufalzn@nzn-VirtualBox:~/Git_Repos/agv_warehouse$ source install/local_setup.bash 
naufalzn@nzn-VirtualBox:~/Git_Repos/agv_warehouse$ export TURTLEBOT3_MODEL=burger 
naufalzn@nzn-VirtualBox:~/Git_Repos/agv_warehouse$ ros2 launch irostech_agv_nav navigation_launch.py 





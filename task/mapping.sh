#!/bin/bash

# 设置串口和网络接口权限并启动相关服务
gnome-terminal -- bash -c "sudo chmod 0666 /sys/bus/usb-serial/devices/ttyUSB0/latency_timer; echo 1 > /sys/bus/usb-serial/devices/ttyUSB0/latency_timer; sudo ip link set can0 up type can bitrate 500000; sudo chmod 777 /dev/ttyUSB0; sudo ptp4l -S -E -4 -m -i enx6c1ff71d5f0d; exec bash" &

# 等待10秒
sleep 10

# 启动机器人
source /home/ubuntu/Livox-SDK/build/hzy_ws/demo/xju-robot/devel/setup.bash
gnome-terminal -- bash -c "roslaunch xju_simu start_robot.launch; exec bash" &

# 等待5秒
sleep 5

# 启动激光雷达
source /home/ubuntu/rslidar_ws/devel/setup.bash
gnome-terminal -- bash -c "roslaunch rslidar_sdk start.launch; exec bash" &

# 等待3秒
sleep 3

# 启动激光雷达数据转换
source /home/ubuntu/rslidar_ws/devel/setup.bash
gnome-terminal -- bash -c "roslaunch rs_to_velodyne rs2velodyne.launch; exec bash" &

# 等待3秒
sleep 3

# 启动IMU
source /home/ubuntu/imu_ws/devel/setup.bash
gnome-terminal -- bash -c "roslaunch ray_imu ray_imu.launch; exec bash" &

# 等待3秒
sleep 3

source /home/ubuntu/Livox-SDK/build/ws_livox/devel/setup.bash
gnome-terminal -- bash -c "roslaunch fast_lio mapping_velodyne.launch; exec bash" &

sleep 1
gnome-terminal -- bash -c "sudo chmod 777 /dev/ttyUSB0" &

exit 0


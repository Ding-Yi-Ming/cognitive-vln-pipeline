#!/usr/bin/env bash
# Run in ROS 2 (e.g. Humble) with rtabmap_ros, livox_ros_driver2 and the
# calibrated RealSense/robot TF tree already running. Does not drive the robot.
set -euo pipefail

: "${BASE_FRAME:?Set BASE_FRAME to the calibrated ground-contact robot frame}"
: "${RGB_TOPIC:?Set the registered RGB image topic}"
: "${DEPTH_TOPIC:?Set the aligned metric depth image topic}"
: "${CAMERA_INFO_TOPIC:?Set the RGB camera info topic}"
: "${ROBOT_HEIGHT_M:?Set the measured collision height in metres}"

LIDAR_TOPIC="${LIDAR_TOPIC:-/livox/lidar}"
MAP_FRAME="${MAP_FRAME:-map}"
ODOM_ARGS=(visual_odometry:=true icp_odometry:=false)
if [[ -n "${ODOM_TOPIC:-}" ]]; then
    # Optional already-running FAST-LIO2/other external odometry. Its odometry
    # and TF must describe the same calibrated robot base and time domain.
    ODOM_ARGS=(visual_odometry:=false icp_odometry:=false "odom_topic:=${ODOM_TOPIC}")
fi
exec ros2 launch rtabmap_launch rtabmap.launch.py \
    "frame_id:=${BASE_FRAME}" "map_frame_id:=${MAP_FRAME}" \
    "rgb_topic:=${RGB_TOPIC}" "depth_topic:=${DEPTH_TOPIC}" \
    "camera_info_topic:=${CAMERA_INFO_TOPIC}" \
    subscribe_scan_cloud:=true "scan_cloud_topic:=${LIDAR_TOPIC}" \
    approx_sync:=true "${ODOM_ARGS[@]}" \
    "args:=--Grid/Sensor 2 --Grid/3D true --Grid/CellSize 0.10 --Grid/MaxGroundHeight 0.10 --Grid/MaxObstacleHeight ${ROBOT_HEIGHT_M}" \
    "$@"

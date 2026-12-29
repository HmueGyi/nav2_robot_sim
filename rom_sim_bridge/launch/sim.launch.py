#!/usr/bin/env python3
"""Headless TurtleBot3 Gazebo + rosbridge + ROM simulation bridge launch.

Usage:
    source /opt/ros/humble/setup.bash
    source ~/dev_ws/install/setup.bash
    ros2 launch rom_sim_bridge sim.launch.py

This launch always starts Gazebo headlessly (no gzclient/GUI window).

Optional arguments:
    use_gazebo:=false     skip gzserver/spawn (bridge still provides fallback telemetry)
    use_rosbridge:=false  skip rosbridge websocket server
    use_joy:=false        skip joy_node (bridge still accepts synthetic /joy messages)
    address:=0.0.0.0      rosbridge bind address (0.0.0.0 allows the remote GUI on 192.168.1.29)
    port:=9090            rosbridge websocket port
    robot_name:=yoyo_robot
    map_name:=restaurant_map_v2
    gui:=false            accepted for compatibility; Gazebo GUI is always disabled
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import (
    PythonLaunchDescriptionSource,
    FrontendLaunchDescriptionSource,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bridge_share = get_package_share_directory('rom_sim_bridge')
    tb3_share = get_package_share_directory('turtlebot3_gazebo')
    gazebo_ros_share = get_package_share_directory('gazebo_ros')
    rosbridge_share = get_package_share_directory('rosbridge_server')

    use_gazebo = LaunchConfiguration('use_gazebo')
    use_rosbridge = LaunchConfiguration('use_rosbridge')
    use_joy = LaunchConfiguration('use_joy')
    address = LaunchConfiguration('address')
    port = LaunchConfiguration('port')
    robot_name = LaunchConfiguration('robot_name')
    map_name = LaunchConfiguration('map_name')
    use_sim_time = LaunchConfiguration('use_sim_time')
    joy_dev = LaunchConfiguration('joy_dev')

    tb3_models = os.path.join(tb3_share, 'models')
    existing_model_path = os.environ.get('GAZEBO_MODEL_PATH', '')
    model_path = tb3_models if not existing_model_path else tb3_models + ':' + existing_model_path

    # The URDF is only used by robot_state_publisher for static TF
    # (base_footprint -> base_link -> laser).  The SDF model spawned in
    # Gazebo has odom TF disabled so this bridge is the single TF source for
    # map->odom and odom->base_footprint, completing:
    # map -> odom -> base_footprint -> base_link -> laser
    urdf_path = os.path.join(tb3_share, 'urdf', 'turtlebot3_burger.urdf')
    with open(urdf_path, 'r') as urdf_file:
        robot_description = urdf_file.read().replace('base_scan', 'laser')

    model_sdf = os.path.join(
        bridge_share, 'models', 'turtlebot3_burger_sim', 'model.sdf'
    )
    world_file = os.path.join(tb3_share, 'worlds', 'empty_world.world')

    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros_share, 'launch', 'gzserver.launch.py')
        ),
        launch_arguments={'world': world_file}.items(),
        condition=IfCondition(use_gazebo),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[
            {
                'use_sim_time': use_sim_time,
                'robot_description': robot_description,
            }
        ],
    )

    spawn_turtlebot = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-entity', 'turtlebot3_burger',
            '-file', model_sdf,
            '-x', '0.0',
            '-y', '0.0',
            '-z', '0.01',
        ],
        output='screen',
        condition=IfCondition(use_gazebo),
    )

    rosbridge = IncludeLaunchDescription(
        FrontendLaunchDescriptionSource(
            os.path.join(
                rosbridge_share, 'launch', 'rosbridge_websocket_launch.xml'
            )
        ),
        launch_arguments={
            'port': port,
            'address': address,
            # Service calls can take a while (map save, voice); run them in
            # worker threads so rosbridge stays responsive to the GUI.
            'call_services_in_new_thread': 'true',
            'default_call_service_timeout': '15.0',
        }.items(),
        condition=IfCondition(use_rosbridge),
    )

    joy_node = Node(
        package='joy',
        executable='joy_node',
        name='joy_node',
        output='screen',
        parameters=[
            {
                'dev': joy_dev,
                'deadzone': 0.05,
                'autorepeat_rate': 20.0,
            }
        ],
        condition=IfCondition(use_joy),
    )

    bridge_node = Node(
        package='rom_sim_bridge',
        executable='bridge_node',
        name='rom_sim_bridge',
        output='screen',
        parameters=[
            {
                'robot_name': robot_name,
                'map_name': map_name,
                'scan_frame_id': 'laser',
                'use_sim_time': use_sim_time,
            }
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_gazebo', default_value='true'),
        DeclareLaunchArgument('use_rosbridge', default_value='true'),
        DeclareLaunchArgument('use_joy', default_value='true'),
        DeclareLaunchArgument('address', default_value='0.0.0.0'),
        DeclareLaunchArgument('port', default_value='9090'),
        DeclareLaunchArgument('robot_name', default_value='yoyo_robot'),
        DeclareLaunchArgument('map_name', default_value='restaurant_map_v2'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('joy_dev', default_value=os.environ.get('ROM_JOY_DEV', '/dev/input/js0')),
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', model_path),
        gzserver,
        robot_state_publisher,
        spawn_turtlebot,
        rosbridge,
        joy_node,
        bridge_node,
    ])

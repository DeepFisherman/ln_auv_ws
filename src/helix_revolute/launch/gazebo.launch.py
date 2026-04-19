import os
import tempfile

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *args, **kwargs):
    namespace = LaunchConfiguration('namespace').perform(context)
    x = LaunchConfiguration('x').perform(context)
    y = LaunchConfiguration('y').perform(context)
    z = LaunchConfiguration('z').perform(context)
    roll = LaunchConfiguration('roll').perform(context)
    pitch = LaunchConfiguration('pitch').perform(context)
    yaw = LaunchConfiguration('yaw').perform(context)

    pkg_share = get_package_share_directory('helix_revolute')
    xacro_file = os.path.join(pkg_share, 'urdf', 'helix_revolute.urdf.xacro')
    robot_description = xacro.process_file(
        xacro_file,
        mappings={'namespace': namespace},
    ).toxml()

    tmp_urdf = tempfile.NamedTemporaryFile(
        mode='w',
        suffix=f'_{namespace}.urdf',
        prefix='helix_revolute_',
        delete=False,
    )
    tmp_urdf.write(robot_description)
    tmp_urdf.flush()
    tmp_urdf.close()

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')
        ),
        launch_arguments={
            'gui': LaunchConfiguration('gui'),
            'pause': LaunchConfiguration('paused'),
            'use_sim_time': LaunchConfiguration('use_sim_time'),
        }.items(),
    )

    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[
            {'use_sim_time': LaunchConfiguration('use_sim_time')},
            {'robot_description': robot_description},
        ],
    )

    spawn = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        output='screen',
        arguments=[
            '-file',
            tmp_urdf.name,
            '-entity',
            namespace,
            '-x',
            x,
            '-y',
            y,
            '-z',
            z,
            '-R',
            roll,
            '-P',
            pitch,
            '-Y',
            yaw,
        ],
    )

    teleop = Node(
        package='helix_revolute',
        executable='helix_keyboard_teleop.py',
        output='screen',
        condition=IfCondition(LaunchConfiguration('start_teleop')),
        parameters=[{'namespace': namespace}],
    )

    return [gazebo, rsp, spawn, teleop]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument('namespace', default_value='helix_revolute'),
            DeclareLaunchArgument('x', default_value='0.0'),
            DeclareLaunchArgument('y', default_value='0.0'),
            DeclareLaunchArgument('z', default_value='-60.0'),
            DeclareLaunchArgument('roll', default_value='0.0'),
            DeclareLaunchArgument('pitch', default_value='0.0'),
            DeclareLaunchArgument('yaw', default_value='0.0'),
            DeclareLaunchArgument('gui', default_value='true'),
            DeclareLaunchArgument('paused', default_value='false'),
            DeclareLaunchArgument('use_sim_time', default_value='true'),
            DeclareLaunchArgument('start_teleop', default_value='false'),
            OpaqueFunction(function=_launch_setup),
        ]
    )

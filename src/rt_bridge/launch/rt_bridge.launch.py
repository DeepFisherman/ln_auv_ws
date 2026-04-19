import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    default_params_file = os.path.join(
        get_package_share_directory('rt_bridge'),
        'config',
        'hierarchical_ppo.yaml',
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument('params_file', default_value=default_params_file),
            DeclareLaunchArgument('namespace', default_value='helix_revolute'),
            DeclareLaunchArgument('tcp_host', default_value='0.0.0.0'),
            DeclareLaunchArgument('tcp_port', default_value='9900'),
            Node(
                package='rt_bridge',
                executable='bridge_server',
                output='screen',
                parameters=[
                    LaunchConfiguration('params_file'),
                    {
                        'namespace': LaunchConfiguration('namespace'),
                        'tcp_host': LaunchConfiguration('tcp_host'),
                        'tcp_port': LaunchConfiguration('tcp_port'),
                    },
                ],
            ),
        ]
    )

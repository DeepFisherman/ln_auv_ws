import os

import xacro
from ament_index_python.packages import get_package_share_directory
from ament_index_python.packages import PackageNotFoundError
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *args, **kwargs):
    namespace = LaunchConfiguration('namespace').perform(context)
    use_sim_time = LaunchConfiguration('use_sim_time')

    pkg_dir = get_package_share_directory('helix_revolute')
    xacro_file = os.path.join(pkg_dir, 'urdf', 'helix_revolute.urdf.xacro')
    robot_description = xacro.process_file(
        xacro_file,
        mappings={'namespace': namespace},
    ).toxml()

    use_gui_jsp = LaunchConfiguration('use_gui_jsp').perform(context)
    jsp_available = True
    try:
        get_package_share_directory('joint_state_publisher_gui')
    except PackageNotFoundError:
        jsp_available = False

    jsp = None
    if jsp_available and str(use_gui_jsp).lower() in ('true', '1', 'yes', 'on'):
        jsp = Node(
            package='joint_state_publisher_gui',
            executable='joint_state_publisher_gui',
            name='joint_state_publisher_gui',
            namespace=namespace,
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        )

    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        namespace=namespace,
        output='screen',
        parameters=[
            {'robot_description': robot_description},
            {'use_sim_time': use_sim_time},
        ],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
        additional_env={
            'QT_QPA_PLATFORM': 'xcb',
            'QT_OPENGL': 'software',
            'QT_XCB_FORCE_SOFTWARE_OPENGL': '1',
            'LIBGL_ALWAYS_SOFTWARE': '1',
            'QT_AUTO_SCREEN_SCALE_FACTOR': '0',
            'QT_SCALE_FACTOR': '1',
        },
        arguments=['-d', LaunchConfiguration('rviz_config')],
    )

    entities = [rsp, rviz]
    if jsp is not None:
        entities.insert(0, jsp)
    return entities


def generate_launch_description():
    default_rviz = os.path.join(get_package_share_directory('helix_revolute'), 'config', 'helix_display.rviz')
    return LaunchDescription(
        [
            DeclareLaunchArgument('namespace', default_value='helix_revolute'),
            DeclareLaunchArgument('use_sim_time', default_value='true'),
            DeclareLaunchArgument('use_gui_jsp', default_value='false'),
            DeclareLaunchArgument('rviz_config', default_value=default_rviz),
            OpaqueFunction(function=_launch_setup),
        ]
    )

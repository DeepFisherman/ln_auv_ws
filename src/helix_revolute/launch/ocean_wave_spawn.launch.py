import os
import tempfile

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *args, **kwargs):
    namespace = LaunchConfiguration('namespace').perform(context)
    gui = LaunchConfiguration('gui').perform(context)
    paused = LaunchConfiguration('paused').perform(context)
    x = LaunchConfiguration('x').perform(context)
    y = LaunchConfiguration('y').perform(context)
    z = LaunchConfiguration('z').perform(context)
    roll = LaunchConfiguration('roll').perform(context)
    pitch = LaunchConfiguration('pitch').perform(context)
    yaw = LaunchConfiguration('yaw').perform(context)
    gazebo_namespace = LaunchConfiguration('gazebo_namespace').perform(context)
    spawn_timeout = LaunchConfiguration('spawn_timeout').perform(context)
    force_software_gl = LaunchConfiguration('force_software_gl')

    xacro_file = os.path.join(
        get_package_share_directory('helix_revolute'),
        'urdf',
        'helix_revolute.urdf.xacro',
    )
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

    ocean_launch = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('uuv_gazebo_worlds'),
                'launch',
                'ocean_waves.launch',
            )
        ),
        launch_arguments={
            'gui': gui,
            'paused': paused,
        }.items(),
    )

    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[
            {'use_sim_time': True},
            {'robot_description': robot_description},
        ],
    )

    spawn = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        output='screen',
        arguments=[
            '-gazebo_namespace',
            gazebo_namespace,
            '-timeout',
            spawn_timeout,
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

    gui_env = [
        SetEnvironmentVariable('QT_QPA_PLATFORM', 'xcb'),
        SetEnvironmentVariable('QT_AUTO_SCREEN_SCALE_FACTOR', '0'),
        SetEnvironmentVariable('QT_SCALE_FACTOR', '1'),
        SetEnvironmentVariable('QT_OPENGL', 'software', condition=IfCondition(force_software_gl)),
        SetEnvironmentVariable('QT_XCB_FORCE_SOFTWARE_OPENGL', '1', condition=IfCondition(force_software_gl)),
        SetEnvironmentVariable('LIBGL_ALWAYS_SOFTWARE', '1', condition=IfCondition(force_software_gl)),
    ]

    return gui_env + [ocean_launch, rsp, spawn, teleop]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument('namespace', default_value='helix_revolute'),
            DeclareLaunchArgument('gazebo_namespace', default_value=''),
            DeclareLaunchArgument('spawn_timeout', default_value='120.0'),
            DeclareLaunchArgument('force_software_gl', default_value='false'),
            DeclareLaunchArgument('gui', default_value='true'),
            DeclareLaunchArgument('paused', default_value='false'),
            DeclareLaunchArgument('x', default_value='0.0'),
            DeclareLaunchArgument('y', default_value='0.0'),
            DeclareLaunchArgument('z', default_value='-60.0'),
            DeclareLaunchArgument('roll', default_value='0.0'),
            DeclareLaunchArgument('pitch', default_value='0.0'),
            DeclareLaunchArgument('yaw', default_value='0.0'),
            DeclareLaunchArgument('start_teleop', default_value='false'),
            OpaqueFunction(function=_launch_setup),
        ]
    )
import argparse
import json
import math
import random
import socketserver
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import TransformStamped
from gazebo_msgs.msg import EntityState, LinkStates
from gazebo_msgs.srv import SetEntityState
from nav_msgs.msg import Odometry, Path
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64
from std_srvs.srv import Empty
from uuv_gazebo_ros_plugins_msgs.msg import FloatStamped
from uuv_gazebo_ros_plugins_msgs.srv import SetFloat
from tf2_ros import TransformBroadcaster

from .path_generator import WaypointPathGenerator


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def quat_to_euler(x: float, y: float, z: float, w: float) -> Tuple[float, float, float]:
    t0 = 2.0 * (w * x + y * z)
    t1 = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(t0, t1)

    t2 = 2.0 * (w * y - z * x)
    t2 = clamp(t2, -1.0, 1.0)
    pitch = math.asin(t2)

    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(t3, t4)
    return roll, pitch, yaw


def euler_to_quat(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return qx, qy, qz, qw


def quat_inverse(q: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    x, y, z, w = q
    return -x, -y, -z, w


def quat_multiply(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> Tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def rotate_world_to_body(dx: float, dy: float, dz: float, yaw: float) -> Tuple[float, float, float]:
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    x_b = cy * dx + sy * dy
    y_b = -sy * dx + cy * dy
    return x_b, y_b, dz


def parse_positive_int_list(value: Any, default: Sequence[int]) -> List[int]:
    if value is None:
        raw_values = list(default)
    elif isinstance(value, str):
        raw_values = [part.strip() for part in value.split(',') if part.strip()]
    elif isinstance(value, Sequence):
        raw_values = list(value)
    else:
        raw_values = [value]

    out: List[int] = []
    for raw in raw_values:
        try:
            item = int(raw)
        except Exception:
            continue
        if item > 0 and item not in out:
            out.append(item)

    return out or [int(v) for v in default if int(v) > 0]


def huber_loss(value: float, delta: float) -> float:
    a = abs(float(value))
    d = max(1e-6, float(delta))
    if a <= d:
        return 0.5 * a * a
    return d * (a - 0.5 * d)


HYDRO_ENV_PARAMS: Tuple[Tuple[str, str], ...] = (
    ('fluid_density', 'set_fluid_density'),
    ('added_mass_scaling', 'set_added_mass_scaling'),
    ('damping_scaling', 'set_damping_scaling'),
    ('added_mass_offset', 'set_added_mass_offset'),
    ('linear_damping_offset', 'set_linear_damping_offset'),
    ('linear_forward_speed_damping_offset', 'set_linear_forward_speed_damping_offset'),
    ('nonlinear_damping_offset', 'set_nonlinear_damping_offset'),
)


def interpolate_profile(
    start: Dict[str, float],
    target: Dict[str, float],
    alpha: float,
) -> Dict[str, float]:
    a = clamp(float(alpha), 0.0, 1.0)
    return {
        key: float(start[key]) + (float(target[key]) - float(start[key])) * a
        for key, _ in HYDRO_ENV_PARAMS
    }


class _BridgeTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: Tuple[str, int], handler: Any, node: 'RtBridgeServer') -> None:
        super().__init__(server_address, handler)
        self.node = node


class _BridgeRequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        node: RtBridgeServer = self.server.node
        node.get_logger().info(f'TCP client connected: {self.client_address}')
        while True:
            raw = self.rfile.readline()
            if not raw:
                break
            try:
                request = json.loads(raw.decode('utf-8').strip())
            except json.JSONDecodeError as exc:
                response = {'ok': False, 'error': f'invalid json: {exc}'}
                self.wfile.write((json.dumps(response) + '\n').encode('utf-8'))
                self.wfile.flush()
                continue

            try:
                response = node.handle_tcp_request(request)
            except Exception as exc:
                node.get_logger().error(f'TCP handler exception for cmd={request.get("cmd","?")}: {type(exc).__name__}: {exc}')
                import traceback
                node.get_logger().error(traceback.format_exc())
                response = {'ok': False, 'error': f'internal error: {type(exc).__name__}: {exc}'}

            self.wfile.write((json.dumps(response) + '\n').encode('utf-8'))
            self.wfile.flush()

        node.get_logger().info(f'TCP client disconnected: {self.client_address}')


class RtBridgeServer(Node):
    """ROS2 + TCP bridge for hierarchical PPO and low-level control execution."""

    def __init__(self) -> None:
        super().__init__('rt_bridge_server')

        # Core
        self.declare_parameter('namespace', 'helix_revolute')
        self.declare_parameter('tcp_host', '0.0.0.0')
        self.declare_parameter('tcp_port', 9900)
        self.declare_parameter('control_dt', 0.1)  # PPO outer loop: 10 Hz default
        self.declare_parameter('inner_loop_hz', 50.0)  # Inner loop: 50 Hz default
        self.declare_parameter('max_episode_steps', 800)
        self.declare_parameter('waypoint_tolerance', 0.30)
        self.declare_parameter('goal_reach_tolerance', 1.0)
        self.declare_parameter('goal_escape_distance', 6.0)

        # Actuator bounds
        self.declare_parameter('max_surge_thrust', 42.0)
        self.declare_parameter('max_vertical_thrust', 50.0)
        self.declare_parameter('max_mid_yaw_rad', 0.78539816339)

        # PPO action mapping: [a_surge, a_bend, a_depth] in [-1, 1]^3
        self.declare_parameter('u0', 0.3)
        self.declare_parameter('delta_u_max', 0.8)
        self.declare_parameter('surge_action_sign', 1.0)
        self.declare_parameter('surge_output_sign', 1.0)
        self.declare_parameter('delta_max_rad', 0.78539816339)
        self.declare_parameter('delta_z_max', 2.0)
        self.declare_parameter('action_rate_limit_surge', 3.0)
        self.declare_parameter('action_rate_limit_bend', 3.0)
        self.declare_parameter('action_rate_limit_depth', 3.0)

        # Surge inner loop
        self.declare_parameter('surge_kp', 35.0)
        self.declare_parameter('surge_ki', 5.0)
        self.declare_parameter('surge_kd', 2.0)
        self.declare_parameter('surge_integral_limit', 8.0)
        self.declare_parameter('surge_thrust_limit', 84.0)
        self.declare_parameter('surge_thrust_rate_limit', 180.0)
        self.declare_parameter('surge_antiwindup', 0.2)

        # Bend inner loop
        self.declare_parameter('bend_kp', 12.0)
        self.declare_parameter('bend_kd', 2.5)
        self.declare_parameter('bend_effort_limit', 30.0)
        self.declare_parameter('bend_effort_to_angle_gain', 0.012)
        self.declare_parameter('bend_angle_limit', 0.78539816339)
        self.declare_parameter('bend_rate_limit', 0.8)
        self.declare_parameter('bend_acc_limit', 8.0)
        self.declare_parameter('w_p', 2.0)
        self.declare_parameter('progress_corridor_lat', 0.7)
        self.declare_parameter('progress_corridor_depth', 0.5)
        self.declare_parameter('w_progress_offtrack', 2.5)
        self.declare_parameter('progress_outside_gate_min', 0.00)
        self.declare_parameter('w_track', 10.0)
        self.declare_parameter('w_track_abs', 1.50)
        self.declare_parameter('track_improve_clip', 0.04)
        self.declare_parameter('w_near', 0.04)
        self.declare_parameter('near_track_threshold', 0.05)
        self.declare_parameter('track_huber_delta', 0.20)
        self.declare_parameter('track_depth_alpha', 1.20)
        self.declare_parameter('scale_track', 25.0)
        self.declare_parameter('w_head_abs', 1.50)
        self.declare_parameter('w_head', 0.50)
        self.declare_parameter('head_improve_clip', 0.04)
        self.declare_parameter('head_track_gate_delta', 0.30)
        self.declare_parameter('w_heading_perp', 0.0)
        self.declare_parameter('heading_perp_deadband_deg', 45.0)
        self.declare_parameter('w_course_abs', 2.0)
        self.declare_parameter('w_sideslip', 1.0)
        self.declare_parameter('w_crab', 0.0)
        self.declare_parameter('course_min_speed', 0.05)
        self.declare_parameter('sideslip_deadband', 0.10)
        self.declare_parameter('w_energy', 0.0)
        self.declare_parameter('w_smooth', 0.0)
        self.declare_parameter('w_depth_action', 0.0)
        self.declare_parameter('w_depth_smooth', 0.0)
        self.declare_parameter('w_stall', 1.0)
        self.declare_parameter('stall_min_episode_steps_to_check', 20)
        self.declare_parameter('stall_consecutive_steps_to_fail', 6)

        # Depth inner loop
        self.declare_parameter('depth_kp', 70.0)
        self.declare_parameter('depth_ki', 8.0)
        self.declare_parameter('depth_kd', 18.0)
        self.declare_parameter('depth_integral_limit', 10.0)
        self.declare_parameter('depth_thrust_limit', 55.0)
        self.declare_parameter('depth_thrust_rate_limit', 200.0)
        self.declare_parameter('depth_antiwindup', 0.2)
        self.declare_parameter('depth_ref_filter_tau', 0.25)
        self.declare_parameter('progress_scale', 1.0)
        self.declare_parameter('w_fail', 1.0)
        self.declare_parameter('r_goal', 100.0)
        self.declare_parameter('r_fail', -40.0)
        self.declare_parameter('r_waypoint', 0.0)
        self.declare_parameter('curriculum_enable_path_points', False)
        self.declare_parameter('curriculum_step_stage1_end', 250000)
        self.declare_parameter('curriculum_step_stage2_end', 500000)
        self.declare_parameter('curriculum_step_stage3_end', 950000)
        self.declare_parameter('curriculum_path_points_stage1', 5)
        self.declare_parameter('curriculum_path_points_stage2', 6)
        self.declare_parameter('curriculum_path_points_stage3', 8)
        self.declare_parameter('curriculum_path_points_stage4', 10)
        self.declare_parameter('curriculum_progress_corridor_lat_stage1', 0.30)
        self.declare_parameter('curriculum_progress_corridor_lat_stage2', 0.25)
        self.declare_parameter('curriculum_progress_corridor_lat_stage3', 0.18)
        self.declare_parameter('curriculum_progress_corridor_lat_stage4', 0.12)
        self.declare_parameter('curriculum_progress_corridor_depth_stage1', 0.30)
        self.declare_parameter('curriculum_progress_corridor_depth_stage2', 0.25)
        self.declare_parameter('curriculum_progress_corridor_depth_stage3', 0.22)
        self.declare_parameter('curriculum_progress_corridor_depth_stage4', 0.18)
        self.declare_parameter('curriculum_max_lateral_error_stage1', 1.20)
        self.declare_parameter('curriculum_max_lateral_error_stage2', 0.90)
        self.declare_parameter('curriculum_max_lateral_error_stage3', 0.60)
        self.declare_parameter('curriculum_max_lateral_error_stage4', 0.40)
        self.declare_parameter('curriculum_max_depth_error_stage1', 1.20)
        self.declare_parameter('curriculum_max_depth_error_stage2', 1.00)
        self.declare_parameter('curriculum_max_depth_error_stage3', 0.80)
        self.declare_parameter('curriculum_max_depth_error_stage4', 0.60)

        self.declare_parameter('max_roll_deg', 50.0)
        self.declare_parameter('max_pitch_deg', 40.0)
        self.declare_parameter('unstable_grace_steps_after_reset', 8)
        self.declare_parameter('unstable_min_episode_steps_to_check', 30)
        self.declare_parameter('unstable_consecutive_steps_to_fail', 3)
        self.declare_parameter('eps_s', 0.02)
        self.declare_parameter('eps_v', 0.04)
        self.declare_parameter('eps_b', 0.02)

        # Termination
        self.declare_parameter('max_lateral_error', 3.5)
        self.declare_parameter('max_depth_error', 2.5)
        self.declare_parameter('workspace_x_min', -250.0)
        self.declare_parameter('workspace_x_max', 250.0)
        self.declare_parameter('workspace_y_min', -250.0)
        self.declare_parameter('workspace_y_max', 250.0)
        self.declare_parameter('workspace_z_min', -120.0)
        self.declare_parameter('workspace_z_max', -20.0)

        # Observation
        self.declare_parameter('lookahead_steps', 8)
        self.declare_parameter('lookahead_obs_offsets', [2, 6, 10, 14])
        self.declare_parameter('lookahead_obs_xy_scale', 10.0)
        self.declare_parameter('kappa_near_offset', 2)
        self.declare_parameter('kappa_look_offset', 6)
        self.declare_parameter('kappa_scale', 0.25)

        # Domain randomization (only selected items currently applied)
        self.declare_parameter('dr_enable_thruster_gain', True)
        self.declare_parameter('dr_surge_gain_min', 0.9)
        self.declare_parameter('dr_surge_gain_max', 1.1)
        self.declare_parameter('dr_vertical_gain_min', 0.9)
        self.declare_parameter('dr_vertical_gain_max', 1.1)

        self.declare_parameter('dr_enable_sensor_noise', True)
        self.declare_parameter('dr_sensor_noise_std', 0.01)

        self.declare_parameter('dr_apply_flow_speed', False)  # not applied yet
        self.declare_parameter('dr_apply_damping', False)  # not applied yet
        self.declare_parameter('dr_apply_delay', False)  # not applied yet
        self.declare_parameter('dr_apply_init_yaw_bias', False)  # not applied yet
        self.declare_parameter('dr_apply_init_depth_bias', False)  # not applied yet

        # Runtime hydrodynamic environment switching
        self.declare_parameter('hydro_env_enable', True)
        self.declare_parameter('hydro_env_enter_x', 30.0)
        self.declare_parameter('hydro_env_exit_x', 25.0)
        self.declare_parameter('hydro_env_transition_duration_sec', 5.0)
        self.declare_parameter('hydro_env_update_rate_hz', 10.0)
        self.declare_parameter('hydro_env_service_prefix', '')
        self.declare_parameter('hydro_env_min_delta', 1e-6)
        self.declare_parameter('hydro_env_water.fluid_density', 1028.0)
        self.declare_parameter('hydro_env_water.added_mass_scaling', 1.0)
        self.declare_parameter('hydro_env_water.damping_scaling', 1.0)
        self.declare_parameter('hydro_env_water.added_mass_offset', 0.0)
        self.declare_parameter('hydro_env_water.linear_damping_offset', 0.0)
        self.declare_parameter('hydro_env_water.linear_forward_speed_damping_offset', 0.0)
        self.declare_parameter('hydro_env_water.nonlinear_damping_offset', 0.0)
        self.declare_parameter('hydro_env_glycerol.fluid_density', 1028.0)
        self.declare_parameter('hydro_env_glycerol.added_mass_scaling', 1.0)
        self.declare_parameter('hydro_env_glycerol.damping_scaling', 1.0)
        self.declare_parameter('hydro_env_glycerol.added_mass_offset', 0.0)
        self.declare_parameter('hydro_env_glycerol.linear_damping_offset', 0.0)
        self.declare_parameter('hydro_env_glycerol.linear_forward_speed_damping_offset', 0.0)
        self.declare_parameter('hydro_env_glycerol.nonlinear_damping_offset', 0.0)

        # Path generation
        self.declare_parameter('path_type', 'spline10')
        self.declare_parameter('path_depth', -60.0)
        self.declare_parameter('path_num_points', 10)
        self.declare_parameter('path_line_step', 2.0)
        self.declare_parameter('path_circle_radius', 6.0)
        self.declare_parameter('path_min_depth', -65.0)
        self.declare_parameter('path_max_depth', -55.0)
        self.declare_parameter('path_min_horizontal_step', 5.0)
        self.declare_parameter('path_max_horizontal_step', 8.0)
        self.declare_parameter('path_max_climb_angle_deg', 15.0)
        self.declare_parameter('path_min_waypoint_spacing', 3.5)
        self.declare_parameter('path_spline_samples_per_segment', 10)

        # Seed policy
        self.declare_parameter('path_seed', -1)
        self.declare_parameter('path_seed_strategy', 'random')
        self.declare_parameter('path_seed_stride', 1)
        self.declare_parameter('path_seed_min', 0)
        self.declare_parameter('path_seed_max', 2147483647)

        # Path visualization publish
        self.declare_parameter('path_frame_id', 'world')
        self.declare_parameter('publish_path_on_reset', True)
        self.declare_parameter('path_publish_period_sec', 0.5)

        # Pose/TF transport control
        self.declare_parameter('pose_source', 'both')  # pose_gt | odom | both
        self.declare_parameter('enable_base_tf_broadcast', True)
        self.declare_parameter('base_tf_max_rate_hz', 30.0)
        self.declare_parameter('bend_state_use_link_fallback', True)
        self.declare_parameter('bend_state_joint_timeout_sec', 0.5)
        self.declare_parameter('bend_state_front_link_name', '')
        self.declare_parameter('bend_state_back_link_name', '')

        # Reset and safety topic
        self.declare_parameter('reset_use_set_entity_state', True)
        self.declare_parameter('reset_call_reset_world', False)
        self.declare_parameter('reset_call_reset_simulation', False)
        self.declare_parameter('entity_name', 'helix_revolute')
        self.declare_parameter('reset_x', 0.0)
        self.declare_parameter('reset_y', 0.0)
        self.declare_parameter('reset_z', -60.0)
        self.declare_parameter('reset_roll', 0.0)
        self.declare_parameter('reset_pitch', 0.0)
        self.declare_parameter('reset_yaw', 0.0)
        self.declare_parameter('collision_topic', '')

        ns = str(self.get_parameter('namespace').value).strip('/')
        self.namespace = ns
        self.base_frame_id = f'{self.namespace}/base_link'
        self.tcp_host = str(self.get_parameter('tcp_host').value)
        self.tcp_port = int(self.get_parameter('tcp_port').value)

        self.control_dt = max(0.05, float(self.get_parameter('control_dt').value))
        self.inner_loop_hz = max(20.0, float(self.get_parameter('inner_loop_hz').value))
        self.max_episode_steps = max(1, int(self.get_parameter('max_episode_steps').value))
        self.goal_reach_tolerance = max(0.0, float(self.get_parameter('goal_reach_tolerance').value))
        self.goal_escape_distance = max(0.0, float(self.get_parameter('goal_escape_distance').value))

        self.max_surge_thrust = abs(float(self.get_parameter('max_surge_thrust').value))
        self.max_vertical_thrust = abs(float(self.get_parameter('max_vertical_thrust').value))
        self.max_mid_yaw_rad = abs(float(self.get_parameter('max_mid_yaw_rad').value))

        self.u0 = float(self.get_parameter('u0').value)
        self.delta_u_max = abs(float(self.get_parameter('delta_u_max').value))
        self.surge_action_sign = 1.0 if float(self.get_parameter('surge_action_sign').value) >= 0.0 else -1.0
        self.surge_output_sign = 1.0 if float(self.get_parameter('surge_output_sign').value) >= 0.0 else -1.0
        self.delta_max_rad = abs(float(self.get_parameter('delta_max_rad').value))
        self.delta_z_max = abs(float(self.get_parameter('delta_z_max').value))
        self.action_rate_limits = (
            max(0.1, float(self.get_parameter('action_rate_limit_surge').value)),
            max(0.1, float(self.get_parameter('action_rate_limit_bend').value)),
            max(0.1, float(self.get_parameter('action_rate_limit_depth').value)),
        )

        self.surge_kp = float(self.get_parameter('surge_kp').value)
        self.surge_ki = float(self.get_parameter('surge_ki').value)
        self.surge_kd = float(self.get_parameter('surge_kd').value)
        self.surge_integral_limit = abs(float(self.get_parameter('surge_integral_limit').value))
        self.surge_thrust_limit = abs(float(self.get_parameter('surge_thrust_limit').value))
        self.surge_thrust_rate_limit = abs(float(self.get_parameter('surge_thrust_rate_limit').value))
        self.surge_antiwindup = max(0.0, float(self.get_parameter('surge_antiwindup').value))

        self.bend_kp = float(self.get_parameter('bend_kp').value)
        self.bend_kd = float(self.get_parameter('bend_kd').value)
        self.bend_effort_limit = abs(float(self.get_parameter('bend_effort_limit').value))
        self.bend_effort_to_angle_gain = abs(float(self.get_parameter('bend_effort_to_angle_gain').value))
        self.bend_angle_limit = min(self.delta_max_rad, abs(float(self.get_parameter('bend_angle_limit').value)))
        self.bend_rate_limit = abs(float(self.get_parameter('bend_rate_limit').value))
        self.bend_acc_limit = abs(float(self.get_parameter('bend_acc_limit').value))

        self.depth_kp = float(self.get_parameter('depth_kp').value)
        self.depth_ki = float(self.get_parameter('depth_ki').value)
        self.depth_kd = float(self.get_parameter('depth_kd').value)
        self.depth_integral_limit = abs(float(self.get_parameter('depth_integral_limit').value))
        self.depth_thrust_limit = abs(float(self.get_parameter('depth_thrust_limit').value))
        self.depth_thrust_rate_limit = abs(float(self.get_parameter('depth_thrust_rate_limit').value))
        self.depth_antiwindup = max(0.0, float(self.get_parameter('depth_antiwindup').value))
        self.depth_ref_filter_tau = max(1e-3, float(self.get_parameter('depth_ref_filter_tau').value))

        self.w_p = float(self.get_parameter('w_p').value)
        self.progress_corridor_lat = max(0.0, float(self.get_parameter('progress_corridor_lat').value))
        self.progress_corridor_depth = max(0.0, float(self.get_parameter('progress_corridor_depth').value))
        self.w_progress_offtrack = max(0.0, float(self.get_parameter('w_progress_offtrack').value))
        self.progress_outside_gate_min = clamp(float(self.get_parameter('progress_outside_gate_min').value), 0.0, 1.0)
        self.w_track = float(self.get_parameter('w_track').value)
        self.w_track_abs = max(0.0, float(self.get_parameter('w_track_abs').value))
        self.track_improve_clip = max(1e-6, float(self.get_parameter('track_improve_clip').value))
        self.w_near = max(0.0, float(self.get_parameter('w_near').value))
        self.near_track_threshold = max(0.0, float(self.get_parameter('near_track_threshold').value))
        self.track_huber_delta = max(1e-6, float(self.get_parameter('track_huber_delta').value))
        self.track_depth_alpha = max(0.0, float(self.get_parameter('track_depth_alpha').value))
        self.scale_track = max(1e-6, float(self.get_parameter('scale_track').value))
        self.w_head_abs = max(0.0, float(self.get_parameter('w_head_abs').value))
        self.w_head = max(0.0, float(self.get_parameter('w_head').value))
        self.head_improve_clip = max(1e-6, float(self.get_parameter('head_improve_clip').value))
        self.head_track_gate_delta = max(0.01, float(self.get_parameter('head_track_gate_delta').value))
        self.w_heading_perp = max(0.0, float(self.get_parameter('w_heading_perp').value))
        self.heading_perp_deadband_rad = math.radians(
            clamp(float(self.get_parameter('heading_perp_deadband_deg').value), 0.0, 89.0)
        )
        self.w_course_abs = max(0.0, float(self.get_parameter('w_course_abs').value))
        self.w_sideslip = max(0.0, float(self.get_parameter('w_sideslip').value))
        self.w_crab = max(0.0, float(self.get_parameter('w_crab').value))
        self.course_min_speed = max(0.0, float(self.get_parameter('course_min_speed').value))
        self.sideslip_deadband = max(0.0, float(self.get_parameter('sideslip_deadband').value))
        self.w_energy = float(self.get_parameter('w_energy').value)
        self.w_smooth = float(self.get_parameter('w_smooth').value)
        self.w_depth_action = max(0.0, float(self.get_parameter('w_depth_action').value))
        self.w_depth_smooth = max(0.0, float(self.get_parameter('w_depth_smooth').value))
        self.w_stall = float(self.get_parameter('w_stall').value)
        self.stall_min_episode_steps_to_check = max(0, int(self.get_parameter('stall_min_episode_steps_to_check').value))
        self.stall_consecutive_steps_to_fail = max(1, int(self.get_parameter('stall_consecutive_steps_to_fail').value))
        self.w_fail = float(self.get_parameter('w_fail').value)
        self.r_goal = float(self.get_parameter('r_goal').value)
        self.r_fail = float(self.get_parameter('r_fail').value)
        self.r_waypoint = float(self.get_parameter('r_waypoint').value)
        self.curriculum_enable_path_points = bool(self.get_parameter('curriculum_enable_path_points').value)
        self.curriculum_step_stage1_end = max(0, int(self.get_parameter('curriculum_step_stage1_end').value))
        self.curriculum_step_stage2_end = max(
            self.curriculum_step_stage1_end,
            int(self.get_parameter('curriculum_step_stage2_end').value),
        )
        self.curriculum_step_stage3_end = max(
            self.curriculum_step_stage2_end,
            int(self.get_parameter('curriculum_step_stage3_end').value),
        )
        self.curriculum_path_points_stage1 = max(2, int(self.get_parameter('curriculum_path_points_stage1').value))
        self.curriculum_path_points_stage2 = max(2, int(self.get_parameter('curriculum_path_points_stage2').value))
        self.curriculum_path_points_stage3 = max(2, int(self.get_parameter('curriculum_path_points_stage3').value))
        self.curriculum_path_points_stage4 = max(2, int(self.get_parameter('curriculum_path_points_stage4').value))
        self.curriculum_progress_corridor_lat_stage1 = max(1e-4, float(self.get_parameter('curriculum_progress_corridor_lat_stage1').value))
        self.curriculum_progress_corridor_lat_stage2 = max(1e-4, float(self.get_parameter('curriculum_progress_corridor_lat_stage2').value))
        self.curriculum_progress_corridor_lat_stage3 = max(1e-4, float(self.get_parameter('curriculum_progress_corridor_lat_stage3').value))
        self.curriculum_progress_corridor_lat_stage4 = max(1e-4, float(self.get_parameter('curriculum_progress_corridor_lat_stage4').value))
        self.curriculum_progress_corridor_depth_stage1 = max(1e-4, float(self.get_parameter('curriculum_progress_corridor_depth_stage1').value))
        self.curriculum_progress_corridor_depth_stage2 = max(1e-4, float(self.get_parameter('curriculum_progress_corridor_depth_stage2').value))
        self.curriculum_progress_corridor_depth_stage3 = max(1e-4, float(self.get_parameter('curriculum_progress_corridor_depth_stage3').value))
        self.curriculum_progress_corridor_depth_stage4 = max(1e-4, float(self.get_parameter('curriculum_progress_corridor_depth_stage4').value))
        self.curriculum_max_lateral_error_stage1 = max(1e-4, float(self.get_parameter('curriculum_max_lateral_error_stage1').value))
        self.curriculum_max_lateral_error_stage2 = max(1e-4, float(self.get_parameter('curriculum_max_lateral_error_stage2').value))
        self.curriculum_max_lateral_error_stage3 = max(1e-4, float(self.get_parameter('curriculum_max_lateral_error_stage3').value))
        self.curriculum_max_lateral_error_stage4 = max(1e-4, float(self.get_parameter('curriculum_max_lateral_error_stage4').value))
        self.curriculum_max_depth_error_stage1 = max(1e-4, float(self.get_parameter('curriculum_max_depth_error_stage1').value))
        self.curriculum_max_depth_error_stage2 = max(1e-4, float(self.get_parameter('curriculum_max_depth_error_stage2').value))
        self.curriculum_max_depth_error_stage3 = max(1e-4, float(self.get_parameter('curriculum_max_depth_error_stage3').value))
        self.curriculum_max_depth_error_stage4 = max(1e-4, float(self.get_parameter('curriculum_max_depth_error_stage4').value))

        self.progress_scale = max(1e-4, float(self.get_parameter('progress_scale').value))
        self.eps_s = max(0.0, float(self.get_parameter('eps_s').value))
        self.eps_v = max(0.0, float(self.get_parameter('eps_v').value))
        self.eps_b = max(0.0, float(self.get_parameter('eps_b').value))

        self.max_lateral_error = abs(float(self.get_parameter('max_lateral_error').value))
        self.max_depth_error = abs(float(self.get_parameter('max_depth_error').value))
        self.max_roll_rad = math.radians(abs(float(self.get_parameter('max_roll_deg').value)))
        self.max_pitch_rad = math.radians(abs(float(self.get_parameter('max_pitch_deg').value)))
        self.unstable_grace_steps_after_reset = max(0, int(self.get_parameter('unstable_grace_steps_after_reset').value))
        self.unstable_min_episode_steps_to_check = max(0, int(self.get_parameter('unstable_min_episode_steps_to_check').value))
        self.unstable_consecutive_steps_to_fail = max(1, int(self.get_parameter('unstable_consecutive_steps_to_fail').value))

        self.workspace_x_min = float(self.get_parameter('workspace_x_min').value)
        self.workspace_x_max = float(self.get_parameter('workspace_x_max').value)
        self.workspace_y_min = float(self.get_parameter('workspace_y_min').value)
        self.workspace_y_max = float(self.get_parameter('workspace_y_max').value)
        self.workspace_z_min = float(self.get_parameter('workspace_z_min').value)
        self.workspace_z_max = float(self.get_parameter('workspace_z_max').value)

        self.lookahead_steps = max(1, int(self.get_parameter('lookahead_steps').value))
        self.lookahead_obs_offsets = parse_positive_int_list(
            self.get_parameter('lookahead_obs_offsets').value,
            [2, 6, 10, 14],
        )
        self.lookahead_obs_xy_scale = max(1e-6, float(self.get_parameter('lookahead_obs_xy_scale').value))
        self.kappa_near_offset = max(1, int(self.get_parameter('kappa_near_offset').value))
        self.kappa_look_offset = max(1, int(self.get_parameter('kappa_look_offset').value))
        self.kappa_scale = max(1e-6, float(self.get_parameter('kappa_scale').value))
        self.dr_enable_thruster_gain = bool(self.get_parameter('dr_enable_thruster_gain').value)
        self.dr_surge_gain_min = float(self.get_parameter('dr_surge_gain_min').value)
        self.dr_surge_gain_max = float(self.get_parameter('dr_surge_gain_max').value)
        self.dr_vertical_gain_min = float(self.get_parameter('dr_vertical_gain_min').value)
        self.dr_vertical_gain_max = float(self.get_parameter('dr_vertical_gain_max').value)
        if self.dr_surge_gain_min > self.dr_surge_gain_max:
            self.dr_surge_gain_min, self.dr_surge_gain_max = self.dr_surge_gain_max, self.dr_surge_gain_min
        if self.dr_vertical_gain_min > self.dr_vertical_gain_max:
            self.dr_vertical_gain_min, self.dr_vertical_gain_max = self.dr_vertical_gain_max, self.dr_vertical_gain_min

        self.dr_enable_sensor_noise = bool(self.get_parameter('dr_enable_sensor_noise').value)
        self.dr_sensor_noise_std = max(0.0, float(self.get_parameter('dr_sensor_noise_std').value))

        self.dr_apply_flow_speed = bool(self.get_parameter('dr_apply_flow_speed').value)
        self.dr_apply_damping = bool(self.get_parameter('dr_apply_damping').value)
        self.dr_apply_delay = bool(self.get_parameter('dr_apply_delay').value)
        self.dr_apply_init_yaw_bias = bool(self.get_parameter('dr_apply_init_yaw_bias').value)
        self.dr_apply_init_depth_bias = bool(self.get_parameter('dr_apply_init_depth_bias').value)

        self.hydro_env_enable = bool(self.get_parameter('hydro_env_enable').value)
        self.hydro_env_enter_x = float(self.get_parameter('hydro_env_enter_x').value)
        self.hydro_env_exit_x = float(self.get_parameter('hydro_env_exit_x').value)
        if self.hydro_env_exit_x >= self.hydro_env_enter_x:
            self.get_logger().warning(
                'hydro_env_exit_x must be smaller than hydro_env_enter_x; using enter_x - 5.0'
            )
            self.hydro_env_exit_x = self.hydro_env_enter_x - 5.0
        self.hydro_env_transition_duration_sec = max(
            0.0,
            float(self.get_parameter('hydro_env_transition_duration_sec').value),
        )
        hydro_env_update_rate_hz = float(self.get_parameter('hydro_env_update_rate_hz').value)
        self.hydro_env_update_period_sec = 0.0 if hydro_env_update_rate_hz <= 0.0 else 1.0 / max(1e-3, hydro_env_update_rate_hz)
        self.hydro_env_min_delta = max(0.0, float(self.get_parameter('hydro_env_min_delta').value))
        self.hydro_env_service_prefix = str(self.get_parameter('hydro_env_service_prefix').value).strip()
        if not self.hydro_env_service_prefix:
            self.hydro_env_service_prefix = f'/{self.namespace}'
        if not self.hydro_env_service_prefix.startswith('/'):
            self.hydro_env_service_prefix = '/' + self.hydro_env_service_prefix
        self.hydro_env_service_prefix = self.hydro_env_service_prefix.rstrip('/')
        self.hydro_env_profiles = {
            'water': self._read_hydro_env_profile('hydro_env_water'),
            'glycerol': self._read_hydro_env_profile('hydro_env_glycerol'),
        }

        path_seed = int(self.get_parameter('path_seed').value)
        self.path_seed_base: Optional[int] = None if path_seed < 0 else int(path_seed)
        self.path_seed_strategy = str(self.get_parameter('path_seed_strategy').value).strip().lower()
        self.path_seed_stride = max(1, int(self.get_parameter('path_seed_stride').value))
        self.path_seed_min = int(self.get_parameter('path_seed_min').value)
        self.path_seed_max = int(self.get_parameter('path_seed_max').value)
        if self.path_seed_min > self.path_seed_max:
            self.path_seed_min, self.path_seed_max = self.path_seed_max, self.path_seed_min

        self.path_frame_id = str(self.get_parameter('path_frame_id').value)
        self.publish_path_on_reset = bool(self.get_parameter('publish_path_on_reset').value)
        self.path_publish_period_sec = max(0.0, float(self.get_parameter('path_publish_period_sec').value))
        self.pose_source = str(self.get_parameter('pose_source').value).strip().lower()
        if self.pose_source not in ('pose_gt', 'odom', 'both'):
            self.get_logger().warning(f'invalid pose_source={self.pose_source}, fallback to both')
            self.pose_source = 'both'
        self.enable_base_tf_broadcast = bool(self.get_parameter('enable_base_tf_broadcast').value)
        base_tf_max_rate_hz = float(self.get_parameter('base_tf_max_rate_hz').value)
        self.base_tf_min_period_sec = 0.0 if base_tf_max_rate_hz <= 0.0 else 1.0 / max(1e-3, base_tf_max_rate_hz)

        self.path = WaypointPathGenerator(
            path_type=str(self.get_parameter('path_type').value),
            depth=float(self.get_parameter('path_depth').value),
            num_points=int(self.get_parameter('path_num_points').value),
            line_step=float(self.get_parameter('path_line_step').value),
            circle_radius=float(self.get_parameter('path_circle_radius').value),
            min_depth=float(self.get_parameter('path_min_depth').value),
            max_depth=float(self.get_parameter('path_max_depth').value),
            min_horizontal_step=float(self.get_parameter('path_min_horizontal_step').value),
            max_horizontal_step=float(self.get_parameter('path_max_horizontal_step').value),
            max_climb_angle_deg=float(self.get_parameter('path_max_climb_angle_deg').value),
            min_waypoint_spacing=float(self.get_parameter('path_min_waypoint_spacing').value),
            spline_samples_per_segment=int(self.get_parameter('path_spline_samples_per_segment').value),
            default_seed=self.path_seed_base,
        )
        self.path_num_points_default = int(self.path.num_points)

        self.reset_use_set_entity_state = bool(self.get_parameter('reset_use_set_entity_state').value)
        self.reset_call_reset_world = bool(self.get_parameter('reset_call_reset_world').value)
        self.reset_call_reset_simulation = bool(self.get_parameter('reset_call_reset_simulation').value)
        self.entity_name = str(self.get_parameter('entity_name').value)
        self.bend_state_use_link_fallback = bool(self.get_parameter('bend_state_use_link_fallback').value)
        self.bend_state_joint_timeout_sec = max(
            0.0, float(self.get_parameter('bend_state_joint_timeout_sec').value)
        )
        front_link_param = str(self.get_parameter('bend_state_front_link_name').value).strip()
        back_link_param = str(self.get_parameter('bend_state_back_link_name').value).strip()
        self.bend_state_front_link_name = (
            front_link_param if front_link_param else f'{self.entity_name}::{self.namespace}/front_base_link'
        )
        self.bend_state_back_link_name = (
            back_link_param if back_link_param else f'{self.entity_name}::{self.namespace}/back_base_link'
        )
        self.reset_pose = {
            'x': float(self.get_parameter('reset_x').value),
            'y': float(self.get_parameter('reset_y').value),
            'z': float(self.get_parameter('reset_z').value),
            'roll': float(self.get_parameter('reset_roll').value),
            'pitch': float(self.get_parameter('reset_pitch').value),
            'yaw': float(self.get_parameter('reset_yaw').value),
        }

        self.collision_topic = str(self.get_parameter('collision_topic').value).strip()

        # ROS interfaces
        self.pose_sub = None
        self.odom_sub = None
        enabled_pose_topics: List[str] = []
        if self.pose_source in ('pose_gt', 'both'):
            self.pose_sub = self.create_subscription(
                Odometry,
                f'/{ns}/pose_gt',
                lambda msg: self._on_pose(msg, 'pose_gt'),
                20,
            )
            enabled_pose_topics.append(f'/{ns}/pose_gt')
        if self.pose_source in ('odom', 'both'):
            self.odom_sub = self.create_subscription(
                Odometry,
                f'/{ns}/odom',
                lambda msg: self._on_pose(msg, 'odom'),
                20,
            )
            enabled_pose_topics.append(f'/{ns}/odom')
        self.joint_sub = self.create_subscription(JointState, f'/{ns}/joint_states', self._on_joint_state, 20)
        self.link_states_sub = None
        if self.bend_state_use_link_fallback:
            link_qos = QoSProfile(
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=5,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
            )
            self.link_states_sub = self.create_subscription(LinkStates, '/gazebo/link_states', self._on_link_states, link_qos)
        self.collision_sub = None
        if self.collision_topic:
            self.collision_sub = self.create_subscription(Bool, self.collision_topic, self._on_collision_flag, 20)

        self.tf_broadcaster = TransformBroadcaster(self) if self.enable_base_tf_broadcast else None

        self.get_logger().info(f'pose input topics enabled: {", ".join(enabled_pose_topics) if enabled_pose_topics else "none"}')

        self.pub_t0 = self.create_publisher(FloatStamped, f'/{ns}/thrusters/id_0/input', 20)
        self.pub_t1 = self.create_publisher(FloatStamped, f'/{ns}/thrusters/id_1/input', 20)
        self.pub_t2 = self.create_publisher(FloatStamped, f'/{ns}/thrusters/id_2/input', 20)
        self.pub_mid = self.create_publisher(Float64, f'/{ns}/mid_yaw/position_cmd', 20)

        path_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pub_waypoint_path = self.create_publisher(Path, f'/{ns}/rt_bridge/waypoint_path', path_qos)
        self.pub_spline_path = self.create_publisher(Path, f'/{ns}/rt_bridge/spline_path', path_qos)

        self.reset_world_cli = self.create_client(Empty, '/gazebo/reset_world')
        self.reset_sim_cli = self.create_client(Empty, '/gazebo/reset_simulation')
        self.set_entity_cli = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        self.hydro_env_clients = {
            key: self.create_client(SetFloat, f'{self.hydro_env_service_prefix}/{service_name}')
            for key, service_name in HYDRO_ENV_PARAMS
        }

        self._state_lock = threading.Lock()
        self._episode_lock = threading.Lock()
        self._hydro_env_lock = threading.Lock()

        self._latest_pose: Optional[Odometry] = None
        self._latest_pose_source = ''
        self._latest_delta = 0.0
        self._latest_delta_dot = 0.0
        self._latest_delta_source = 'init'
        self._last_delta_time = 0.0
        self._last_delta_value = 0.0
        self._latest_link_delta = 0.0
        self._latest_link_delta_dot = 0.0
        self._last_link_delta_time = 0.0
        self._last_link_delta_value = 0.0
        self._link_state_indices: Optional[Tuple[int, int]] = None
        self._collision_flag = False

        self._path_points: List[Tuple[float, float, float]] = []
        self._path_s: List[float] = []
        self._path_initialized = False

        self._step_count = 0
        self._last_action = [0.0, 0.0, 0.0]
        self._a_cmd_prev = [0.0, 0.0, 0.0]
        self._a_filt_prev = [0.0, 0.0, 0.0]

        self._u_ref = self.u0
        self._delta_ref = 0.0
        self._z_ref = self.reset_pose['z']

        self._surge_int = 0.0
        self._depth_int = 0.0
        self._surge_cmd_prev = 0.0
        self._depth_cmd_prev = 0.0
        self._bend_cmd = 0.0
        self._bend_rate_cmd = 0.0
        self._u_prev = 0.0

        self._dr_surge_gain = 1.0
        self._dr_vertical_gain = 1.0
        self._dr_sensor_noise_std = 0.0
        self.obs_base_dim = 28
        self.obs_dim = self.obs_base_dim + 4 * len(self.lookahead_obs_offsets)

        self._last_advanced_index = -1
        self._next_major_waypoint_index = 1
        self._path_complete_logged = False
        self._last_path_seed: Optional[int] = None
        self._last_path_seed_source = 'none'
        self._last_train_step = 0
        self._curriculum_stage = 'fixed'
        self._curriculum_points_active = int(self.path.num_points)
        self._curriculum_progress_corridor_lat_active = float(self.progress_corridor_lat)
        self._curriculum_progress_corridor_depth_active = float(self.progress_corridor_depth)
        self._curriculum_max_lateral_error_active = float(self.max_lateral_error)
        self._curriculum_max_depth_error_active = float(self.max_depth_error)
        self._unstable_consecutive_count = 0
        self._stall_consecutive_count = 0
        self._last_control_cmd = [0.0, 0.0, 0.0]
        self._inc_cursor = 0
        self._rng = random.Random(self.path_seed_base)
        self._sys_rng = random.SystemRandom()

        self._hydro_env_current_name = 'water'
        self._hydro_env_target_name = 'water'
        self._hydro_env_current_profile = dict(self.hydro_env_profiles['water'])
        self._hydro_env_transition_start_profile = dict(self.hydro_env_profiles['water'])
        self._hydro_env_transition_target_profile = dict(self.hydro_env_profiles['water'])
        self._hydro_env_transition_start_time = time.time()
        self._hydro_env_transition_active = False
        self._hydro_env_last_sent: Dict[str, Optional[float]] = {key: None for key, _ in HYDRO_ENV_PARAMS}
        self._hydro_env_last_service_warning_time = 0.0

        self._path_pub_timer = None
        if self.path_publish_period_sec > 0.0:
            self._path_pub_timer = self.create_timer(self.path_publish_period_sec, self._on_path_publish_timer)
        self._hydro_env_timer = None
        if self.hydro_env_enable and self.hydro_env_update_period_sec > 0.0:
            self._hydro_env_timer = self.create_timer(self.hydro_env_update_period_sec, self._on_hydro_env_timer)
            self._force_hydro_env_profile('water', reason='startup')
        self._last_tf_pub_time = 0.0

        self._tcp_server: Optional[_BridgeTCPServer] = None
        self._tcp_thread: Optional[threading.Thread] = None
        self._start_tcp_server()

    # ----------------------------- Hydrodynamic environment -----------------------------
    def _read_hydro_env_profile(self, prefix: str) -> Dict[str, float]:
        return {
            key: float(self.get_parameter(f'{prefix}.{key}').value)
            for key, _ in HYDRO_ENV_PARAMS
        }

    def _set_hydro_env_target(self, target_name: str, reason: str) -> None:
        if target_name not in self.hydro_env_profiles:
            self.get_logger().warning(f'unknown hydro environment target: {target_name}')
            return

        now = time.time()
        with self._hydro_env_lock:
            if target_name == self._hydro_env_target_name and self._hydro_env_transition_active:
                return
            if target_name == self._hydro_env_current_name and not self._hydro_env_transition_active:
                return

            self._hydro_env_target_name = target_name
            self._hydro_env_transition_start_profile = dict(self._hydro_env_current_profile)
            self._hydro_env_transition_target_profile = dict(self.hydro_env_profiles[target_name])
            self._hydro_env_transition_start_time = now
            self._hydro_env_transition_active = self.hydro_env_transition_duration_sec > 0.0

            if not self._hydro_env_transition_active:
                self._hydro_env_current_name = target_name
                self._hydro_env_current_profile = dict(self._hydro_env_transition_target_profile)

        self.get_logger().info(
            'hydro env transition target=%s reason=%s duration=%.2fs'
            % (target_name, reason, self.hydro_env_transition_duration_sec)
        )

    def _force_hydro_env_profile(self, target_name: str, reason: str) -> None:
        if target_name not in self.hydro_env_profiles:
            self.get_logger().warning(f'unknown hydro environment target: {target_name}')
            return

        with self._hydro_env_lock:
            self._hydro_env_current_name = target_name
            self._hydro_env_target_name = target_name
            self._hydro_env_current_profile = dict(self.hydro_env_profiles[target_name])
            self._hydro_env_transition_start_profile = dict(self._hydro_env_current_profile)
            self._hydro_env_transition_target_profile = dict(self._hydro_env_current_profile)
            self._hydro_env_transition_start_time = time.time()
            self._hydro_env_transition_active = False

        self.get_logger().info(f'hydro env forced to {target_name} reason={reason}')
        self._publish_hydro_env_profile(dict(self.hydro_env_profiles[target_name]), force=True)

    def _update_hydro_env_target_from_x(self, x: float) -> None:
        if not self.hydro_env_enable:
            return

        with self._hydro_env_lock:
            target_name = self._hydro_env_target_name

        if target_name == 'water' and x > self.hydro_env_enter_x:
            self._set_hydro_env_target('glycerol', reason=f'x={x:.3f}>enter_x={self.hydro_env_enter_x:.3f}')
        elif target_name == 'glycerol' and x < self.hydro_env_exit_x:
            self._set_hydro_env_target('water', reason=f'x={x:.3f}<exit_x={self.hydro_env_exit_x:.3f}')

    def _on_hydro_env_timer(self) -> None:
        if not self.hydro_env_enable:
            return

        now = time.time()
        with self._hydro_env_lock:
            if self._hydro_env_transition_active:
                if self.hydro_env_transition_duration_sec <= 0.0:
                    alpha = 1.0
                else:
                    alpha = (now - self._hydro_env_transition_start_time) / self.hydro_env_transition_duration_sec
                if alpha >= 1.0:
                    profile = dict(self._hydro_env_transition_target_profile)
                    self._hydro_env_current_profile = dict(profile)
                    self._hydro_env_current_name = self._hydro_env_target_name
                    self._hydro_env_transition_active = False
                    self.get_logger().info(f'hydro env transition complete: {self._hydro_env_current_name}')
                else:
                    profile = interpolate_profile(
                        self._hydro_env_transition_start_profile,
                        self._hydro_env_transition_target_profile,
                        alpha,
                    )
                    self._hydro_env_current_profile = dict(profile)
            else:
                profile = dict(self._hydro_env_current_profile)

        self._publish_hydro_env_profile(profile, force=False)

    def _publish_hydro_env_profile(self, profile: Dict[str, float], force: bool = False) -> None:
        missing_services: List[str] = []

        for key, service_name in HYDRO_ENV_PARAMS:
            value = float(profile[key])
            last_value = self._hydro_env_last_sent.get(key)
            if not force and last_value is not None and abs(value - float(last_value)) < self.hydro_env_min_delta:
                continue

            client = self.hydro_env_clients[key]
            if not client.service_is_ready():
                missing_services.append(client.srv_name)
                continue

            req = SetFloat.Request()
            req.data = value
            future = client.call_async(req)
            future.add_done_callback(
                lambda fut, param_key=key, param_value=value, srv_name=client.srv_name: self._on_hydro_env_set_done(
                    fut,
                    param_key,
                    param_value,
                    srv_name,
                )
            )
            self._hydro_env_last_sent[key] = value

        if missing_services:
            now = time.time()
            if now - self._hydro_env_last_service_warning_time > 5.0:
                self._hydro_env_last_service_warning_time = now
                preview = ', '.join(missing_services[:3])
                suffix = '' if len(missing_services) <= 3 else f', ... ({len(missing_services)} total)'
                self.get_logger().warning(f'hydro env services not ready: {preview}{suffix}')

    def _on_hydro_env_set_done(self, future: Any, param_key: str, param_value: float, srv_name: str) -> None:
        try:
            result = future.result()
        except Exception as exc:
            self.get_logger().warning(f'hydro env service failed {srv_name}: {type(exc).__name__}: {exc}')
            self._hydro_env_last_sent[param_key] = None
            return

        if result is None or not result.success:
            message = '' if result is None else result.message
            self.get_logger().warning(f'hydro env service rejected {srv_name}={param_value:.6g}: {message}')
            self._hydro_env_last_sent[param_key] = None

    # ----------------------------- TCP bridge -----------------------------
    def _start_tcp_server(self) -> None:
        self._tcp_server = _BridgeTCPServer((self.tcp_host, self.tcp_port), _BridgeRequestHandler, self)
        self._tcp_thread = threading.Thread(target=self._tcp_server.serve_forever, daemon=True)
        self._tcp_thread.start()
        self.get_logger().info(f'rt_bridge listening on tcp://{self.tcp_host}:{self.tcp_port}')

    def shutdown_tcp_server(self) -> None:
        if self._tcp_server is not None:
            self._tcp_server.shutdown()
            self._tcp_server.server_close()
            self._tcp_server = None
        if self._tcp_thread is not None:
            self._tcp_thread.join(timeout=1.0)
            self._tcp_thread = None

    def handle_tcp_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        cmd = str(request.get('cmd', '')).strip().lower()
        with self._episode_lock:
            if cmd == 'ping':
                return {'ok': True, 'msg': 'pong'}
            if cmd == 'get_obs':
                obs, info = self._build_observation()
                return {'ok': True, 'obs': obs, 'info': info}
            if cmd == 'get_path':
                return {
                    'ok': True,
                    'frame_id': self.path_frame_id,
                    'path_seed': self._last_path_seed,
                    'path_seed_source': self._last_path_seed_source,
                    'path': self.path.get_path_payload(),
                    'topics': {
                        'waypoint_path': f'/{self.namespace}/rt_bridge/waypoint_path',
                        'spline_path': f'/{self.namespace}/rt_bridge/spline_path',
                    },
                }
            if cmd == 'prepare_path_dispatch':
                target = str(request.get('target', 'rl')).strip().lower() or 'rl'
                payload = self.path.build_dispatch_payload(target)
                payload['frame_id'] = self.path_frame_id
                payload['path_seed'] = self._last_path_seed
                payload['path_seed_source'] = self._last_path_seed_source
                payload['topics'] = {
                    'waypoint_path': f'/{self.namespace}/rt_bridge/waypoint_path',
                    'spline_path': f'/{self.namespace}/rt_bridge/spline_path',
                }
                return {'ok': True, 'payload': payload}
            if cmd == 'preview_path':
                if not self._path_initialized or bool(request.get('regenerate', False)):
                    seed, source = self._resolve_path_seed(request)
                    self._regenerate_path(
                        (
                            float(self.reset_pose['x']),
                            float(self.reset_pose['y']),
                            float(self.reset_pose['z']),
                        ),
                        seed,
                        source,
                        reason='preview_path',
                    )
                self._publish_path_preview()
                return {
                    'ok': True,
                    'preview_published': True,
                    'frame_id': self.path_frame_id,
                    'path_seed': self._last_path_seed,
                    'path_seed_source': self._last_path_seed_source,
                    'topics': {
                        'waypoint_path': f'/{self.namespace}/rt_bridge/waypoint_path',
                        'spline_path': f'/{self.namespace}/rt_bridge/spline_path',
                    },
                }
            if cmd == 'reset':
                return self._reset_episode(request)
            if cmd == 'step':
                return self._step_episode(request)
            return {'ok': False, 'error': f'unknown cmd: {cmd}'}

    # ----------------------------- Seed and reset -----------------------------
    def _resolve_path_seed(self, request: Dict[str, Any]) -> Tuple[Optional[int], str]:
        request_seed = request.get('seed', request.get('path_seed', None))
        if request_seed is not None:
            try:
                return int(request_seed), 'request'
            except Exception:
                self.get_logger().warning(f'invalid seed in request: {request_seed}')

        strategy = str(request.get('seed_strategy', self.path_seed_strategy)).strip().lower()

        if strategy == 'none':
            return None, 'none'
        if strategy == 'fixed':
            base = 0 if self.path_seed_base is None else int(self.path_seed_base)
            return base, 'fixed'
        if strategy == 'incremental':
            base = 0 if self.path_seed_base is None else int(self.path_seed_base)
            out = base + self._inc_cursor
            self._inc_cursor += self.path_seed_stride
            return out, 'incremental'
        if strategy == 'time':
            return int(time.time_ns() & 0x7FFFFFFF), 'time'

        if strategy != 'random':
            self.get_logger().warning(f'unknown seed strategy {strategy}, fallback to random')

        return self._sys_rng.randint(self.path_seed_min, self.path_seed_max), 'random'

    def _resolve_reset_pose(self, request: Dict[str, Any]) -> Dict[str, float]:
        pose = dict(self.reset_pose)
        for key in ('x', 'y', 'z', 'roll', 'pitch', 'yaw'):
            raw = request.get(key, request.get(f'reset_{key}', None))
            if raw is None:
                continue
            try:
                pose[key] = float(raw)
            except Exception:
                self.get_logger().warning(f'invalid reset pose field {key}: {raw}')
        return pose

    def _resolve_curriculum_profile(self, request: Dict[str, Any]) -> Tuple[int, str, int, float, float, float, float]:
        curriculum_override = request.get('curriculum_enable_path_points', None)
        if isinstance(curriculum_override, bool):
            curriculum_enabled = curriculum_override
        else:
            curriculum_enabled = self.curriculum_enable_path_points

        requested_train_step = request.get('train_step', request.get('global_step', self._last_train_step))
        train_step = self._last_train_step
        try:
            train_step = max(0, int(requested_train_step))
        except Exception:
            train_step = self._last_train_step

        if not curriculum_enabled:
            return (
                int(self.path_num_points_default),
                'fixed',
                int(train_step),
                float(self.progress_corridor_lat),
                float(self.progress_corridor_depth),
                float(self.max_lateral_error),
                float(self.max_depth_error),
            )

        if train_step < self.curriculum_step_stage1_end:
            return (
                int(self.curriculum_path_points_stage1),
                'stage1',
                int(train_step),
                float(self.curriculum_progress_corridor_lat_stage1),
                float(self.curriculum_progress_corridor_depth_stage1),
                float(self.curriculum_max_lateral_error_stage1),
                float(self.curriculum_max_depth_error_stage1),
            )
        if train_step < self.curriculum_step_stage2_end:
            return (
                int(self.curriculum_path_points_stage2),
                'stage2',
                int(train_step),
                float(self.curriculum_progress_corridor_lat_stage2),
                float(self.curriculum_progress_corridor_depth_stage2),
                float(self.curriculum_max_lateral_error_stage2),
                float(self.curriculum_max_depth_error_stage2),
            )
        if train_step < self.curriculum_step_stage3_end:
            return (
                int(self.curriculum_path_points_stage3),
                'stage3',
                int(train_step),
                float(self.curriculum_progress_corridor_lat_stage3),
                float(self.curriculum_progress_corridor_depth_stage3),
                float(self.curriculum_max_lateral_error_stage3),
                float(self.curriculum_max_depth_error_stage3),
            )
        return (
            int(self.curriculum_path_points_stage4),
            'stage4',
            int(train_step),
            float(self.curriculum_progress_corridor_lat_stage4),
            float(self.curriculum_progress_corridor_depth_stage4),
            float(self.curriculum_max_lateral_error_stage4),
            float(self.curriculum_max_depth_error_stage4),
        )

    def _sample_domain_randomization(self) -> None:
        if self.dr_enable_thruster_gain:
            self._dr_surge_gain = self._sys_rng.uniform(self.dr_surge_gain_min, self.dr_surge_gain_max)
            self._dr_vertical_gain = self._sys_rng.uniform(self.dr_vertical_gain_min, self.dr_vertical_gain_max)
        else:
            self._dr_surge_gain = 1.0
            self._dr_vertical_gain = 1.0

        self._dr_sensor_noise_std = self.dr_sensor_noise_std if self.dr_enable_sensor_noise else 0.0

        self.get_logger().info(
            'domain_randomization applied: '
            f'surge_gain={self._dr_surge_gain:.3f}, vertical_gain={self._dr_vertical_gain:.3f}, '
            f'sensor_noise_std={self._dr_sensor_noise_std:.4f}; '
            f'not_applied(flow={self.dr_apply_flow_speed}, damping={self.dr_apply_damping}, delay={self.dr_apply_delay}, '
            f'init_yaw_bias={self.dr_apply_init_yaw_bias}, init_depth_bias={self.dr_apply_init_depth_bias})'
        )

    def _reset_controller_states(self, z0: float) -> None:
        self._last_action = [0.0, 0.0, 0.0]
        self._a_cmd_prev = [0.0, 0.0, 0.0]
        self._a_filt_prev = [0.0, 0.0, 0.0]

        self._u_ref = self.u0
        self._delta_ref = 0.0
        self._z_ref = float(z0)

        self._surge_int = 0.0
        self._depth_int = 0.0
        self._surge_cmd_prev = 0.0
        self._depth_cmd_prev = 0.0

        self._bend_cmd = 0.0
        self._bend_rate_cmd = 0.0
        self._u_prev = 0.0

        self._last_advanced_index = -1
        self._next_major_waypoint_index = 1
        self._path_complete_logged = False

    def _major_waypoint_hits(self, position: Sequence[float], tolerance: float) -> int:
        waypoints = self.path.get_waypoints()
        if not waypoints:
            return 0

        idx = max(1, int(self._next_major_waypoint_index))
        hits = 0
        tol = max(0.0, float(tolerance))
        px = float(position[0])
        py = float(position[1])
        pz = float(position[2])

        while idx < len(waypoints):
            tx, ty, tz = waypoints[idx]
            dist = math.sqrt((tx - px) ** 2 + (ty - py) ** 2 + (tz - pz) ** 2)
            if dist > tol:
                break
            hits += 1
            idx += 1

        if hits > 0:
            self._next_major_waypoint_index = idx

        return hits

    def _zero_actuator_outputs(self) -> None:
        self._surge_cmd_prev = 0.0
        self._depth_cmd_prev = 0.0
        self._bend_cmd = 0.0
        self._bend_rate_cmd = 0.0
        self._publish_low_level(0.0, 0.0, 0.0, 0.0)

    def _rebuild_path_cache(self) -> None:
        points = self.path.get_spline_points()
        if not points:
            points = self.path.get_waypoints()
        self._path_points = [(float(x), float(y), float(z)) for x, y, z in points]

        self._path_s = []
        if not self._path_points:
            return

        self._path_s.append(0.0)
        for i in range(1, len(self._path_points)):
            seg = math.dist(self._path_points[i - 1], self._path_points[i])
            self._path_s.append(self._path_s[-1] + seg)

    def _regenerate_path(
        self,
        start_position: Sequence[float],
        seed: Optional[int],
        seed_source: str,
        reason: str,
    ) -> None:
        self.path.reset(start_position, seed=seed)
        self._path_initialized = True
        self._last_path_seed = seed
        self._last_path_seed_source = seed_source
        self._rebuild_path_cache()

        self.get_logger().info(
            'path regenerated reason=%s seed_source=%s seed=%s waypoints=%d spline_points=%d tracking_points=%d'
            % (
                reason,
                seed_source,
                'None' if seed is None else str(seed),
                self.path.waypoint_count,
                self.path.spline_size,
                self.path.size,
            )
        )

        if self.publish_path_on_reset:
            self._publish_path_preview()

    # ----------------------------- ROS callbacks -----------------------------
    def _on_pose(self, msg: Odometry, source: str = '') -> None:
        with self._state_lock:
            self._latest_pose = msg
            self._latest_pose_source = source

        self._publish_base_tf(msg)
        self._update_hydro_env_target_from_x(float(msg.pose.pose.position.x))

        if not self._path_initialized:
            p = msg.pose.pose.position
            seed, source = self._resolve_path_seed({})
            self._regenerate_path((p.x, p.y, p.z), seed, source, reason='first_pose')

    def _on_joint_state(self, msg: JointState) -> None:
        idx = None
        for i, name in enumerate(msg.name):
            if 'mid_yaw_joint' in name:
                idx = i
                break
        if idx is None:
            return

        now = time.time()
        delta = self._latest_delta
        delta_dot = self._latest_delta_dot

        if idx < len(msg.position):
            delta = float(msg.position[idx])

        if idx < len(msg.velocity):
            delta_dot = float(msg.velocity[idx])
        else:
            dt = max(1e-3, now - self._last_delta_time)
            delta_dot = (delta - self._last_delta_value) / dt

        with self._state_lock:
            self._latest_delta = delta
            self._latest_delta_dot = delta_dot
            self._latest_delta_source = 'joint_states'
            self._last_delta_time = now
            self._last_delta_value = delta

    def _on_link_states(self, msg: LinkStates) -> None:
        indices = self._link_state_indices
        if indices is None:
            try:
                indices = (
                    msg.name.index(self.bend_state_front_link_name),
                    msg.name.index(self.bend_state_back_link_name),
                )
                self._link_state_indices = indices
            except ValueError:
                return

        front_idx, back_idx = indices
        if front_idx >= len(msg.pose) or back_idx >= len(msg.pose):
            self._link_state_indices = None
            return

        qf_msg = msg.pose[front_idx].orientation
        qb_msg = msg.pose[back_idx].orientation
        q_front = (qf_msg.x, qf_msg.y, qf_msg.z, qf_msg.w)
        q_back = (qb_msg.x, qb_msg.y, qb_msg.z, qb_msg.w)
        q_rel = quat_multiply(quat_inverse(q_front), q_back)
        _, _, delta = quat_to_euler(*q_rel)
        delta = wrap_to_pi(delta)

        now = time.time()
        dt = max(1e-3, now - self._last_link_delta_time) if self._last_link_delta_time > 0.0 else 1e-3
        delta_dot = (delta - self._last_link_delta_value) / dt if self._last_link_delta_time > 0.0 else 0.0

        with self._state_lock:
            self._latest_link_delta = delta
            self._latest_link_delta_dot = delta_dot
            self._last_link_delta_time = now
            self._last_link_delta_value = delta

    def _on_collision_flag(self, msg: Bool) -> None:
        with self._state_lock:
            self._collision_flag = bool(msg.data)

    def _on_path_publish_timer(self) -> None:
        if self._path_initialized:
            self._publish_path_preview()

    # ----------------------------- State and geometry -----------------------------
    def _get_vehicle_state(self) -> Optional[Dict[str, float]]:
        now = time.time()
        with self._state_lock:
            pose = self._latest_pose
            joint_delta = float(self._latest_delta)
            joint_delta_dot = float(self._latest_delta_dot)
            link_delta = float(self._latest_link_delta)
            link_delta_dot = float(self._latest_link_delta_dot)
            last_joint_time = float(self._last_delta_time)
            last_link_time = float(self._last_link_delta_time)
            delta_source = str(self._latest_delta_source)
            collision = bool(self._collision_flag)

        if pose is None:
            return None

        use_link_delta = (
            self.bend_state_use_link_fallback
            and last_link_time > 0.0
            and (last_joint_time <= 0.0 or (now - last_joint_time) > self.bend_state_joint_timeout_sec)
        )
        if use_link_delta:
            delta = link_delta
            delta_dot = link_delta_dot
            delta_source = 'link_states'
        else:
            delta = joint_delta
            delta_dot = joint_delta_dot

        p = pose.pose.pose.position
        q = pose.pose.pose.orientation
        tw = pose.twist.twist

        roll, pitch, yaw = quat_to_euler(q.x, q.y, q.z, q.w)

        u = float(tw.linear.x)
        v = float(tw.linear.y)
        w = float(tw.linear.z)
        r = float(tw.angular.z)

        if self._dr_sensor_noise_std > 0.0:
            sigma = self._dr_sensor_noise_std
            u += self._rng.gauss(0.0, sigma)
            v += self._rng.gauss(0.0, sigma)
            w += self._rng.gauss(0.0, sigma)
            r += self._rng.gauss(0.0, sigma)
            delta += self._rng.gauss(0.0, sigma)
            delta_dot += self._rng.gauss(0.0, sigma)

        return {
            'x': float(p.x),
            'y': float(p.y),
            'z': float(p.z),
            'roll': float(roll),
            'pitch': float(pitch),
            'yaw': float(yaw),
            'u': u,
            'v': v,
            'w': w,
            'r': r,
            'z_dot': w,
            'delta': delta,
            'delta_dot': delta_dot,
            'delta_source': delta_source,
            'collision': collision,
        }

    def _nearest_path_index(self, x: float, y: float, z: float) -> int:
        if not self._path_points:
            return 0
        best_i = 0
        best_d2 = float('inf')
        for i, (px, py, pz) in enumerate(self._path_points):
            d2 = (x - px) * (x - px) + (y - py) * (y - py) + (z - pz) * (z - pz)
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
        return best_i

    def _path_heading_at(self, idx: int) -> float:
        if not self._path_points:
            return 0.0
        if idx <= 0:
            a = self._path_points[0]
            b = self._path_points[min(1, len(self._path_points) - 1)]
        elif idx >= len(self._path_points) - 1:
            a = self._path_points[max(0, len(self._path_points) - 2)]
            b = self._path_points[-1]
        else:
            a = self._path_points[idx - 1]
            b = self._path_points[idx + 1]
        return math.atan2(b[1] - a[1], b[0] - a[0])

    def _compute_tracking(self, state: Dict[str, float]) -> Dict[str, Any]:
        if not self._path_points:
            return {
                'near_idx': 0,
                'look_idx': 0,
                'near_point': (state['x'], state['y'], state['z']),
                'look_point': (state['x'], state['y'], state['z']),
                'p_near_b': (0.0, 0.0, 0.0),
                'p_look_b': (0.0, 0.0, 0.0),
                'psi_near': 0.0,
                'psi_look': 0.0,
                's': 0.0,
                'e_lat': 0.0,
                'z_path': state['z'],
                'e_depth_path': 0.0,
                'kappa_near': 0.0,
                'kappa_look': 0.0,
            }

        near_idx = self._nearest_path_index(state['x'], state['y'], state['z'])
        look_idx = min(near_idx + self.lookahead_steps, len(self._path_points) - 1)

        near_point = self._path_points[near_idx]
        look_point = self._path_points[look_idx]

        dx_n = near_point[0] - state['x']
        dy_n = near_point[1] - state['y']
        dz_n = near_point[2] - state['z']
        dx_l = look_point[0] - state['x']
        dy_l = look_point[1] - state['y']
        dz_l = look_point[2] - state['z']

        p_near_b = rotate_world_to_body(dx_n, dy_n, dz_n, state['yaw'])
        p_look_b = rotate_world_to_body(dx_l, dy_l, dz_l, state['yaw'])

        psi_path_near = self._path_heading_at(near_idx)
        psi_path_look = self._path_heading_at(look_idx)

        psi_err_near = wrap_to_pi(psi_path_near - state['yaw'])
        psi_err_look = wrap_to_pi(psi_path_look - state['yaw'])

        nx = -math.sin(psi_path_near)
        ny = math.cos(psi_path_near)
        e_lat = (state['x'] - near_point[0]) * nx + (state['y'] - near_point[1]) * ny

        z_path = near_point[2]
        e_depth_path = state['z'] - z_path

        kappa_near = self._path_curvature_at(near_idx, self.kappa_near_offset)
        kappa_look = self._path_curvature_at(look_idx, self.kappa_look_offset)

        s_cur = self._path_s[near_idx] if near_idx < len(self._path_s) else 0.0

        return {
            'near_idx': near_idx,
            'look_idx': look_idx,
            'near_point': near_point,
            'look_point': look_point,
            'p_near_b': p_near_b,
            'p_look_b': p_look_b,
            'psi_near': psi_err_near,
            'psi_look': psi_err_look,
            's': s_cur,
            'e_lat': e_lat,
            'z_path': z_path,
            'e_depth_path': e_depth_path,
            'kappa_near': kappa_near,
            'kappa_look': kappa_look,
        }

    def _path_curvature_at(self, center_idx: int, offset: int) -> float:
        if not self._path_points:
            return 0.0

        n = len(self._path_points)
        if n <= 2:
            return 0.0

        d = max(1, int(offset))
        i0 = max(0, center_idx - d)
        i1 = min(n - 1, center_idx + d)
        if i1 <= i0:
            return 0.0

        psi0 = self._path_heading_at(i0)
        psi1 = self._path_heading_at(i1)
        dpsi = wrap_to_pi(psi1 - psi0)

        if i0 < len(self._path_s) and i1 < len(self._path_s):
            ds = abs(float(self._path_s[i1]) - float(self._path_s[i0]))
        else:
            p0 = self._path_points[i0]
            p1 = self._path_points[i1]
            ds = math.dist(p0, p1)

        return float(dpsi / max(1e-6, ds))

    def _motion_alignment(self, state: Dict[str, float], tracking: Dict[str, Any]) -> Dict[str, float]:
        u = float(state.get('u', 0.0))
        v = float(state.get('v', 0.0))
        horizontal_speed = math.sqrt(u * u + v * v)
        beta = math.atan2(v, max(abs(u), 1e-6))
        heading_err = float(tracking.get('psi_look', 0.0))
        course_err = wrap_to_pi(heading_err - beta)
        return {
            'horizontal_speed': float(horizontal_speed),
            'sideslip_beta': float(beta),
            'course_err': float(course_err),
        }

    def _horizontal_lookahead_obs(self, state: Dict[str, float], tracking: Dict[str, Any]) -> List[float]:
        features: List[float] = []
        if not self._path_points:
            return [0.0] * (4 * len(self.lookahead_obs_offsets))

        near_idx = int(tracking.get('near_idx', 0))
        near_idx = max(0, min(near_idx, len(self._path_points) - 1))
        scale = max(1e-6, self.lookahead_obs_xy_scale)

        for offset in self.lookahead_obs_offsets:
            idx = min(near_idx + int(offset), len(self._path_points) - 1)
            point = self._path_points[idx]
            dx = point[0] - state['x']
            dy = point[1] - state['y']
            x_b, y_b, _ = rotate_world_to_body(dx, dy, 0.0, state['yaw'])
            psi_err = wrap_to_pi(self._path_heading_at(idx) - state['yaw'])
            features.extend([
                clamp(x_b / scale, -1.0, 1.0),
                clamp(y_b / scale, -1.0, 1.0),
                math.sin(psi_err),
                math.cos(psi_err),
            ])

        return features

    # ----------------------------- Control -----------------------------
    def _rate_limit(self, value: float, prev: float, rate_limit: float, dt: float) -> float:
        max_step = max(0.0, rate_limit) * dt
        return prev + clamp(value - prev, -max_step, max_step)

    def _filter_outer_action(self, action_raw: Sequence[float], dt: float) -> List[float]:
        values = [float(v) for v in list(action_raw)[:3]]
        while len(values) < 3:
            values.append(0.0)
        values = [clamp(v, -1.0, 1.0) for v in values]

        limited = [0.0, 0.0, 0.0]
        for i in range(3):
            limited[i] = self._rate_limit(values[i], self._a_cmd_prev[i], self.action_rate_limits[i], dt)

        self._a_cmd_prev = limited
        self._a_filt_prev = list(limited)
        return limited

    def _compute_low_level_commands(
        self,
        action_outer: Sequence[float],
        state: Dict[str, float],
        tracking: Dict[str, Any],
        dt: float,
    ) -> Tuple[float, float, float, float, Dict[str, float]]:
        # Action mapping
        a_surge, a_bend, a_depth = action_outer
        surge_action = self.surge_action_sign * float(a_surge)

        self._u_ref = self.u0 + surge_action * self.delta_u_max

        self._delta_ref = clamp(a_bend * self.delta_max_rad, -self.delta_max_rad, self.delta_max_rad)

        z_ref_cmd = float(tracking['z_path']) + a_depth * self.delta_z_max
        alpha_z = dt / (self.depth_ref_filter_tau + dt)
        self._z_ref += alpha_z * (z_ref_cmd - self._z_ref)

        # Surge PI/PID
        u_err = self._u_ref - state['u']
        u_dot = (state['u'] - self._u_prev) / max(1e-3, dt)
        surge_raw = self.surge_kp * u_err + self.surge_ki * self._surge_int - self.surge_kd * u_dot
        surge_sat = clamp(surge_raw, -self.surge_thrust_limit, self.surge_thrust_limit)
        surge_cmd = self._rate_limit(surge_sat, self._surge_cmd_prev, self.surge_thrust_rate_limit, dt)

        self._surge_int += (u_err + self.surge_antiwindup * (surge_cmd - surge_raw)) * dt
        self._surge_int = clamp(self._surge_int, -self.surge_integral_limit, self.surge_integral_limit)
        self._surge_cmd_prev = surge_cmd
        self._u_prev = state['u']

        # Bend: pass-through to URDF plugin position mode.
        # URDF plugin handles its own PD, rate limiting, and torque bounds.
        self._bend_cmd = clamp(self._delta_ref, -self.bend_angle_limit, self.bend_angle_limit)

        # Diagnostics (computed but not used for control in simplified path)
        delta_err = self._delta_ref - state['delta']
        bend_effort = self.bend_kp * delta_err  # approximate effort for monitoring
        bend_effort = clamp(bend_effort, -self.bend_effort_limit, self.bend_effort_limit)

        # Depth PID
        z_err = self._z_ref - state['z']
        depth_raw = self.depth_kp * z_err + self.depth_ki * self._depth_int - self.depth_kd * state['z_dot']
        depth_sat = clamp(depth_raw, -self.depth_thrust_limit, self.depth_thrust_limit)
        depth_cmd = self._rate_limit(depth_sat, self._depth_cmd_prev, self.depth_thrust_rate_limit, dt)

        self._depth_int += (z_err + self.depth_antiwindup * (depth_cmd - depth_raw)) * dt
        self._depth_int = clamp(self._depth_int, -self.depth_integral_limit, self.depth_integral_limit)
        self._depth_cmd_prev = depth_cmd

        # Domain randomization gains
        surge_cmd *= self._dr_surge_gain
        surge_cmd *= self.surge_output_sign
        depth_cmd *= self._dr_vertical_gain

        front = 0.5 * surge_cmd
        back = 0.5 * surge_cmd
        vertical = depth_cmd
        bend = self._bend_cmd

        dbg = {
            'u_ref': self._u_ref,
            'delta_ref': self._delta_ref,
            'z_ref': self._z_ref,
            'a_bend': a_bend,
            'surge_cmd': surge_cmd,
            'depth_cmd': depth_cmd,
            'bend_cmd': bend,
            'u_err': u_err,
            'z_err': z_err,
            # Bend axis diagnostics
            'bend_delta_err': delta_err,
            'bend_effort': bend_effort,
            'bend_effort_saturated': abs(bend_effort) >= (self.bend_effort_limit - 1e-6),
            'bend_angle_saturated': abs(self._bend_cmd) >= (self.bend_angle_limit - 1e-6),
        }
        return front, back, vertical, bend, dbg

    def _publish_low_level(self, front: float, back: float, vertical: float, bend: float) -> None:
        stamp = self.get_clock().now().to_msg()
        frame_id = f'{self.namespace}/base_link'

        msg0 = FloatStamped()
        msg0.header.stamp = stamp
        msg0.header.frame_id = frame_id
        msg0.data = float(clamp(front, -self.max_surge_thrust, self.max_surge_thrust))
        self.pub_t0.publish(msg0)

        msg1 = FloatStamped()
        msg1.header.stamp = stamp
        msg1.header.frame_id = frame_id
        msg1.data = float(clamp(back, -self.max_surge_thrust, self.max_surge_thrust))
        self.pub_t1.publish(msg1)

        msg2 = FloatStamped()
        msg2.header.stamp = stamp
        msg2.header.frame_id = frame_id
        msg2.data = float(clamp(vertical, -self.max_vertical_thrust, self.max_vertical_thrust))
        self.pub_t2.publish(msg2)

        ymsg = Float64()
        ymsg.data = float(clamp(bend, -self.max_mid_yaw_rad, self.max_mid_yaw_rad))
        self.pub_mid.publish(ymsg)

    # ----------------------------- Observation and reward -----------------------------
    def _build_obs_vector(self, state: Dict[str, float], tracking: Dict[str, Any]) -> List[float]:
        e_lat = float(tracking.get('e_lat', 0.0))
        e_depth_path = float(tracking.get('e_depth_path', 0.0))
        kappa_near_norm = clamp(float(tracking.get('kappa_near', 0.0)) / self.kappa_scale, -1.0, 1.0)
        kappa_look_norm = clamp(float(tracking.get('kappa_look', 0.0)) / self.kappa_scale, -1.0, 1.0)
        psi_look = float(tracking.get('psi_look', 0.0))
        motion = self._motion_alignment(state, tracking)
        course_err = float(motion['course_err'])

        # Normalize roll/pitch to [-1, 1] using max_roll_rad / max_pitch_rad
        roll_norm = clamp(float(state['roll']) / max(1e-3, self.max_roll_rad), -1.0, 1.0)
        pitch_norm = clamp(float(state['pitch']) / max(1e-3, self.max_pitch_rad), -1.0, 1.0)

        # Control references — expose inner-loop targets so policy can see its own commands
        u_ref_norm = clamp(self._u_ref / 1.0, -1.0, 1.0)       # typical range ~0–0.67 m/s
        z_ref_norm = clamp((self._z_ref + 60.0) / 10.0, -1.0, 1.0)  # centre around -60m, ±10m
        delta_ref_norm = clamp(self._delta_ref / self.delta_max_rad, -1.0, 1.0)

        obs = [
            # Path geometry in body frame (6)
            tracking['p_near_b'][0],
            tracking['p_near_b'][1],
            tracking['p_near_b'][2],
            tracking['p_look_b'][0],
            tracking['p_look_b'][1],
            tracking['p_look_b'][2],
            # Multi-scale horizontal lookahead: x/y in body frame, heading sin/cos (4 * N)
            *self._horizontal_lookahead_obs(state, tracking),
            # Explicit tracking errors (2)
            e_lat,
            e_depth_path,
            # Heading & course alignment (4)
            math.sin(psi_look),
            math.cos(psi_look),
            math.sin(course_err),
            math.cos(course_err),
            # Vehicle state (8)
            state['u'],
            state['v'],
            state['w'],
            state['r'],
            roll_norm,
            pitch_norm,
            state['delta'],
            state['delta_dot'],
            # Path curvature (2)
            kappa_near_norm,
            kappa_look_norm,
            # Control references (3)
            u_ref_norm,
            z_ref_norm,
            delta_ref_norm,
            # Action history (3)
            self._last_action[0],
            self._last_action[1],
            self._last_action[2],
        ]
        return [float(v) for v in obs]

    def _build_observation(self) -> Tuple[List[float], Dict[str, Any]]:
        state = self._get_vehicle_state()
        if state is None:
            return [0.0] * self.obs_dim, {'has_pose': False}

        tracking = self._compute_tracking(state)
        obs = self._build_obs_vector(state, tracking)
        motion = self._motion_alignment(state, tracking)

        info = {
            'has_pose': True,
            'position': [state['x'], state['y'], state['z']],
            'orientation_rpy': [state['roll'], state['pitch'], state['yaw']],
            'velocity_uvw_r': [state['u'], state['v'], state['w'], state['r']],
            'target': [tracking['near_point'][0], tracking['near_point'][1], tracking['near_point'][2]],
            'path_index': self.path.index,
            'path_size': self.path.size,
            'waypoint_count': self.path.waypoint_count,
            'spline_size': self.path.spline_size,
            'path_completed': self.path.completed,
            'path_seed': self._last_path_seed,
            'path_seed_source': self._last_path_seed_source,
            'waypoint_tolerance': self.get_parameter('waypoint_tolerance').value,
            'u_ref': self._u_ref,
            'delta_ref': self._delta_ref,
            'z_ref': self._z_ref,
            'course_err': float(motion['course_err']),
            'sideslip_beta': float(motion['sideslip_beta']),
            'horizontal_speed': float(motion['horizontal_speed']),
            'obs_dim': int(self.obs_dim),
            'lookahead_obs_offsets': list(self.lookahead_obs_offsets),
            'lookahead_obs_xy_scale': float(self.lookahead_obs_xy_scale),
        }
        return obs, info

    def _compute_reward_and_done(
        self,
        state: Dict[str, float],
        tracking: Dict[str, Any],
        tracking_prev: Optional[Dict[str, Any]],
        delta_s: float,
        action_now: Sequence[float],
        action_prev: Sequence[float],
        advanced: bool,
        major_waypoint_hits: int,
    ) -> Tuple[float, bool, bool, Dict[str, Any]]:
        e_lat = float(tracking['e_lat'])
        e_depth_path = float(tracking['e_depth_path'])
        psi_look = float(tracking['psi_look'])

        e_lat_prev = e_lat
        e_depth_path_prev = e_depth_path
        psi_look_prev = psi_look
        if tracking_prev is not None:
            if 'e_lat' in tracking_prev:
                e_lat_prev = float(tracking_prev['e_lat'])
            if 'e_depth_path' in tracking_prev:
                e_depth_path_prev = float(tracking_prev['e_depth_path'])
            if 'psi_look' in tracking_prev:
                psi_look_prev = float(tracking_prev['psi_look'])

        speed_norm = math.sqrt(state['u'] * state['u'] + state['v'] * state['v'] + state['w'] * state['w'])
        motion = self._motion_alignment(state, tracking)
        horizontal_speed = float(motion['horizontal_speed'])
        sideslip_beta = float(motion['sideslip_beta'])
        course_err = float(motion['course_err'])
        progress_term = float(delta_s)
        active_progress_corridor_lat = float(self._curriculum_progress_corridor_lat_active)
        active_progress_corridor_depth = float(self._curriculum_progress_corridor_depth_active)
        active_max_lateral_error = float(self._curriculum_max_lateral_error_active)
        active_max_depth_error = float(self._curriculum_max_depth_error_active)

        within_progress_corridor = bool(
            abs(e_lat) <= active_progress_corridor_lat
            and abs(e_depth_path) <= active_progress_corridor_depth
        )
        corridor_lat_scale = max(1e-6, active_progress_corridor_lat)
        corridor_depth_scale = max(1e-6, active_progress_corridor_depth)
        norm_lat = abs(e_lat) / corridor_lat_scale
        norm_depth = abs(e_depth_path) / corridor_depth_scale
        progress_gate_soft = math.exp(-0.5 * (norm_lat * norm_lat + norm_depth * norm_depth))
        progress_gate = 1.0
        if not within_progress_corridor:
            progress_gate = self.progress_outside_gate_min + (1.0 - self.progress_outside_gate_min) * progress_gate_soft

        progress_term_gated = progress_term * progress_gate
        reward_component_progress = self.w_p * progress_term_gated

        offtrack_lat_excess = max(0.0, abs(e_lat) - active_progress_corridor_lat)
        offtrack_depth_excess = max(0.0, abs(e_depth_path) - active_progress_corridor_depth)
        reward_component_progress_corridor = -self.w_progress_offtrack * (offtrack_lat_excess + offtrack_depth_excess)

        track_err_now = (
            huber_loss(e_lat, self.track_huber_delta)
            + self.track_depth_alpha * huber_loss(e_depth_path, self.track_huber_delta)
        )
        track_err_prev = (
            huber_loss(e_lat_prev, self.track_huber_delta)
            + self.track_depth_alpha * huber_loss(e_depth_path_prev, self.track_huber_delta)
        )
        track_improve_raw = track_err_prev - track_err_now
        track_improve_clipped = clamp(track_improve_raw, -self.track_improve_clip, self.track_improve_clip)
        reward_component_tracking_improve = self.w_track * track_improve_clipped
        reward_component_tracking_abs = -self.w_track_abs * track_err_now
        reward_component_tracking = reward_component_tracking_improve + reward_component_tracking_abs

        stall_flag = bool(delta_s < self.eps_s and speed_norm < self.eps_v)
        near_track_active = bool(
            abs(e_lat) <= self.near_track_threshold
            and abs(e_depth_path) <= self.near_track_threshold
            and not stall_flag
        )

        reward_component_near = (
            self.w_near
            if near_track_active
            else 0.0
        )

        head_score_now = math.cos(psi_look)
        head_score_prev = math.cos(psi_look_prev)
        head_improve_raw = head_score_now - head_score_prev
        head_improve_clipped = clamp(head_improve_raw, -self.head_improve_clip, self.head_improve_clip)

        # Tracking-gated head reward:
        #   head_gate = 1.0 when track_err ≤ gate_delta, decays toward 0 as error grows.
        #   This prevents the policy from receiving strong heading rewards when it's far off-path.
        head_gate = clamp(1.0 - track_err_now / max(1e-3, self.head_track_gate_delta), 0.0, 1.0)
        head_reward_active = bool(not stall_flag and delta_s > self.eps_s and head_gate > 1e-6)
        reward_component_head_abs = self.w_head_abs * head_score_now * head_gate if head_reward_active else 0.0
        reward_component_head_improve = self.w_head * head_improve_clipped * head_gate if head_reward_active else 0.0
        reward_component_head = reward_component_head_abs + reward_component_head_improve
        heading_perp_excess = max(0.0, abs(psi_look) - self.heading_perp_deadband_rad)
        heading_perp_scale = max(1e-6, (0.5 * math.pi) - self.heading_perp_deadband_rad)
        heading_perp_ratio = heading_perp_excess / heading_perp_scale
        reward_component_heading_perp = -self.w_heading_perp * heading_perp_ratio * heading_perp_ratio

        course_reward_active = bool(not stall_flag and horizontal_speed > self.course_min_speed)
        course_score_now = math.cos(course_err)
        reward_component_course_abs = self.w_course_abs * course_score_now if course_reward_active else 0.0
        sideslip_abs = abs(sideslip_beta)
        sideslip_excess = max(0.0, sideslip_abs - self.sideslip_deadband)
        reward_component_sideslip = -self.w_sideslip * sideslip_excess if course_reward_active else 0.0
        crab_ratio = min(2.0, heading_perp_ratio)
        reward_component_crab = -self.w_crab * sideslip_excess * crab_ratio if course_reward_active else 0.0
        reward_component_course = reward_component_course_abs + reward_component_sideslip + reward_component_crab

        reward_component_stall = (
            -self.w_stall
            if (stall_flag and self._step_count >= self.stall_min_episode_steps_to_check)
            else 0.0
        )

        a_depth_now = float(action_now[2]) if len(action_now) > 2 else 0.0
        a_depth_prev = float(action_prev[2]) if len(action_prev) > 2 else 0.0
        depth_action_delta = a_depth_now - a_depth_prev
        action_energy = sum(float(a) * float(a) for a in action_now)
        action_smooth = sum(
            (float(a_now) - float(a_prev)) * (float(a_now) - float(a_prev))
            for a_now, a_prev in zip(action_now, action_prev)
        )
        reward_component_energy = -self.w_energy * action_energy
        reward_component_smooth = -self.w_smooth * action_smooth
        reward_component_depth_action = -self.w_depth_action * (a_depth_now * a_depth_now)
        reward_component_depth_smooth = -self.w_depth_smooth * (depth_action_delta * depth_action_delta)

        if stall_flag and self._step_count >= self.stall_min_episode_steps_to_check and not self.path.completed:
            self._stall_consecutive_count += 1
        else:
            self._stall_consecutive_count = 0
        stalled = bool(self._stall_consecutive_count >= self.stall_consecutive_steps_to_fail)

        reward = (
            reward_component_progress
            + reward_component_progress_corridor
            + reward_component_tracking
            + reward_component_head
            + reward_component_heading_perp
            + reward_component_course
            + reward_component_near
            + reward_component_energy
            + reward_component_smooth
            + reward_component_depth_action
            + reward_component_depth_smooth
            + reward_component_stall
        )

        reward_component_waypoint = 0.0
        if int(major_waypoint_hits) > 0:
            reward_component_waypoint = float(self.r_waypoint) * float(int(major_waypoint_hits))
            reward += reward_component_waypoint

        out_of_bounds = not (
            self.workspace_x_min <= state['x'] <= self.workspace_x_max
            and self.workspace_y_min <= state['y'] <= self.workspace_y_max
            and self.workspace_z_min <= state['z'] <= self.workspace_z_max
        )
        unstable_raw = abs(state['roll']) > self.max_roll_rad or abs(state['pitch']) > self.max_pitch_rad
        unstable_grace_active = self._step_count <= self.unstable_grace_steps_after_reset
        unstable_check_enabled = self._step_count >= self.unstable_min_episode_steps_to_check

        if unstable_raw and (not unstable_grace_active) and unstable_check_enabled:
            self._unstable_consecutive_count += 1
        else:
            self._unstable_consecutive_count = 0

        unstable = bool(self._unstable_consecutive_count >= self.unstable_consecutive_steps_to_fail)
        dist_to_goal = 0.0
        goal_escape = False
        if self._path_points:
            gx, gy, gz = self._path_points[-1]
            dx_g = float(state['x']) - float(gx)
            dy_g = float(state['y']) - float(gy)
            dz_g = float(state['z']) - float(gz)
            dist_to_goal = math.sqrt(dx_g * dx_g + dy_g * dy_g + dz_g * dz_g)

            near_last_sample = int(tracking.get('near_idx', 0)) >= (len(self._path_points) - 1)
            goal_escape = bool((not self.path.completed) and near_last_sample and dist_to_goal > self.goal_escape_distance)

        too_far = (
            abs(e_lat) > active_max_lateral_error
            or abs(tracking['e_depth_path']) > active_max_depth_error
            or goal_escape
        )
        collision = bool(state['collision'])

        fail = bool(out_of_bounds or unstable or too_far or collision or stalled)
        terminated = False
        truncated = False

        fail_reason = ''
        reward_component_fail_penalty = 0.0
        reward_component_fail_terminal = 0.0
        if fail:
            terminated = True
            reward_component_fail_penalty = -self.w_fail
            reward_component_fail_terminal = self.r_fail
            reward += reward_component_fail_penalty
            reward += reward_component_fail_terminal
            if collision:
                fail_reason = 'collision'
            elif out_of_bounds:
                fail_reason = 'out_of_bounds'
            elif unstable:
                fail_reason = 'unstable'
            elif goal_escape:
                fail_reason = 'goal_escape'
            elif stalled:
                fail_reason = 'stall'
            elif too_far:
                fail_reason = 'path_deviation'

        reward_component_goal = 0.0
        if self.path.completed:
            terminated = True
            reward_component_goal = self.r_goal
            reward += reward_component_goal
            if not self._path_complete_logged:
                self._path_complete_logged = True
                self.get_logger().info('path completed: all tracking points reached')

        if advanced:
            reached_idx = self.path.index - (0 if self.path.completed else 1)
            reached_idx = max(reached_idx, 0)
            if reached_idx != self._last_advanced_index:
                self._last_advanced_index = reached_idx
                self.get_logger().info(
                    'waypoint reached within %.2fm: idx=%d/%d dist_to_target=%.3fm'
                    % (
                        self.get_parameter('waypoint_tolerance').value,
                        reached_idx + 1,
                        max(1, self.path.size),
                        math.sqrt(
                            tracking['p_near_b'][0] ** 2
                            + tracking['p_near_b'][1] ** 2
                            + tracking['p_near_b'][2] ** 2
                        ),
                    )
                )
        if major_waypoint_hits > 0:
            self.get_logger().info(
                'major waypoint bonus: hits=%d bonus=%.3f next_major_idx=%d/%d'
                % (
                    int(major_waypoint_hits),
                    float(reward_component_waypoint),
                    int(self._next_major_waypoint_index),
                    max(1, self.path.waypoint_count),
                )
            )

        info = {
            'delta_s': float(delta_s),
            'e_lat': float(e_lat),
            'e_depth_path': float(e_depth_path),
            'within_progress_corridor': within_progress_corridor,
            'active_progress_corridor_lat': float(active_progress_corridor_lat),
            'active_progress_corridor_depth': float(active_progress_corridor_depth),
            'active_max_lateral_error': float(active_max_lateral_error),
            'active_max_depth_error': float(active_max_depth_error),
            'progress_gate': float(progress_gate),
            'progress_gate_soft': float(progress_gate_soft),
            'progress_term_gated': float(progress_term_gated),
            'offtrack_lat_excess': float(offtrack_lat_excess),
            'offtrack_depth_excess': float(offtrack_depth_excess),
            'kappa_near': float(tracking.get('kappa_near', 0.0)),
            'kappa_look': float(tracking.get('kappa_look', 0.0)),
            'psi_look': float(psi_look),
            'psi_look_prev': float(psi_look_prev),
            'course_err': float(course_err),
            'course_score_now': float(course_score_now),
            'course_reward_active': bool(course_reward_active),
            'horizontal_speed': float(horizontal_speed),
            'sideslip_beta': float(sideslip_beta),
            'sideslip_abs': float(sideslip_abs),
            'sideslip_excess': float(sideslip_excess),
            'head_score_now': float(head_score_now),
            'head_score_prev': float(head_score_prev),
            'head_improve_raw': float(head_improve_raw),
            'head_improve_clipped': float(head_improve_clipped),
            'head_reward_active': bool(head_reward_active),
            'head_gate': float(head_gate),
            'head_abs_score': float(head_score_now),
            'heading_perp_excess': float(heading_perp_excess),
            'heading_perp_ratio': float(heading_perp_ratio),
            'track_improve_raw': float(track_improve_raw),
            'track_improve_clipped': float(track_improve_clipped),
            'track_err_now': float(track_err_now),
            'track_err_prev': float(track_err_prev),
            'near_track_active': bool(near_track_active),
            'stall_flag': stall_flag,
            'stall_consecutive_count': int(self._stall_consecutive_count),
            'stall_consecutive_required': int(self.stall_consecutive_steps_to_fail),
            'stall_min_episode_steps_to_check': int(self.stall_min_episode_steps_to_check),
            'stalled': stalled,
            'advanced_waypoint': bool(advanced),
            'major_waypoint_hits': int(major_waypoint_hits),
            'path_completed': bool(self.path.completed),
            'fail': fail,
            'fail_reason': fail_reason,
            'collision': collision,
            'out_of_bounds': out_of_bounds,
            'unstable': unstable,
            'unstable_raw': unstable_raw,
            'unstable_grace_active': unstable_grace_active,
            'unstable_check_enabled': unstable_check_enabled,
            'unstable_consecutive_count': int(self._unstable_consecutive_count),
            'unstable_consecutive_required': int(self.unstable_consecutive_steps_to_fail),
            'unstable_min_episode_steps_to_check': int(self.unstable_min_episode_steps_to_check),
            'path_deviation': too_far,
            'goal_escape': goal_escape,
            'dist_to_goal': float(dist_to_goal),
            'speed_norm': float(speed_norm),
            'a_depth_now': float(a_depth_now),
            'a_depth_prev': float(a_depth_prev),
            'depth_action_delta': float(depth_action_delta),
            'action_energy': float(action_energy),
            'action_smooth': float(action_smooth),
            'reward_component_progress': float(reward_component_progress),
            'reward_component_progress_corridor': float(reward_component_progress_corridor),
            'reward_component_tracking': float(reward_component_tracking),
            'reward_component_tracking_improve': float(reward_component_tracking_improve),
            'reward_component_tracking_abs': float(reward_component_tracking_abs),
            'reward_component_head_abs': float(reward_component_head_abs),
            'reward_component_head_improve': float(reward_component_head_improve),
            'reward_component_head': float(reward_component_head),
            'reward_component_heading_perp': float(reward_component_heading_perp),
            'reward_component_course_abs': float(reward_component_course_abs),
            'reward_component_sideslip': float(reward_component_sideslip),
            'reward_component_crab': float(reward_component_crab),
            'reward_component_course': float(reward_component_course),
            'reward_component_near': float(reward_component_near),
            'reward_component_energy': float(reward_component_energy),
            'reward_component_smooth': float(reward_component_smooth),
            'reward_component_depth_action': float(reward_component_depth_action),
            'reward_component_depth_smooth': float(reward_component_depth_smooth),
            'reward_component_stall': float(reward_component_stall),
            'reward_component_waypoint': float(reward_component_waypoint),
            'reward_component_fail_penalty': float(reward_component_fail_penalty),
            'reward_component_fail_terminal': float(reward_component_fail_terminal),
            'reward_component_goal': float(reward_component_goal),
            'reward_component_total': float(reward),
            'placeholder_reward': False,
            'placeholder_done': False,
        }
        return float(reward), bool(terminated), bool(truncated), info

    # ----------------------------- Episode API -----------------------------
    def _reset_episode(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self._unstable_consecutive_count = 0
        self._stall_consecutive_count = 0
        path_seed, path_seed_source = self._resolve_path_seed(request)
        (
            curriculum_points,
            curriculum_stage,
            train_step,
            curriculum_progress_corridor_lat,
            curriculum_progress_corridor_depth,
            curriculum_max_lateral_error,
            curriculum_max_depth_error,
        ) = self._resolve_curriculum_profile(request)
        reset_pose = self._resolve_reset_pose(request)

        with self._state_lock:
            self._latest_pose = None
            self._collision_flag = False

        self.get_logger().info(
            'episode reset pose=(%.2f, %.2f, %.2f) rpy=(%.2f, %.2f, %.2f) seed_source=%s seed=%s'
            % (
                reset_pose['x'],
                reset_pose['y'],
                reset_pose['z'],
                reset_pose['roll'],
                reset_pose['pitch'],
                reset_pose['yaw'],
                path_seed_source,
                'None' if path_seed is None else str(path_seed),
            )
        )

        if self.reset_call_reset_world:
            self._call_empty(self.reset_world_cli, '/gazebo/reset_world')
        if self.reset_call_reset_simulation:
            self._call_empty(self.reset_sim_cli, '/gazebo/reset_simulation')

        if self.reset_use_set_entity_state:
            self._call_set_entity_state(reset_pose=reset_pose)

        self._step_count = 0

        if self.hydro_env_enable:
            self._force_hydro_env_profile('water', reason='reset')

        self._sample_domain_randomization()
        self._reset_controller_states(reset_pose['z'])
        self._zero_actuator_outputs()
        self._last_control_cmd = [0.0, 0.0, 0.0]
        self.path.num_points = int(curriculum_points)
        self._last_train_step = int(train_step)
        self._curriculum_stage = str(curriculum_stage)
        self._curriculum_points_active = int(curriculum_points)
        self._curriculum_progress_corridor_lat_active = float(curriculum_progress_corridor_lat)
        self._curriculum_progress_corridor_depth_active = float(curriculum_progress_corridor_depth)
        self._curriculum_max_lateral_error_active = float(curriculum_max_lateral_error)
        self._curriculum_max_depth_error_active = float(curriculum_max_depth_error)
        self._regenerate_path(
            (reset_pose['x'], reset_pose['y'], reset_pose['z']),
            path_seed,
            path_seed_source,
            reason='reset',
        )

        self._wait_for_pose(timeout_sec=2.0)
        obs, info = self._build_observation()

        include_path = bool(request.get('include_path', True))
        if include_path:
            info['path'] = self.path.get_path_payload()
            info['path_frame_id'] = self.path_frame_id

        info['reset_pose'] = reset_pose
        info['train_step'] = int(self._last_train_step)
        info['curriculum_stage'] = str(self._curriculum_stage)
        info['curriculum_points_active'] = int(self._curriculum_points_active)
        info['curriculum_progress_corridor_lat'] = float(self._curriculum_progress_corridor_lat_active)
        info['curriculum_progress_corridor_depth'] = float(self._curriculum_progress_corridor_depth_active)
        info['curriculum_max_lateral_error'] = float(self._curriculum_max_lateral_error_active)
        info['curriculum_max_depth_error'] = float(self._curriculum_max_depth_error_active)

        return {
            'ok': True,
            'obs': obs,
            'reward': 0.0,
            'terminated': False,
            'truncated': False,
            'info': info,
        }

    def _step_episode(self, request: Dict[str, Any]) -> Dict[str, Any]:
        raw_action = request.get('action', [0.0, 0.0, 0.0])
        action_prev = list(self._last_action)
        action_now = self._filter_outer_action(raw_action, self.control_dt)

        state_before = self._get_vehicle_state()
        tracking_before = self._compute_tracking(state_before) if state_before is not None else {'s': 0.0}
        s_before = float(tracking_before.get('s', 0.0))

        n_inner = max(1, int(round(self.inner_loop_hz * self.control_dt)))
        dt_inner = self.control_dt / float(n_inner)

        last_state = state_before
        last_tracking = tracking_before if state_before is not None else None
        for _ in range(n_inner):
            state = self._get_vehicle_state()
            if state is None:
                time.sleep(dt_inner)
                continue

            tracking = self._compute_tracking(state)
            front, back, vertical, bend, dbg = self._compute_low_level_commands(action_now, state, tracking, dt_inner)
            self._publish_low_level(front, back, vertical, bend)

            last_state = state
            last_tracking = tracking
            last_dbg = dbg
            time.sleep(dt_inner)

        if last_state is None or last_tracking is None:
            obs, info = [0.0] * self.obs_dim, {'has_pose': False}
            return {
                'ok': True,
                'obs': obs,
                'reward': -5.0,
                'terminated': False,
                'truncated': True,
                'info': info,
            }

        self._step_count += 1

        s_after = float(last_tracking.get('s', s_before))
        delta_s = s_after - s_before

        waypoint_tolerance = float(self.get_parameter('waypoint_tolerance').value)
        major_waypoint_hits = self._major_waypoint_hits(
            (last_state['x'], last_state['y'], last_state['z']),
            waypoint_tolerance,
        )
        advanced = self.path.maybe_advance(
            (last_state['x'], last_state['y'], last_state['z']),
            waypoint_tolerance,
        )
        goal_reached_by_distance = False
        if not self.path.completed:
            goal_reached_by_distance = self.path.complete_if_close_to_last(
                (last_state['x'], last_state['y'], last_state['z']),
                max(waypoint_tolerance, self.goal_reach_tolerance),
            )
            if goal_reached_by_distance:
                advanced = True

        obs = self._build_obs_vector(last_state, last_tracking)
        info_obs = {
            'has_pose': True,
            'position': [last_state['x'], last_state['y'], last_state['z']],
            'orientation_rpy': [last_state['roll'], last_state['pitch'], last_state['yaw']],
            'velocity_uvw_r': [last_state['u'], last_state['v'], last_state['w'], last_state['r']],
            'target': [
                float(last_tracking['near_point'][0]),
                float(last_tracking['near_point'][1]),
                float(last_tracking['near_point'][2]),
            ],
            'path_index': self.path.index,
            'path_size': self.path.size,
            'waypoint_count': self.path.waypoint_count,
            'spline_size': self.path.spline_size,
            'path_completed': self.path.completed,
            'goal_reached_by_distance': bool(goal_reached_by_distance),
            'path_seed': self._last_path_seed,
            'path_seed_source': self._last_path_seed_source,
            'u_ref': self._u_ref,
            'delta_ref': self._delta_ref,
            'z_ref': self._z_ref,
        }

        reward, terminated, truncated, reward_info = self._compute_reward_and_done(
            last_state,
            last_tracking,
            tracking_before if isinstance(tracking_before, dict) else None,
            delta_s,
            action_now,
            action_prev,
            bool(advanced),
            int(major_waypoint_hits),
        )

        info = dict(info_obs)
        info.update(reward_info)
        info['step_count'] = self._step_count

        if 'surge_cmd' in last_dbg and 'bend_cmd' in last_dbg and 'depth_cmd' in last_dbg:
            self._last_control_cmd = [
                float(last_dbg['surge_cmd']),
                float(last_dbg['bend_cmd']),
                float(last_dbg['depth_cmd']),
            ]

        # Propagate bend axis diagnostics into env info for monitoring
        info['bend_cmd'] = float(last_dbg.get('bend_cmd', 0.0))
        for bend_key in (
            'bend_delta_err', 'bend_effort', 'bend_effort_saturated',
            'bend_angle_saturated',
        ):
            if bend_key in last_dbg:
                info[bend_key] = last_dbg[bend_key]

        if 'a_bend' in last_dbg:
            info['bend_action_raw'] = float(last_dbg.get('a_bend', 0.0))
        info['bend_action_filt'] = float(action_now[1]) if len(action_now) > 1 else 0.0
        info['bend_actual_rad'] = float(last_state.get('delta', 0.0))
        info['bend_actual_rad_s'] = float(last_state.get('delta_dot', 0.0))
        info['bend_state_source'] = str(last_state.get('delta_source', 'unknown'))

        if self._step_count >= self.max_episode_steps:
            truncated = True
            info['truncated_reason'] = 'max_episode_steps'

        self._last_action = list(action_now)

        return {
            'ok': True,
            'obs': obs,
            'reward': float(reward),
            'terminated': bool(terminated),
            'truncated': bool(truncated),
            'info': info,
        }

    # ----------------------------- Service helpers -----------------------------
    def _call_empty(self, client: Any, name: str, timeout_sec: float = 1.5) -> bool:
        if not client.wait_for_service(timeout_sec=timeout_sec):
            self.get_logger().warning(f'{name} not available')
            return False
        req = Empty.Request()
        future = client.call_async(req)
        deadline = time.time() + timeout_sec
        while time.time() < deadline and not future.done():
            time.sleep(0.01)
        if not future.done():
            self.get_logger().warning(f'{name} timeout')
            return False
        return True

    def _call_set_entity_state(self, reset_pose: Optional[Dict[str, float]] = None, timeout_sec: float = 2.0) -> bool:
        if not self.set_entity_cli.wait_for_service(timeout_sec=timeout_sec):
            self.get_logger().warning('/gazebo/set_entity_state not available')
            return False

        pose = self.reset_pose if reset_pose is None else reset_pose

        req = SetEntityState.Request()
        req.state = EntityState()
        req.state.name = self.entity_name
        req.state.reference_frame = 'world'

        req.state.pose.position.x = pose['x']
        req.state.pose.position.y = pose['y']
        req.state.pose.position.z = pose['z']

        qx, qy, qz, qw = euler_to_quat(pose['roll'], pose['pitch'], pose['yaw'])
        req.state.pose.orientation.x = qx
        req.state.pose.orientation.y = qy
        req.state.pose.orientation.z = qz
        req.state.pose.orientation.w = qw

        req.state.twist.linear.x = 0.0
        req.state.twist.linear.y = 0.0
        req.state.twist.linear.z = 0.0
        req.state.twist.angular.x = 0.0
        req.state.twist.angular.y = 0.0
        req.state.twist.angular.z = 0.0

        future = self.set_entity_cli.call_async(req)
        deadline = time.time() + timeout_sec
        while time.time() < deadline and not future.done():
            time.sleep(0.01)
        if not future.done():
            self.get_logger().warning('/gazebo/set_entity_state timeout')
            return False

        result = future.result()
        if result is None or not result.success:
            status = '' if result is None else result.status_message
            self.get_logger().warning(f'/gazebo/set_entity_state failed: {status}')
            return False

        self.get_logger().info(
            'AUV pose reset done: x=%.2f y=%.2f z=%.2f roll=%.2f pitch=%.2f yaw=%.2f'
            % (
                pose['x'],
                pose['y'],
                pose['z'],
                pose['roll'],
                pose['pitch'],
                pose['yaw'],
            )
        )
        return True

    def _wait_for_pose(self, timeout_sec: float) -> bool:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            with self._state_lock:
                if self._latest_pose is not None:
                    return True
            time.sleep(0.02)
        return False

    def _points_to_path_msg(self, points: Sequence[Sequence[float]]) -> Path:
        msg = Path()
        stamp = self.get_clock().now().to_msg()
        msg.header.stamp = stamp
        msg.header.frame_id = self.path_frame_id

        for p in points:
            pose = PoseStamped()
            pose.header.stamp = stamp
            pose.header.frame_id = self.path_frame_id
            pose.pose.position.x = float(p[0])
            pose.pose.position.y = float(p[1])
            pose.pose.position.z = float(p[2])
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        return msg

    def _publish_path_preview(self) -> None:
        waypoints = self.path.get_waypoints()
        spline_points = self.path.get_spline_points()
        self.pub_waypoint_path.publish(self._points_to_path_msg(waypoints))
        self.pub_spline_path.publish(self._points_to_path_msg(spline_points))

    def _publish_base_tf(self, msg: Odometry) -> None:
        if self.tf_broadcaster is None:
            return

        now_wall = time.time()
        if self.base_tf_min_period_sec > 0.0 and (now_wall - self._last_tf_pub_time) < self.base_tf_min_period_sec:
            return

        pose = msg.pose.pose
        tf_msg = TransformStamped()
        tf_msg.header.stamp = msg.header.stamp if msg.header.stamp.sec != 0 or msg.header.stamp.nanosec != 0 else self.get_clock().now().to_msg()
        tf_msg.header.frame_id = msg.header.frame_id or 'world'
        tf_msg.child_frame_id = self.base_frame_id
        tf_msg.transform.translation.x = float(pose.position.x)
        tf_msg.transform.translation.y = float(pose.position.y)
        tf_msg.transform.translation.z = float(pose.position.z)
        tf_msg.transform.rotation = pose.orientation
        self.tf_broadcaster.sendTransform(tf_msg)
        self._last_tf_pub_time = now_wall


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='rt_bridge hierarchical PPO TCP server')
    parser.add_argument('--ros-args', nargs='*', help='Pass through ROS args')
    _ = parser.parse_known_args(argv)

    rclpy.init(args=argv)
    node = RtBridgeServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_tcp_server()
        executor.remove_node(node)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

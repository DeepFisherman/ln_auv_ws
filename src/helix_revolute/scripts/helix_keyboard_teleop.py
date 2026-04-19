#!/usr/bin/env python3

import select
import sys
import termios
import tty
from typing import Optional

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64
from uuv_gazebo_ros_plugins_msgs.msg import FloatStamped


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _get_key(timeout: float = 0.05) -> Optional[str]:
    if not sys.stdin.isatty():
        return None
    rlist, _, _ = select.select([sys.stdin], [], [], timeout)
    if not rlist:
        return None
    return sys.stdin.read(1)


HELP = """
Helix keyboard teleop
---------------------
w/s : surge thrust +/-, applied to front/back together
a/d : differential thrust +/-, used for yaw by thrust split
i/k : vertical thruster +/-, depth control
j/l : mid yaw position +/-, hinge angle control
space: zero all thruster commands
m    : reset mid yaw command to 0
q    : quit
""".strip()


class HelixKeyboardTeleop(Node):
    def __init__(self) -> None:
        super().__init__('helix_keyboard_teleop')

        self.declare_parameter('namespace', 'helix_revolute')
        self.declare_parameter('publish_rate_hz', 25.0)
        self.declare_parameter('surge_polarity', -1.0)
        self.declare_parameter('vertical_polarity', 1.0)
        self.declare_parameter('surge_step', 1.6)
        self.declare_parameter('diff_step', 1.0)
        self.declare_parameter('vertical_step', 2.4)
        self.declare_parameter('mid_yaw_step_rad', 0.04)
        self.declare_parameter('max_surge_thrust', 42.0)
        self.declare_parameter('max_diff_thrust', 16.0)
        self.declare_parameter('max_vertical_thrust', 50.0)
        self.declare_parameter('max_mid_yaw_rad', 0.78539816339)
        self.declare_parameter('enable_global_mid_yaw_fallback', True)
        self.declare_parameter('allow_no_tty', False)

        ns = str(self.get_parameter('namespace').value).strip('/')
        self.rate_hz = max(1.0, float(self.get_parameter('publish_rate_hz').value))
        self.surge_step = float(self.get_parameter('surge_step').value)
        self.diff_step = float(self.get_parameter('diff_step').value)
        self.vertical_step = float(self.get_parameter('vertical_step').value)
        self.mid_yaw_step = float(self.get_parameter('mid_yaw_step_rad').value)
        self.surge_polarity = -1.0 if float(self.get_parameter('surge_polarity').value) < 0.0 else 1.0
        self.vertical_polarity = -1.0 if float(self.get_parameter('vertical_polarity').value) < 0.0 else 1.0
        self.max_surge = abs(float(self.get_parameter('max_surge_thrust').value))
        self.max_diff = abs(float(self.get_parameter('max_diff_thrust').value))
        self.max_vertical = abs(float(self.get_parameter('max_vertical_thrust').value))
        self.max_mid_yaw = abs(float(self.get_parameter('max_mid_yaw_rad').value))
        self.enable_global_mid_yaw_fallback = bool(self.get_parameter('enable_global_mid_yaw_fallback').value)
        self.allow_no_tty = bool(self.get_parameter('allow_no_tty').value)
        self.publish_enabled = sys.stdin.isatty() or self.allow_no_tty

        self.pub_t0 = self.create_publisher(FloatStamped, f'/{ns}/thrusters/id_0/input', 20)
        self.pub_t1 = self.create_publisher(FloatStamped, f'/{ns}/thrusters/id_1/input', 20)
        self.pub_t2 = self.create_publisher(FloatStamped, f'/{ns}/thrusters/id_2/input', 20)
        self.pub_mid_yaw = self.create_publisher(Float64, f'/{ns}/mid_yaw/position_cmd', 20)
        self.pub_mid_yaw_global = None
        if self.enable_global_mid_yaw_fallback:
            self.pub_mid_yaw_global = self.create_publisher(Float64, '/mid_yaw/position_cmd', 20)

        self.surge_cmd = 0.0
        self.diff_cmd = 0.0
        self.vertical_cmd = 0.0
        self.mid_yaw_cmd = 0.0

        self.frame_id = f'{ns}/base_link'
        self.timer = None
        if self.publish_enabled:
            self.timer = self.create_timer(1.0 / self.rate_hz, self._publish)
        else:
            self.get_logger().warning(
                'No TTY detected, keyboard teleop publish loop is disabled to avoid overriding external commands. '
                'Set allow_no_tty:=true to force publishing without a TTY.'
            )

        self.get_logger().info(HELP)
        if self.publish_enabled:
            self._print_state()

    def _print_state(self) -> None:
        front = _clamp((self.surge_cmd + self.diff_cmd) * self.surge_polarity, -self.max_surge, self.max_surge)
        back = _clamp((self.surge_cmd - self.diff_cmd) * self.surge_polarity, -self.max_surge, self.max_surge)
        vert = _clamp(self.vertical_cmd * self.vertical_polarity, -self.max_vertical, self.max_vertical)
        self.get_logger().info(
            f'cmd front={front:.2f} back={back:.2f} vertical={vert:.2f} mid_yaw={self.mid_yaw_cmd:.3f}'
        )

    def on_key(self, key: str) -> bool:
        if key == 'w':
            self.surge_cmd = _clamp(self.surge_cmd + self.surge_step, -self.max_surge, self.max_surge)
        elif key == 's':
            self.surge_cmd = _clamp(self.surge_cmd - self.surge_step, -self.max_surge, self.max_surge)
        elif key == 'a':
            self.diff_cmd = _clamp(self.diff_cmd + self.diff_step, -self.max_diff, self.max_diff)
        elif key == 'd':
            self.diff_cmd = _clamp(self.diff_cmd - self.diff_step, -self.max_diff, self.max_diff)
        elif key == 'i':
            self.vertical_cmd = _clamp(self.vertical_cmd + self.vertical_step, -self.max_vertical, self.max_vertical)
        elif key == 'k':
            self.vertical_cmd = _clamp(self.vertical_cmd - self.vertical_step, -self.max_vertical, self.max_vertical)
        elif key == 'j':
            self.mid_yaw_cmd = _clamp(self.mid_yaw_cmd + self.mid_yaw_step, -self.max_mid_yaw, self.max_mid_yaw)
        elif key == 'l':
            self.mid_yaw_cmd = _clamp(self.mid_yaw_cmd - self.mid_yaw_step, -self.max_mid_yaw, self.max_mid_yaw)
        elif key == ' ':
            self.surge_cmd = 0.0
            self.diff_cmd = 0.0
            self.vertical_cmd = 0.0
        elif key == 'm':
            self.mid_yaw_cmd = 0.0
        elif key == 'q' or ord(key) == 3:
            return False
        else:
            return True

        self._print_state()
        return True

    def _publish(self) -> None:
        if not self.publish_enabled:
            return

        stamp = self.get_clock().now().to_msg()

        front = _clamp((self.surge_cmd + self.diff_cmd) * self.surge_polarity, -self.max_surge, self.max_surge)
        back = _clamp((self.surge_cmd - self.diff_cmd) * self.surge_polarity, -self.max_surge, self.max_surge)
        vert = _clamp(self.vertical_cmd * self.vertical_polarity, -self.max_vertical, self.max_vertical)

        msg0 = FloatStamped()
        msg0.header.stamp = stamp
        msg0.header.frame_id = self.frame_id
        msg0.data = float(front)
        self.pub_t0.publish(msg0)

        msg1 = FloatStamped()
        msg1.header.stamp = stamp
        msg1.header.frame_id = self.frame_id
        msg1.data = float(back)
        self.pub_t1.publish(msg1)

        msg2 = FloatStamped()
        msg2.header.stamp = stamp
        msg2.header.frame_id = self.frame_id
        msg2.data = float(vert)
        self.pub_t2.publish(msg2)

        ymsg = Float64()
        ymsg.data = float(self.mid_yaw_cmd)
        self.pub_mid_yaw.publish(ymsg)
        if self.pub_mid_yaw_global is not None:
            self.pub_mid_yaw_global.publish(ymsg)


def main() -> None:
    rclpy.init()
    node = HelixKeyboardTeleop()

    if not node.publish_enabled:
        node.destroy_node()
        rclpy.shutdown()
        return

    settings = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
    try:
        keep_running = True
        while rclpy.ok() and keep_running:
            key = _get_key(timeout=0.05)
            if key is not None:
                keep_running = node.on_key(key)
            rclpy.spin_once(node, timeout_sec=0.0)
    finally:
        if node.publish_enabled:
            node.surge_cmd = 0.0
            node.diff_cmd = 0.0
            node.vertical_cmd = 0.0
            node.mid_yaw_cmd = 0.0
            node._publish()
        if settings is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    if sys.stdin.isatty():
        tty.setcbreak(sys.stdin.fileno())
    main()
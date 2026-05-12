#!/usr/bin/env python3
"""Subscribe to mid_yaw joint_states with RELIABLE QoS, sample for 10 seconds."""
import sys
import time
sys.path.insert(0, '/opt/ros/foxy/lib/python3.8/site-packages')

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


class MidYawMonitor(Node):
    def __init__(self):
        super().__init__('mid_yaw_monitor')
        
        # Use RELIABLE QoS to match the publisher
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        self.cmd_values = []
        self.js_values = []  # list of (pos, vel) tuples
        
        self.sub_cmd = self.create_subscription(
            Float64, '/helix_revolute/mid_yaw/position_cmd',
            self._on_cmd, qos)
        self.sub_js = self.create_subscription(
            JointState, '/helix_revolute/joint_states',
            self._on_js, qos)

    def _on_cmd(self, msg):
        self.cmd_values.append(msg.data)

    def _on_js(self, msg):
        for i, name in enumerate(msg.name):
            if 'mid_yaw_joint' in name:
                pos = msg.position[i] if i < len(msg.position) else None
                vel = msg.velocity[i] if i < len(msg.velocity) else None
                self.js_values.append((pos, vel))
                break


def main():
    rclpy.init()
    node = MidYawMonitor()
    print("=== Mid-Yaw Data Monitor (RELIABLE QoS) ===", flush=True)
    print("Sampling for 10 seconds...", flush=True)
    
    deadline = time.time() + 10.0
    while time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    
    print(f"\n=== Results ===", flush=True)
    print(f"position_cmd samples: {len(node.cmd_values)}", flush=True)
    if node.cmd_values:
        print(f"  last cmd: {node.cmd_values[-1]:.4f} rad ({node.cmd_values[-1]*180/3.14159:.2f} deg)", flush=True)
        print(f"  min cmd: {min(node.cmd_values):.4f} rad", flush=True)
        print(f"  max cmd: {max(node.cmd_values):.4f} rad", flush=True)
        print(f"  mean cmd: {sum(node.cmd_values)/len(node.cmd_values):.4f} rad", flush=True)
    
    print(f"joint_states (mid_yaw) samples: {len(node.js_values)}", flush=True)
    if node.js_values:
        positions = [v[0] for v in node.js_values if v[0] is not None]
        velocities = [v[1] for v in node.js_values if v[1] is not None]
        if positions:
            print(f"  last pos: {positions[-1]:.4f} rad ({positions[-1]*180/3.14159:.2f} deg)", flush=True)
            print(f"  min pos: {min(positions):.4f} rad", flush=True)
            print(f"  max pos: {max(positions):.4f} rad", flush=True)
            print(f"  mean pos: {sum(positions)/len(positions):.4f} rad", flush=True)
        if velocities:
            print(f"  last vel: {velocities[-1]:.4f} rad/s", flush=True)
            print(f"  mean vel: {sum(velocities)/len(velocities):.4f} rad/s", flush=True)
    
    if node.cmd_values and positions:
        tracking_error = [abs(c - p) for c, p in zip(node.cmd_values[-min(len(node.cmd_values), len(positions)):], positions[-min(len(node.cmd_values), len(positions)):])]
        if tracking_error:
            print(f"\n  mean tracking error: {sum(tracking_error)/len(tracking_error):.4f} rad ({sum(tracking_error)/len(tracking_error)*180/3.14159:.2f} deg)", flush=True)
    
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

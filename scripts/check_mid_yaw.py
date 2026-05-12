#!/usr/bin/env python3
"""Temporary script to sample mid_yaw joint position and position_cmd data."""
import sys
import time
sys.path.insert(0, '/opt/ros/foxy/lib/python3.8/site-packages')

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


class MidYawMonitor(Node):
    def __init__(self):
        super().__init__('mid_yaw_monitor')
        self.position_cmd = None
        self.joint_pos = None
        self.joint_vel = None
        self.samples = 0

        self.sub_cmd = self.create_subscription(
            Float64, '/helix_revolute/mid_yaw/position_cmd',
            self._on_cmd, 10)
        self.sub_js = self.create_subscription(
            JointState, '/helix_revolute/joint_states',
            self._on_js, 10)

    def _on_cmd(self, msg):
        self.position_cmd = msg.data
        self.samples += 1

    def _on_js(self, msg):
        for i, name in enumerate(msg.name):
            if 'mid_yaw_joint' in name:
                if i < len(msg.position):
                    self.joint_pos = msg.position[i]
                if i < len(msg.velocity):
                    self.joint_vel = msg.velocity[i]
                break


def main():
    rclpy.init()
    node = MidYawMonitor()
    print("=== Mid-Yaw Monitor ===", flush=True)
    print("Sampling for 8 seconds...", flush=True)
    
    deadline = time.time() + 8.0
    while time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    
    print("", flush=True)
    print(f"position_cmd samples received: {node.samples}", flush=True)
    print(f"position_cmd last value: {node.position_cmd}", flush=True)
    print(f"joint_states mid_yaw position: {node.joint_pos}", flush=True)
    print(f"joint_states mid_yaw velocity: {node.joint_vel}", flush=True)
    
    if node.joint_pos is not None and node.position_cmd is not None:
        err = node.position_cmd - node.joint_pos
        print(f"tracking error: {err:.4f} rad ({err*180/3.14159:.2f} deg)", flush=True)
    
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

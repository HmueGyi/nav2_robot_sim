#!/usr/bin/env python3
"""Read-only console monitor for restaurant service execution.

Listens to /which_nav, /map_bfp_publisher and /cmd_vel and prints compact
service-execution status updates. It never publishes commands, TF, map or
services, so it cannot conflict with rom_sim_bridge or Nav2.
"""

import math

import rclpy
from geometry_msgs.msg import Pose2D, Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


class ServiceMonitor(Node):
    def __init__(self):
        super().__init__('rom_service_monitor')
        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.mode = 'unknown'
        self.pose = (0.0, 0.0, 0.0)
        self.last_motion_log = 0.0
        self.create_subscription(String, 'which_nav', self._mode_cb, latched_qos)
        self.create_subscription(Pose2D, 'map_bfp_publisher', self._pose_cb, 10)
        self.create_subscription(Twist, 'cmd_vel', self._cmd_cb, 10)
        self.create_timer(1.0, self._tick)
        self.get_logger().info('Service monitor ready (read-only)')

    def _mode_cb(self, msg):
        if msg.data != self.mode:
            self.mode = msg.data
            self.get_logger().info('Robot nav mode: %s' % self.mode)

    def _pose_cb(self, msg):
        self.pose = (msg.x, msg.y, msg.theta)

    def _cmd_cb(self, msg):
        if abs(msg.linear.x) > 1e-3 or abs(msg.angular.z) > 1e-3:
            now = self.get_clock().now().nanoseconds * 1e-9
            if now - self.last_motion_log > 1.0:
                self.last_motion_log = now
                self.get_logger().info(
                    'Motion cmd_vel: linear=%.2f m/s angular=%.2f rad/s'
                    % (msg.linear.x, msg.angular.z)
                )

    def _tick(self):
        x, y, th_deg = self.pose
        self.get_logger().info(
            'Status mode=%s pose=(%.2f, %.2f, %.1f deg)'
            % (self.mode, x, y, th_deg)
        )


def main(args=None):
    rclpy.init(args=args)
    node = ServiceMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

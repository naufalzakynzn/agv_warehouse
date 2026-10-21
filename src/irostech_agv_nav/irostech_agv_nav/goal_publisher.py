#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PointStamped
from visualization_msgs.msg import Marker
from std_msgs.msg import Header, ColorRGBA
from rclpy.qos import QoSProfile, ReliabilityPolicy

class GoalPublisher(Node):
    def __init__(self):
        super().__init__('goal_publisher')
        
        goal_qos = QoSProfile(depth=10)
        goal_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', goal_qos)
        self.marker_pub = self.create_publisher(Marker, '/goal_marker', 10)
        self.click_sub = self.create_subscription(PointStamped, '/clicked_point', self.clicked_cb, 10)
        
        self.get_logger().info("GoalPublisher node started. Click point in RViz.")

    def clicked_cb(self, msg: PointStamped):
        goal = PoseStamped()
        goal.header = msg.header
        goal.pose.position.x = msg.point.x
        goal.pose.position.y = msg.point.y
        goal.pose.position.z = 0.0
        goal.pose.orientation.w = 1.0

        self.goal_pub.publish(goal)
        self.publish_marker(goal)

        self.get_logger().info(f"Published goal: ({msg.point.x:.2f}, {msg.point.y:.2f})")

    def publish_marker(self, goal: PoseStamped):
        marker = Marker()
        marker.header = goal.header
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.pose = goal.pose
        marker.scale.x = 0.5
        marker.scale.y = 0.1
        marker.scale.z = 0.1
        marker.color.r = 1.0
        marker.color.a = 1.0
        marker.id = 0
        self.marker_pub.publish(marker)

def main(args=None):
    rclpy.init(args=args)
    node = GoalPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

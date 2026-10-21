#!/usr/bin/env python3
"""
Adaptive PID Controller Node - FULLY FIXED VERSION
Subscribes to: /target_pose, /odom, /local_path
Publishes: /cmd_vel, /pid_debug
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, Float64MultiArray
import numpy as np
from math import sqrt, atan2, cos, sin, pi
from rclpy.qos import QoSProfile

class AdaptivePIDController(Node):
    def __init__(self):
        super().__init__('adaptive_pid_controller')
        
        # PID Parameters
        self.declare_parameter('kp_linear', 1.0)
        self.declare_parameter('ki_linear', 0.0)
        self.declare_parameter('kd_linear', 0.1)
        self.declare_parameter('kp_angular', 2.0)
        self.declare_parameter('ki_angular', 0.0)
        self.declare_parameter('kd_angular', 0.1)
        
        # Adaptive parameters
        self.declare_parameter('adaptive_gain', 0.5)
        self.declare_parameter('error_threshold', 0.5)
        self.declare_parameter('max_adaptation', 2.0)
        
        # Safety limits
        self.declare_parameter('max_linear_vel', 0.3)
        self.declare_parameter('max_angular_vel', 1.0)
        self.declare_parameter('min_linear_vel', 0.05)
        self.declare_parameter('goal_tolerance', 0.1)
        
        # Control parameters
        self.declare_parameter('control_frequency', 50.0)
        self.declare_parameter('lookahead_time', 0.5)
        
        
        # Get parameters
        self.kp_linear = self.get_parameter('kp_linear').value
        self.ki_linear = self.get_parameter('ki_linear').value
        self.kd_linear = self.get_parameter('kd_linear').value
        self.kp_angular = self.get_parameter('kp_angular').value
        self.ki_angular = self.get_parameter('ki_angular').value
        self.kd_angular = self.get_parameter('kd_angular').value
        
        self.adaptive_gain = self.get_parameter('adaptive_gain').value
        self.error_threshold = self.get_parameter('error_threshold').value
        self.max_adaptation = self.get_parameter('max_adaptation').value
        
        self.max_linear_vel = self.get_parameter('max_linear_vel').value
        self.max_angular_vel = self.get_parameter('max_angular_vel').value
        self.min_linear_vel = self.get_parameter('min_linear_vel').value
        self.goal_tolerance = self.get_parameter('goal_tolerance').value
        
        self.control_frequency = self.get_parameter('control_frequency').value
        self.lookahead_time = self.get_parameter('lookahead_time').value
        
        qos = QoSProfile(depth=300)

        # Subscribers
        self.target_pose_sub = self.create_subscription(
            PoseStamped, '/target_pose', self.target_pose_callback, qos)
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, qos)
        self.local_path_sub = self.create_subscription(
            Path, '/local_path', self.local_path_callback, qos)
        self.navigation_stop_sub = self.create_subscription(
            Bool, '/navigation_stop', self.navigation_stop_callback, qos)
        
        # Publishers
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.debug_pub = self.create_publisher(Float64MultiArray, '/pid_debug', 1)
        
        # State variables
        self.current_pose = None
        self.current_velocity = None
        self.target_pose = None
        self.local_path = None
        self.navigation_stopped = False
        
        # PID state
        self.linear_error_integral = 0.0
        self.angular_error_integral = 0.0
        self.prev_linear_error = 0.0
        self.prev_angular_error = 0.0
        self.prev_time = self.get_clock().now()
        
        # Adaptive gains
        self.current_kp_linear = self.kp_linear
        self.current_kp_angular = self.kp_angular
        
        # Error history for adaptation
        self.error_history = []
        self.max_history_size = 20
        
        # Anti-windup
        self.max_integral = 1.0
        
        # Control timer
        control_period = 1.0 / self.control_frequency
        self.control_timer = self.create_timer(control_period, self.control_loop)
        
        self.get_logger().info('Adaptive PID Controller initialized')
    
    def target_pose_callback(self, msg):
        """Process target pose updates"""
        self.target_pose = msg
    
    def odom_callback(self, msg):
        """Process odometry updates"""
        self.current_pose = msg.pose.pose
        self.current_velocity = msg.twist.twist
    
    def local_path_callback(self, msg):
        """Process local path updates"""
        self.local_path = msg

    def navigation_stop_callback(self, msg):
        self.navigation_stopped = msg.data
        if msg.data:
            self.target_pose = None
            self.local_path = None
            self.linear_error_integral = 0.0
            self.angular_error_integral = 0.0

    def normalize_angle(self, angle):
        """Normalize angle to [-pi, pi]"""
        while angle > pi:
            angle -= 2.0 * pi
        while angle < -pi:
            angle += 2.0 * pi
        return angle
    
    def quaternion_to_yaw(self, orientation):
        """Convert quaternion to yaw angle - FIXED VERSION"""
        x = orientation.x
        y = orientation.y
        z = orientation.z
        w = orientation.w
        
        # Convert to yaw
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = atan2(siny_cosp, cosy_cosp)
        
        return yaw
    
    def calculate_lookahead_target(self):
        """Calculate lookahead target from local path"""
        if self.local_path is None or len(self.local_path.poses) < 2:
            return self.target_pose
        
        if self.current_pose is None or self.current_velocity is None:
            return self.target_pose
        
        # Calculate lookahead distance based on current speed
        current_speed = sqrt(self.current_velocity.linear.x**2 + 
                           self.current_velocity.linear.y**2)
        lookahead_distance = max(0.2, current_speed * self.lookahead_time)
        
        # Find point on path at lookahead distance
        robot_x = self.current_pose.position.x
        robot_y = self.current_pose.position.y
        
        # Find closest point on path
        min_distance = float('inf')
        closest_idx = 0
        
        for i, pose in enumerate(self.local_path.poses):
            distance = sqrt((robot_x - pose.pose.position.x)**2 + 
                          (robot_y - pose.pose.position.y)**2)
            if distance < min_distance:
                min_distance = distance
                closest_idx = i
        
        # Find lookahead point
        cumulative_distance = 0
        lookahead_idx = closest_idx
        
        for i in range(closest_idx, len(self.local_path.poses) - 1):
            current_wp = self.local_path.poses[i]
            next_wp = self.local_path.poses[i + 1]
            
            segment_distance = sqrt(
                (next_wp.pose.position.x - current_wp.pose.position.x)**2 + 
                (next_wp.pose.position.y - current_wp.pose.position.y)**2)
            
            if cumulative_distance + segment_distance >= lookahead_distance:
                # Interpolate along segment
                ratio = (lookahead_distance - cumulative_distance) / segment_distance
                
                lookahead_pose = PoseStamped()
                lookahead_pose.header = self.local_path.header
                lookahead_pose.pose.position.x = (
                    current_wp.pose.position.x + 
                    ratio * (next_wp.pose.position.x - current_wp.pose.position.x))
                lookahead_pose.pose.position.y = (
                    current_wp.pose.position.y + 
                    ratio * (next_wp.pose.position.y - current_wp.pose.position.y))
                lookahead_pose.pose.orientation = next_wp.pose.orientation
                
                return lookahead_pose
            
            cumulative_distance += segment_distance
            lookahead_idx = i + 1
        
        # Return last pose if lookahead extends beyond path
        return self.local_path.poses[-1]
    
    def adapt_gains(self, linear_error, angular_error):
        """Adapt PID gains based on error magnitude and history"""
        # Add current errors to history
        current_error = sqrt(linear_error**2 + angular_error**2)
        self.error_history.append(current_error)
        
        # Maintain history size
        if len(self.error_history) > self.max_history_size:
            self.error_history.pop(0)
        
        # Calculate error statistics
        if len(self.error_history) < 5:
            return
        
        avg_error = sum(self.error_history) / len(self.error_history)
        
        # Adapt linear gain
        if avg_error > self.error_threshold:
            # Increase gain for large errors
            adaptation_factor = 1.0 + self.adaptive_gain * (avg_error / self.error_threshold)
            self.current_kp_linear = min(self.kp_linear * adaptation_factor, 
                                       self.kp_linear * self.max_adaptation)
        else:
            # Decrease gain for small errors
            adaptation_factor = 1.0 - self.adaptive_gain * (1.0 - avg_error / self.error_threshold)
            self.current_kp_linear = max(self.kp_linear * adaptation_factor, 
                                       self.kp_linear / self.max_adaptation)
        
        # Adapt angular gain
        if abs(angular_error) > 0.5:
            adaptation_factor = 1.0 + self.adaptive_gain * (abs(angular_error) / 0.5)
            self.current_kp_angular = min(self.kp_angular * adaptation_factor, 
                                        self.kp_angular * self.max_adaptation)
        else:
            adaptation_factor = 1.0 - self.adaptive_gain * (1.0 - abs(angular_error) / 0.5)
            self.current_kp_angular = max(self.kp_angular * adaptation_factor, 
                                        self.kp_angular / self.max_adaptation)
    
    def calculate_control_commands(self):
        """Calculate control commands using adaptive PID"""
        if self.current_pose is None or self.target_pose is None:
            return None
        
        # Get lookahead target
        lookahead_target = self.calculate_lookahead_target()
        if lookahead_target is None:
            lookahead_target = self.target_pose
        
        # Calculate position errors
        dx = lookahead_target.pose.position.x - self.current_pose.position.x
        dy = lookahead_target.pose.position.y - self.current_pose.position.y
        linear_error = sqrt(dx**2 + dy**2)
        
        # Get current yaw - FIXED VERSION
        current_yaw = self.quaternion_to_yaw(self.current_pose.orientation)
        
        # Calculate desired heading
        desired_yaw = atan2(dy, dx)
        angular_error = self.normalize_angle(desired_yaw - current_yaw)
        
        # Time calculation
        current_time = self.get_clock().now()
        dt = (current_time - self.prev_time).nanoseconds / 1e9
        self.prev_time = current_time
        
        if dt <= 0 or dt > 1.0:  # Skip if dt is invalid
            return None
        
        # Adapt gains
        self.adapt_gains(linear_error, angular_error)
        
        # PID for linear velocity
        self.linear_error_integral += linear_error * dt
        self.linear_error_integral = np.clip(self.linear_error_integral, 
                                            -self.max_integral, self.max_integral)
        
        linear_error_derivative = (linear_error - self.prev_linear_error) / dt
        
        linear_command = (self.current_kp_linear * linear_error + 
                         self.ki_linear * self.linear_error_integral + 
                         self.kd_linear * linear_error_derivative)
        
        # PID for angular velocity
        self.angular_error_integral += angular_error * dt
        self.angular_error_integral = np.clip(self.angular_error_integral, 
                                             -self.max_integral, self.max_integral)
        
        angular_error_derivative = (angular_error - self.prev_angular_error) / dt
        
        angular_command = (self.current_kp_angular * angular_error + 
                          self.ki_angular * self.angular_error_integral + 
                          self.kd_angular * angular_error_derivative)
        
        # Update previous errors
        self.prev_linear_error = linear_error
        self.prev_angular_error = angular_error
        
        # Apply velocity constraints
        linear_command = np.clip(linear_command, 0.0, self.max_linear_vel)
        angular_command = np.clip(angular_command, -self.max_angular_vel, self.max_angular_vel)
        
        # Apply minimum velocity only if far from goal
        if linear_error > 0.3:  # Far from goal
            if linear_command > 0 and linear_command < self.min_linear_vel:
                linear_command = self.min_linear_vel
        
        # Reduce linear velocity for sharp turns
        if abs(angular_error) > 0.5:
            turn_factor = 1.0 - min(abs(angular_error) / pi, 0.7)
            linear_command *= turn_factor
        
        # Stop if goal reached
        if linear_error < self.goal_tolerance:
            linear_command = 0.0
            angular_command = 0.0
            # Reset integrals when at goal
            self.linear_error_integral = 0.0
            self.angular_error_integral = 0.0
        
        # Create command message
        cmd_vel = Twist()
        cmd_vel.linear.x = linear_command
        cmd_vel.angular.z = angular_command
        
        # Publish debug
        debug_msg = Float64MultiArray()
        debug_msg.data = [
            linear_error, angular_error,
            linear_command, angular_command,
            self.current_kp_linear, self.current_kp_angular,
            self.linear_error_integral, self.angular_error_integral
        ]
        self.debug_pub.publish(debug_msg)
        
        return cmd_vel
    
    def control_loop(self):
        """Main control loop"""
        if self.navigation_stopped:
            self.cmd_vel_pub.publish(Twist())
            return

        cmd_vel = self.calculate_control_commands()
        
        if cmd_vel is not None:
            self.cmd_vel_pub.publish(cmd_vel)
        else:
            # Publish stop if no valid control
            stop_cmd = Twist()
            self.cmd_vel_pub.publish(stop_cmd)

def main(args=None):
    rclpy.init(args=args)
    node = AdaptivePIDController()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except:
            pass

if __name__ == '__main__':
    main()

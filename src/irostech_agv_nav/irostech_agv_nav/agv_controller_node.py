#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Point, Pose, PoseStamped
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid, Path
from std_msgs.msg import String, Float32, Bool
import numpy as np
import math
import heapq
from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class AGVConfig:
    """AGV Configuration Parameters"""
    wheelbase: float = 0.16        # m (16cm)
    wheel_radius: float = 0.03     # m (3cm)
    track_length: float = 0.18     # m (18cm)
    max_linear_vel: float = 0.5    # m/s
    max_angular_vel: float = 1.5   # rad/s
    max_pwm: int = 255
    min_pwm: int = 95              # Minimum PWM threshold
    pwm_deadzone: int = 10         # PWM deadzone untuk stop detection
    
    # Navigation parameters
    goal_tolerance: float = 0.1    # m
    obstacle_threshold: float = 0.3 # m
    potential_field_range: float = 1.0 # m

class PIDController:
    """Adaptive PID Controller"""
    def __init__(self, kp=1.0, ki=0.1, kd=0.05):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0.0
        self.integral = 0.0
        self.max_integral = 1.0
        
    def update(self, error, dt):
        # Proportional
        proportional = self.kp * error
        
        # Integral with windup protection
        self.integral += error * dt
        self.integral = max(-self.max_integral, min(self.max_integral, self.integral))
        integral = self.ki * self.integral
        
        # Derivative
        derivative = self.kd * (error - self.prev_error) / dt if dt > 0 else 0.0
        self.prev_error = error
        
        return proportional + integral + derivative
    
    def adapt_gains(self, error_magnitude):
        """Adaptive gain tuning based on error magnitude"""
        if error_magnitude > 1.0:
            self.kp = min(2.0, self.kp * 1.1)
        elif error_magnitude < 0.1:
            self.kp = max(0.5, self.kp * 0.9)

class AStarPlanner:
    """A* Path Planning Algorithm"""
    def __init__(self, resolution=0.05):
        self.resolution = resolution
        
    def heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)
    
    def get_neighbors(self, node: Tuple[int, int], grid_shape: Tuple[int, int]) -> List[Tuple[int, int]]:
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = node[0] + dx, node[1] + dy
                if 0 <= nx < grid_shape[0] and 0 <= ny < grid_shape[1]:
                    neighbors.append((nx, ny))
        return neighbors
    
    def plan(self, grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """A* pathfinding algorithm"""
        open_set = [(0, start)]
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}
        
        while open_set:
            current = heapq.heappop(open_set)[1]
            
            if current == goal:
                # Reconstruct path
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1]
            
            for neighbor in self.get_neighbors(current, grid.shape):
                if grid[neighbor[0], neighbor[1]] > 50:  # Obstacle threshold
                    continue
                
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        return None

class PotentialFieldController:
    """Potential Field for Obstacle Avoidance"""
    def __init__(self, config: AGVConfig):
        self.config = config
        self.attractive_gain = 1.0
        self.repulsive_gain = 2.0
        
    def calculate_attractive_force(self, current_pos: Point, goal_pos: Point) -> Tuple[float, float]:
        """Calculate attractive force towards goal"""
        dx = goal_pos.x - current_pos.x
        dy = goal_pos.y - current_pos.y
        distance = math.sqrt(dx**2 + dy**2)
        
        if distance < self.config.goal_tolerance:
            return 0.0, 0.0
        
        fx = self.attractive_gain * dx
        fy = self.attractive_gain * dy
        return fx, fy
    
    def calculate_repulsive_force(self, current_pos: Point, obstacles: List[Point]) -> Tuple[float, float]:
        """Calculate repulsive force from obstacles"""
        fx_total, fy_total = 0.0, 0.0
        
        for obs in obstacles:
            dx = current_pos.x - obs.x
            dy = current_pos.y - obs.y
            distance = math.sqrt(dx**2 + dy**2)
            
            if distance < self.config.potential_field_range and distance > 0:
                force_magnitude = self.repulsive_gain * (1/distance - 1/self.config.potential_field_range) / (distance**2)
                fx_total += force_magnitude * dx / distance
                fy_total += force_magnitude * dy / distance
        
        return fx_total, fy_total

class AGVControllerROS2(Node):
    """Main ROS2 AGV Controller Node"""
    
    def __init__(self):
        super().__init__('agv_controller')
        self.config = AGVConfig()
        
        # Controllers
        self.linear_pid = PIDController(kp=1.0, ki=0.1, kd=0.05)
        self.angular_pid = PIDController(kp=2.0, ki=0.2, kd=0.1)
        self.potential_field = PotentialFieldController(self.config)
        self.path_planner = AStarPlanner()
        
        # State variables
        self.current_pose = Pose()
        self.goal_pose = Pose()
        self.obstacles = []
        self.planned_path = []
        self.current_path_index = 0
        self.navigation_mode = "manual"  # manual, autonomous, potential_field
        
        # Publishers
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.status_pub = self.create_publisher(String, '/agv_status', 10)
        self.path_pub = self.create_publisher(Path, '/planned_path', 10)
        self.motor_left_pub = self.create_publisher(Float32, '/left_motor_speed', 10)
        self.motor_right_pub = self.create_publisher(Float32, '/right_motor_speed', 10)
        
        # Subscribers
        self.manual_cmd_sub = self.create_subscription(Twist, '/manual_cmd_vel', self.manual_cmd_callback, 10)
        self.pose_sub = self.create_subscription(PoseStamped, '/current_pose', self.pose_callback, 10)
        self.goal_sub = self.create_subscription(PoseStamped, '/goal_pose', self.goal_callback, 10)
        self.laser_sub = self.create_subscription(LaserScan, '/scan', self.laser_callback, 10)
        self.map_sub = self.create_subscription(OccupancyGrid, '/map', self.map_callback, 10)
        self.nav_mode_sub = self.create_subscription(String, '/navigation_mode', self.nav_mode_callback, 10)
        
        # Timers
        self.control_timer = self.create_timer(0.1, self.control_loop)  # 10 Hz
        self.status_timer = self.create_timer(1.0, self.publish_status)  # 1 Hz
        
        self.get_logger().info("AGV Controller ROS2 Node Initialized")
        self.get_logger().info(f"Wheelbase: {self.config.wheelbase}m, Wheel radius: {self.config.wheel_radius}m")
        
    def manual_cmd_callback(self, msg: Twist):
        """Handle manual control commands"""
        if self.navigation_mode == "manual":
            self.execute_velocity_command(msg)
    
    def pose_callback(self, msg: PoseStamped):
        """Update current pose"""
        self.current_pose = msg.pose
    
    def goal_callback(self, msg: PoseStamped):
        """Set new navigation goal"""
        self.goal_pose = msg.pose
        self.get_logger().info(f"New goal received: ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})")
        if self.navigation_mode == "autonomous":
            self.plan_path()
    
    def laser_callback(self, msg: LaserScan):
        """Process laser scan for obstacle detection"""
        self.obstacles = []
        angle = msg.angle_min
        
        for i, distance in enumerate(msg.ranges):
            if msg.range_min <= distance <= msg.range_max:
                if distance < self.config.obstacle_threshold:
                    x = distance * math.cos(angle)
                    y = distance * math.sin(angle)
                    obstacle = Point()
                    obstacle.x = self.current_pose.position.x + x
                    obstacle.y = self.current_pose.position.y + y
                    self.obstacles.append(obstacle)
            angle += msg.angle_increment
    
    def map_callback(self, msg: OccupancyGrid):
        """Update occupancy grid map"""
        self.occupancy_grid = msg
    
    def nav_mode_callback(self, msg: String):
        """Change navigation mode"""
        self.navigation_mode = msg.data
        self.get_logger().info(f"Navigation mode changed to: {self.navigation_mode}")
    
    def plan_path(self):
        """Plan path using A* algorithm"""
        if not hasattr(self, 'occupancy_grid'):
            self.get_logger().warn("No map available for path planning")
            return
        
        # Convert poses to grid coordinates
        resolution = self.occupancy_grid.info.resolution
        origin_x = self.occupancy_grid.info.origin.position.x
        origin_y = self.occupancy_grid.info.origin.position.y
        
        start_x = int((self.current_pose.position.x - origin_x) / resolution)
        start_y = int((self.current_pose.position.y - origin_y) / resolution)
        goal_x = int((self.goal_pose.position.x - origin_x) / resolution)
        goal_y = int((self.goal_pose.position.y - origin_y) / resolution)
        
        # Create grid from occupancy data
        width = self.occupancy_grid.info.width
        height = self.occupancy_grid.info.height
        grid = np.array(self.occupancy_grid.data).reshape((height, width))
        
        # Plan path
        path_grid = self.path_planner.plan(grid, (start_y, start_x), (goal_y, goal_x))
        
        if path_grid:
            # Convert back to world coordinates
            self.planned_path = []
            for py, px in path_grid:
                world_x = px * resolution + origin_x
                world_y = py * resolution + origin_y
                self.planned_path.append(Point(x=world_x, y=world_y))
            
            self.current_path_index = 0
            self.publish_path()
            self.get_logger().info(f"Path planned with {len(self.planned_path)} waypoints")
        else:
            self.get_logger().warn("Failed to plan path")
    
    def control_loop(self):
        """Main control loop"""
        if self.navigation_mode == "autonomous" and self.planned_path:
            self.follow_path()
        elif self.navigation_mode == "potential_field":
            self.potential_field_navigation()
    
    def follow_path(self):
        """Follow planned path with PID control"""
        if self.current_path_index >= len(self.planned_path):
            # Goal reached
            self.stop_robot()
            return
        
        target = self.planned_path[self.current_path_index]
        
        # Calculate distance to current waypoint
        dx = target.x - self.current_pose.position.x
        dy = target.y - self.current_pose.position.y
        distance = math.sqrt(dx**2 + dy**2)
        
        # Check if waypoint reached
        if distance < 0.1:  # 10cm tolerance
            self.current_path_index += 1
            return
        
        # Calculate desired heading
        desired_yaw = math.atan2(dy, dx)
        current_yaw = self.get_yaw_from_pose(self.current_pose)
        yaw_error = self.normalize_angle(desired_yaw - current_yaw)
        
        # PID control
        dt = 0.1  # Timer period
        linear_vel = self.linear_pid.update(distance, dt)
        angular_vel = self.angular_pid.update(yaw_error, dt)
        
        # Adapt PID gains
        self.linear_pid.adapt_gains(distance)
        self.angular_pid.adapt_gains(abs(yaw_error))
        
        # Limit velocities
        linear_vel = max(-self.config.max_linear_vel, min(self.config.max_linear_vel, linear_vel))
        angular_vel = max(-self.config.max_angular_vel, min(self.config.max_angular_vel, angular_vel))
        
        # Create and publish velocity command
        cmd = Twist()
        cmd.linear.x = linear_vel
        cmd.angular.z = angular_vel
        self.execute_velocity_command(cmd)
    
    def potential_field_navigation(self):
        """Navigate using potential field method"""
        goal_point = Point()
        goal_point.x = self.goal_pose.position.x
        goal_point.y = self.goal_pose.position.y
        
        current_point = Point()
        current_point.x = self.current_pose.position.x
        current_point.y = self.current_pose.position.y
        
        # Calculate forces
        fx_att, fy_att = self.potential_field.calculate_attractive_force(current_point, goal_point)
        fx_rep, fy_rep = self.potential_field.calculate_repulsive_force(current_point, self.obstacles)
        
        # Total force
        fx_total = fx_att + fx_rep
        fy_total = fy_att + fy_rep
        
        # Convert to velocity commands
        force_magnitude = math.sqrt(fx_total**2 + fy_total**2)
        if force_magnitude > 0:
            desired_yaw = math.atan2(fy_total, fx_total)
            current_yaw = self.get_yaw_from_pose(self.current_pose)
            yaw_error = self.normalize_angle(desired_yaw - current_yaw)
            
            linear_vel = min(self.config.max_linear_vel, force_magnitude * 0.5)
            angular_vel = max(-self.config.max_angular_vel, 
                            min(self.config.max_angular_vel, yaw_error * 2.0))
            
            cmd = Twist()
            cmd.linear.x = linear_vel
            cmd.angular.z = angular_vel
            self.execute_velocity_command(cmd)
    
    def apply_pwm_threshold(self, pwm_value: int) -> int:
        """Apply PWM threshold limits and deadzone"""
        if abs(pwm_value) < self.config.pwm_deadzone:
            return 0  # Stop motor if below deadzone
        
        if pwm_value > 0:
            # Positive direction: map from min_pwm to max_pwm
            return max(self.config.min_pwm, min(self.config.max_pwm, pwm_value))
        elif pwm_value < 0:
            # Negative direction: map from -min_pwm to -max_pwm
            return min(-self.config.min_pwm, max(-self.config.max_pwm, pwm_value))
        else:
            return 0
    
    def scale_pwm_with_threshold(self, velocity: float, max_velocity: float) -> int:
        """Scale velocity to PWM with minimum threshold applied"""
        if abs(velocity) < 0.01:  # Very small velocity, stop motor
            return 0
        
        # Calculate raw PWM (0 to max_pwm range)
        raw_pwm = int(abs(velocity) / max_velocity * self.config.max_pwm)
        
        # Apply threshold mapping
        if raw_pwm > 0:
            # Map from 0-max_pwm to min_pwm-max_pwm
            pwm_range = self.config.max_pwm - self.config.min_pwm
            scaled_pwm = self.config.min_pwm + int(raw_pwm / self.config.max_pwm * pwm_range)
            scaled_pwm = min(self.config.max_pwm, scaled_pwm)
            
            # Apply direction
            return scaled_pwm if velocity >= 0 else -scaled_pwm
        
        return 0
    def execute_velocity_command(self, cmd: Twist):
        """Convert velocity command to differential drive with PWM thresholds"""
        linear_x = max(-self.config.max_linear_vel, min(self.config.max_linear_vel, cmd.linear.x))
        angular_z = max(-self.config.max_angular_vel, min(self.config.max_angular_vel, cmd.angular.z))
        
        # Differential drive calculation
        left_vel = linear_x - (angular_z * self.config.wheelbase / 2.0)
        right_vel = linear_x + (angular_z * self.config.wheelbase / 2.0)
        
        # Convert to PWM with threshold applied
        left_pwm = self.scale_pwm_with_threshold(left_vel, self.config.max_linear_vel)
        right_pwm = self.scale_pwm_with_threshold(right_vel, self.config.max_linear_vel)
        
        # Log PWM values for debugging
        self.get_logger().debug(f"PWM Command - Left: {left_pwm}, Right: {right_pwm}")
        
        # Publish motor speeds
        left_msg = Float32()
        right_msg = Float32()
        left_msg.data = float(left_pwm)
        right_msg.data = float(right_pwm)
        
        self.motor_left_pub.publish(left_msg)
        self.motor_right_pub.publish(right_msg)
        
        # Also publish cmd_vel for ESP32
        self.cmd_vel_pub.publish(cmd)
    
    def stop_robot(self):
        """Stop the robot"""
        cmd = Twist()
        self.execute_velocity_command(cmd)
    
    def get_yaw_from_pose(self, pose: Pose) -> float:
        """Extract yaw angle from quaternion"""
        # Convert quaternion to yaw
        siny_cosp = 2 * (pose.orientation.w * pose.orientation.z + pose.orientation.x * pose.orientation.y)
        cosy_cosp = 1 - 2 * (pose.orientation.y * pose.orientation.y + pose.orientation.z * pose.orientation.z)
        return math.atan2(siny_cosp, cosy_cosp)
    
    def normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-pi, pi]"""
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle
    
    def publish_path(self):
        """Publish planned path for visualization"""
        path_msg = Path()
        path_msg.header.frame_id = "map"
        path_msg.header.stamp = self.get_clock().now().to_msg()
        
        for point in self.planned_path:
            pose_stamped = PoseStamped()
            pose_stamped.header = path_msg.header
            pose_stamped.pose.position = point
            path_msg.poses.append(pose_stamped)
        
        self.path_pub.publish(path_msg)
    
    def publish_status(self):
        """Publish AGV status"""
        status = f"Mode: {self.navigation_mode}, "
        status += f"Pos: ({self.current_pose.position.x:.2f}, {self.current_pose.position.y:.2f}), "
        status += f"Obstacles: {len(self.obstacles)}, "
        status += f"Path waypoints: {len(self.planned_path) - self.current_path_index}, "
        status += f"PWM Range: {self.config.min_pwm}-{self.config.max_pwm}"
        
        msg = String()
        msg.data = status
        self.status_pub.publish(msg)

def main():
    rclpy.init()
    
    try:
        agv_controller = AGVControllerROS2()
        rclpy.spin(agv_controller)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()
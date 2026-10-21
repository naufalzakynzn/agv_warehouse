#!/usr/bin/env python3
"""
Potential Field Local Planner Node - FULLY FIXED VERSION
Subscribes to: /scan, /global_path, /tf, /odom
Publishes: /local_path, /target_pose, /obstacle_detected
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped, Twist, Vector3
from std_msgs.msg import Bool, ColorRGBA
from tf2_ros import TransformListener, Buffer, LookupException, ConnectivityException, ExtrapolationException
import numpy as np
from math import sqrt, atan2, cos, sin, pi
from rclpy.qos import QoSProfile
from rclpy.duration import Duration
from visualization_msgs.msg import Marker, MarkerArray


class PotentialFieldPlanner(Node):
    def __init__(self):
        super().__init__('potential_field_planner')
        
        qos = QoSProfile(depth=300)

        # Parameters
        self.declare_parameter('attractive_gain', 1.0)
        self.declare_parameter('repulsive_gain', 0.8)
        self.declare_parameter('repulsive_range', 0.35)
        self.declare_parameter('goal_threshold', 0.3)
        self.declare_parameter('max_linear_vel', 0.3)
        self.declare_parameter('max_angular_vel', 1.0)
        self.declare_parameter('lookahead_distance', 0.5)
        self.declare_parameter('min_lookahead_distance', 0.15)
        self.declare_parameter('final_approach_distance', 0.75)
        self.declare_parameter('oscillation_timeout', 5.0)
        self.declare_parameter('force_smooth_alpha', 0.3)
        self.declare_parameter('force_deadband', 0.01)
        
        self.attractive_gain = self.get_parameter('attractive_gain').value
        self.repulsive_gain = self.get_parameter('repulsive_gain').value
        self.repulsive_range = self.get_parameter('repulsive_range').value
        self.goal_threshold = self.get_parameter('goal_threshold').value
        self.max_linear_vel = self.get_parameter('max_linear_vel').value
        self.max_angular_vel = self.get_parameter('max_angular_vel').value
        self.lookahead_distance = self.get_parameter('lookahead_distance').value
        self.min_lookahead_distance = self.get_parameter('min_lookahead_distance').value
        self.final_approach_distance = self.get_parameter('final_approach_distance').value
        self.oscillation_timeout = self.get_parameter('oscillation_timeout').value
        self.force_smooth_alpha = self.get_parameter('force_smooth_alpha').value
        self.force_deadband = self.get_parameter('force_deadband').value

        # Subscribers
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos)
        self.global_path_sub = self.create_subscription(
            Path, '/global_path', self.global_path_callback, qos)
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, qos)
        
        # Publishers
        self.local_path_pub = self.create_publisher(Path, '/local_path', 1)
        self.target_pose_pub = self.create_publisher(PoseStamped, '/target_pose', 10)
        self.obstacle_pub = self.create_publisher(Bool, '/obstacle_detected', 1)
        self.navigation_stop_pub = self.create_publisher(Bool, '/navigation_stop', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/pf_visualization', 10)
        
        # TF
        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # State variables
        self.current_scan = None
        self.global_path = None
        self.current_pose = None
        self.current_velocity = None
        self.target_waypoint_idx = 0

        # Force smoothing
        self.smooth_fx = 0.0
        self.smooth_fy = 0.0
        
        # Oscillation detection
        self.position_history = []
        self.last_force_time = self.get_clock().now()
        self.stuck_threshold = 0.25  # Threshold untuk deteksi stuck (meter) (originally 0.2) - ditingkatkan untuk lebih toleran terhadap noise
        self.stuck_count = 0
        self.recovery_direction = 1.0  # 1.0 untuk maju, -1.0 untuk mundur (akan dibalik saat recovery) - ditambahkan untuk strategi recovery yang lebih agresif
        self.recovery_step = 0  # Langkah dalam proses recovery (0 = belum mulai, 1 = fase pertama, 2 = fase kedua) - ditambahkan untuk mengelola proses recovery yang lebih kompleks
        
        # Control loop timer
        self.timer = self.create_timer(0.05, self.control_loop)  # 20Hz
        
        self.get_logger().info('Potential Field Local Planner initialized')
    
    def scan_callback(self, msg):
        """Process laser scan data"""
        self.current_scan = msg
    
    def global_path_callback(self, msg):
        """Process global path updates"""
        self.global_path = msg
        self.target_waypoint_idx = 0
        self.publish_navigation_stop(len(msg.poses) == 0)
        self.get_logger().info(f'New global path received: {len(msg.poses)} waypoints')

    def publish_navigation_stop(self, stopped):
        stop_msg = Bool()
        stop_msg.data = stopped
        self.navigation_stop_pub.publish(stop_msg)
    
    def odom_callback(self, msg):
        """Process odometry data"""
        self.current_pose = msg.pose.pose
        self.current_velocity = msg.twist.twist
        
        # Add to position history for oscillation detection
        current_time = self.get_clock().now()

        self.position_history.append({
            'time': current_time,
            'x': msg.pose.pose.position.x,
            'y': msg.pose.pose.position.y
        })
        
        # Keep only last 5 seconds of history
        cutoff_time = current_time - rclpy.duration.Duration(seconds=5)
        self.position_history = [p for p in self.position_history 
                               if p['time'] > cutoff_time]
    
    def quaternion_to_yaw(self, orientation):
        """Convert quaternion to yaw angle - FIXED VERSION"""
        # Extract quaternion components
        x = orientation.x
        y = orientation.y
        z = orientation.z
        w = orientation.w
        
        # Convert to yaw using standard formula
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = atan2(siny_cosp, cosy_cosp)
        
        return yaw
    
    def get_robot_pose(self):
        """Get current robot pose from TF"""
        try:
            transform = self.tf_buffer.lookup_transform(
                'map',
                'base_footprint',
                rclpy.time.Time(),  # Get latest
                timeout=Duration(seconds=1.0)
            )
            
            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.pose.position.x = transform.transform.translation.x
            pose.pose.position.y = transform.transform.translation.y
            pose.pose.position.z = transform.transform.translation.z
            pose.pose.orientation = transform.transform.rotation
            
            return pose.pose
            
        except (LookupException, ConnectivityException, ExtrapolationException) as e:
            # Return odom pose as fallback
            return self.current_pose
    
    def get_current_target_waypoint(self):
        """Get current target waypoint from global path"""
        if self.global_path is None or len(self.global_path.poses) == 0:
            return None
        
        robot_pose = self.get_robot_pose()
        if robot_pose is None:
            return None
        
        # Find closest waypoint ahead of robot
        min_distance = float('inf')
        closest_idx = self.target_waypoint_idx
        
        for i in range(self.target_waypoint_idx, len(self.global_path.poses)):
            waypoint = self.global_path.poses[i]
            distance = sqrt((robot_pose.position.x - waypoint.pose.position.x)**2 + 
                          (robot_pose.position.y - waypoint.pose.position.y)**2)
            
            if distance < min_distance:
                min_distance = distance
                closest_idx = i
            
            # Advance to next waypoint if close enough
            if distance < self.goal_threshold and i == self.target_waypoint_idx:
                self.target_waypoint_idx = min(i + 1, len(self.global_path.poses) - 1)
        
        # Apply lookahead
        lookahead_idx = closest_idx
        cumulative_distance = 0
        final_goal = self.global_path.poses[-1]
        distance_to_goal = sqrt(
            (robot_pose.position.x - final_goal.pose.position.x)**2 +
            (robot_pose.position.y - final_goal.pose.position.y)**2
        )
        lookahead_distance = self.get_adaptive_lookahead(distance_to_goal)
        
        for i in range(closest_idx, len(self.global_path.poses) - 1):
            current_wp = self.global_path.poses[i]
            next_wp = self.global_path.poses[i + 1]
            
            segment_distance = sqrt(
                (next_wp.pose.position.x - current_wp.pose.position.x)**2 + 
                (next_wp.pose.position.y - current_wp.pose.position.y)**2)
            
            cumulative_distance += segment_distance
            
            if cumulative_distance >= lookahead_distance:
                lookahead_idx = i + 1
                break
        
        return self.global_path.poses[lookahead_idx]

    def get_adaptive_lookahead(self, distance_to_goal):
        """Reduce lookahead smoothly during the final approach to the goal."""
        if self.final_approach_distance <= 0.0:
            return self.lookahead_distance

        approach_ratio = min(1.0, distance_to_goal / self.final_approach_distance)
        return self.min_lookahead_distance + (
            self.lookahead_distance - self.min_lookahead_distance
        ) * approach_ratio
    
    def calculate_attractive_force(self, robot_pose, target_pose):
        """Calculate attractive force towards target"""
        dx = target_pose.pose.position.x - robot_pose.position.x
        dy = target_pose.pose.position.y - robot_pose.position.y
        distance = sqrt(dx**2 + dy**2)
        
        if distance < 0.01:
            return 0.0, 0.0
        
        # Normalize and scale
        fx = self.attractive_gain * dx / distance
        fy = self.attractive_gain * dy / distance
        
        return fx, fy
    
    def calculate_repulsive_force(self, robot_pose):
        """Calculate repulsive force from obstacles"""
        if self.current_scan is None:
            return 0.0, 0.0
        
        fx_total = 0.0
        fy_total = 0.0
        obstacle_detected = False
        
        # Get robot yaw - FIXED VERSION
        robot_yaw = self.quaternion_to_yaw(robot_pose.orientation)
        
        for i, range_val in enumerate(self.current_scan.ranges):
            if (range_val < self.current_scan.range_min or 
                range_val > self.current_scan.range_max or
                range_val > self.repulsive_range):
                continue
            
            if range_val < self.repulsive_range:
                obstacle_detected = True
                
                # Calculate obstacle position in global frame
                angle = self.current_scan.angle_min + i * self.current_scan.angle_increment
                global_angle = robot_yaw + angle
                
                obs_x = robot_pose.position.x + range_val * cos(global_angle)
                obs_y = robot_pose.position.y + range_val * sin(global_angle)
                
                # Calculate repulsive force
                dx = robot_pose.position.x - obs_x
                dy = robot_pose.position.y - obs_y
                distance = sqrt(dx**2 + dy**2)
                
                if distance > 0.01:
                    # Repulsive force inversely proportional to distance
                    force_magnitude = self.repulsive_gain * (1.0/distance - 1.0/self.repulsive_range) / (distance**2)
                    fx_total += force_magnitude * dx / distance
                    fy_total += force_magnitude * dy / distance
        
        # Publish obstacle detection status
        obstacle_msg = Bool()
        obstacle_msg.data = obstacle_detected
        self.obstacle_pub.publish(obstacle_msg)

        return fx_total, fy_total
    
    def check_oscillation(self):
        """Check if robot is oscillating (stuck) - IMPROVED VERSION"""
        if len(self.position_history) < 20:  # Need enough history
            return False
            
            
        if self.global_path and len(self.global_path.poses) > 0:
            robot_pose = self.get_robot_pose()
            if robot_pose:
                final_goal = self.global_path.poses[-1]
                dist_to_goal = sqrt(
                    (robot_pose.position.x - final_goal.pose.position.x)**2 +
                    (robot_pose.position.y - final_goal.pose.position.y)**2
                )
                if dist_to_goal < self.goal_threshold * 2:
                    return False  # Dekat goal, jangan anggap stuck
        
        # Check recent positions (last 2 seconds = ~40 positions at 20Hz)
        recent_positions = self.position_history[-40:]
        
        if len(recent_positions) < 2:
            return False
        
        # Calculate total distance traveled
        total_distance = 0
        for i in range(1, len(recent_positions)):
            dx = recent_positions[i]['x'] - recent_positions[i-1]['x']
            dy = recent_positions[i]['y'] - recent_positions[i-1]['y']
            distance = sqrt(dx**2 + dy**2)
            total_distance += distance
        
        # Check if robot moved very little
        is_stuck = total_distance < self.stuck_threshold
        
        if is_stuck:
            self.stuck_count += 1
        else:
            self.stuck_count = max(0, self.stuck_count - 2)
        
        # Only consider stuck if consistently not moving
        return self.stuck_count > 10


    def is_goal_blocked_by_obstacle(self, robot_pose):
        """
        Cek apakah arah ke goal diblokir obstacle.
        Hanya aktif ketika robot sudah dekat ke goal (< 1.0m).
        Dipanggil dari control_loop sebelum navigasi normal.
        """
        if self.current_scan is None or self.global_path is None:
            return False

        final_goal = self.global_path.poses[-1]
        robot_yaw  = self.quaternion_to_yaw(robot_pose.orientation)

        dx = final_goal.pose.position.x - robot_pose.position.x
        dy = final_goal.pose.position.y - robot_pose.position.y
        dist_to_goal = sqrt(dx**2 + dy**2)

        # Hanya cek jika sudah cukup dekat ke goal
        if dist_to_goal > 1.0:
            return False

        goal_yaw = atan2(dy, dx)

        scan = self.current_scan
        for i, r in enumerate(scan.ranges):
            if r < scan.range_min or r > scan.range_max:
                continue

            angle      = scan.angle_min + i * scan.angle_increment
            global_ang = robot_yaw + angle

            # Selisih sudut ray ini dengan arah ke goal
            diff = global_ang - goal_yaw
            while diff >  pi: diff -= 2*pi
            while diff < -pi: diff += 2*pi

            # Ray mengarah ke goal (cone ±30°) dan ada obstacle dekat
            if abs(diff) < pi/6 and r < 0.3:
                return True

        return False
    
    def smooth_force(self, fx: float, fy: float) -> tuple[float, float]:
        """Apply exponential smoothing to the calculated force vector."""
        self.smooth_fx = self.force_smooth_alpha * fx + (1.0 - self.force_smooth_alpha) * self.smooth_fx
        self.smooth_fy = self.force_smooth_alpha * fy + (1.0 - self.force_smooth_alpha) * self.smooth_fy
        return self.smooth_fx, self.smooth_fy
    
    def calculate_potential_field_target(self):
        robot_pose = self.get_robot_pose()
        if robot_pose is None:
            return None

        target_waypoint = self.get_current_target_waypoint()
        if target_waypoint is None:
            return None

    # ── Hitung arah global path sebagai referensi ────────────
    # Ini yang jadi "patokan" seberapa jauh robot boleh belok
        path_dx = target_waypoint.pose.position.x - robot_pose.position.x
        path_dy = target_waypoint.pose.position.y - robot_pose.position.y
        path_yaw = atan2(path_dy, path_dx)  # arah global path A*

    # Calculate forces
        fx_attr, fy_attr = self.calculate_attractive_force(robot_pose, target_waypoint)
        fx_rep, fy_rep   = self.calculate_repulsive_force(robot_pose)

    # Reset smooth saat tidak ada obstacle
        rep_magnitude = sqrt(fx_rep**2 + fy_rep**2)
        if rep_magnitude < 0.01:
            self.smooth_fx = 0.0
            self.smooth_fy = 0.0

        fx_total = fx_attr + fx_rep
        fy_total = fy_attr + fy_rep

        fx_smooth, fy_smooth = self.smooth_force(fx_total, fy_total)

        force_magnitude = sqrt(fx_smooth**2 + fy_smooth**2)
        if force_magnitude < self.force_deadband:
            return target_waypoint

        # ── KUNCI: Clamp deviasi dari arah GLOBAL PATH (bukan heading robot) ──
        desired_yaw = atan2(fy_smooth, fx_smooth)

        # Hitung selisih dari arah path A*
        angle_diff_from_path = desired_yaw - path_yaw
        while angle_diff_from_path >  pi: angle_diff_from_path -= 2 * pi
        while angle_diff_from_path < -pi: angle_diff_from_path += 2 * pi

        # Maksimum deviasi dari global path — ini yang dikontrol
        # 60° artinya robot hanya boleh menyimpang 60° dari arah A* path
        MAX_DEV_FROM_PATH = pi / 3.0  # 60 derajat, turunkan ke pi/4 jika masih overshoot

        if abs(angle_diff_from_path) > MAX_DEV_FROM_PATH:
            # Clamp ke batas maksimum deviasi dari path
            clamped_yaw = path_yaw + MAX_DEV_FROM_PATH * (1.0 if angle_diff_from_path > 0 else -1.0)
            fx_smooth = cos(clamped_yaw)
            fy_smooth = sin(clamped_yaw)
            force_magnitude = 1.0

        # ── Hitung target position ────────────────────────────────
        final_goal = self.global_path.poses[-1]
        distance_to_goal = sqrt(
            (robot_pose.position.x - final_goal.pose.position.x)**2 +
            (robot_pose.position.y - final_goal.pose.position.y)**2
        )
        target_distance = min(0.5, force_magnitude, distance_to_goal)
        target_x = robot_pose.position.x + (fx_smooth / force_magnitude) * target_distance
        target_y = robot_pose.position.y + (fy_smooth / force_magnitude) * target_distance

        target_pose = PoseStamped()
        target_pose.header.frame_id = 'map'
        target_pose.header.stamp    = self.get_clock().now().to_msg()
        target_pose.pose.position.x = target_x
        target_pose.pose.position.y = target_y
        target_pose.pose.position.z = 0.0

        target_yaw = atan2(fy_smooth, fx_smooth)
        target_pose.pose.orientation.z = sin(target_yaw / 2.0)
        target_pose.pose.orientation.w = cos(target_yaw / 2.0)

        self.publish_force_markers(
            robot_pose,
            fx_attr, fy_attr,
            fx_rep, fy_rep,
            fx_smooth, fy_smooth
        )

        return target_pose
    
    def create_local_path(self, target_pose):
        """Create local path message"""
        if target_pose is None:
            return None
        
        robot_pose = self.get_robot_pose()
        if robot_pose is None:
            return None
        
        # Simple local path: current position to target
        local_path = Path()
        local_path.header.frame_id = 'map'
        local_path.header.stamp = self.get_clock().now().to_msg()
        
        # Add current position
        current_pose = PoseStamped()
        current_pose.header = local_path.header
        current_pose.pose = robot_pose
        local_path.poses.append(current_pose)
        
        # Add target position
        local_path.poses.append(target_pose)
        
        return local_path
    
    def control_loop(self):
        if self.global_path is None or len(self.global_path.poses) == 0:
            self.get_logger().info(
                'Waiting for a non-empty global path...',
                throttle_duration_sec=3.0
            )
            return

        robot_pose = self.get_robot_pose()
        if robot_pose is None:
            return
        if self.current_pose is None:
            self.get_logger().warn('No pose available', throttle_duration_sec=3.0)
            return
        robot_pose = self.current_pose

        final_goal   = self.global_path.poses[-1]
        dist_to_goal = sqrt(
            (robot_pose.position.x - final_goal.pose.position.x)**2 +
            (robot_pose.position.y - final_goal.pose.position.y)**2
        )

        self.get_logger().info(
            f'Distance to goal: {dist_to_goal:.3f}m',
            throttle_duration_sec=1.0)

        # ── Cek goal tercapai normal ──────────────────────────
        if dist_to_goal < self.goal_threshold:
            self.get_logger().info('Goal reached! Stopping.')
            self.publish_navigation_stop(True)
            self.global_path = None
            self.stuck_count = 0
            self.position_history.clear()
            return

        # ── Navigasi normal ───────────────────────────────────
        target_pose = self.calculate_potential_field_target()
        if target_pose is None:
            return

        self.target_pose_pub.publish(target_pose)

        local_path = self.create_local_path(target_pose)
        if local_path is not None:
            self.local_path_pub.publish(local_path)

    def publish_force_markers(self, robot_pose, fx_attr, fy_attr, fx_rep, fy_rep, fx_total, fy_total):
        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()

        # Scale factor: tune this to control arrow display length
        VIZ_SCALE = 0.3  # max arrow length in meters (was hardcoded 0.5)

        forces = [
            (fx_attr, fy_attr, 0.0, 1.0, 0.0, 0, "attractive"),
            (fx_rep,  fy_rep,  1.0, 0.0, 0.0, 1, "repulsive"),
            (fx_total, fy_total, 0.0, 0.0, 1.0, 2, "resultant"),
        ]

        for fx, fy, r, g, b, marker_id, ns in forces:
            magnitude = sqrt(fx**2 + fy**2)
            if magnitude < 0.01:
                continue

            marker = Marker()
            marker.header.frame_id = 'map'
            marker.header.stamp = now
            marker.ns = ns
            marker.id = marker_id
            marker.type = Marker.ARROW
            marker.action = Marker.ADD

            from geometry_msgs.msg import Point
            start = Point()
            start.x = robot_pose.position.x
            start.y = robot_pose.position.y
            start.z = 0.1

            # Arrow length now proportional to force magnitude, capped at VIZ_SCALE
            display_length = min(VIZ_SCALE, magnitude * VIZ_SCALE)
            end = Point()
            end.x = robot_pose.position.x + (fx / magnitude) * display_length
            end.y = robot_pose.position.y + (fy / magnitude) * display_length
            end.z = 0.1

            marker.points = [start, end]
            marker.scale.x = 0.02   # shaft diameter — was 0.05, much thinner now
            marker.scale.y = 0.05   # head diameter — was 0.1
            marker.scale.z = 0.05   # head length  — was 0.1
            marker.color.r = r
            marker.color.g = g
            marker.color.b = b
            marker.color.a = 0.8
            marker.lifetime.sec = 0
            marker.lifetime.nanosec = 100_000_000

            marker_array.markers.append(marker)

        # Repulsive range ring — make it thinner and less visually dominant
        range_marker = Marker()
        range_marker.header.frame_id = 'map'
        range_marker.header.stamp = now
        range_marker.ns = 'repulsive_range'
        range_marker.id = 3
        range_marker.type = Marker.CYLINDER
        range_marker.action = Marker.ADD
        range_marker.pose.position.x = robot_pose.position.x
        range_marker.pose.position.y = robot_pose.position.y
        range_marker.pose.position.z = 0.0
        range_marker.pose.orientation.w = 1.0
        range_marker.scale.x = self.repulsive_range * 2
        range_marker.scale.y = self.repulsive_range * 2
        range_marker.scale.z = 0.005   # was 0.01 — flatter disc
        range_marker.color.r = 1.0
        range_marker.color.g = 0.5
        range_marker.color.b = 0.0
        range_marker.color.a = 0.1    # was 0.15 — more transparent
        range_marker.lifetime.sec = 0
        range_marker.lifetime.nanosec = 100_000_000

        marker_array.markers.append(range_marker)
        self.marker_pub.publish(marker_array)

def main(args=None):
    rclpy.init(args=args)
    node = PotentialFieldPlanner()
    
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

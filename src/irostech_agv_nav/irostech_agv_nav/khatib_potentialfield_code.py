#!/usr/bin/env python3
"""
Khatib Potential Field Local Planner
This node implements the classical artificial potential field method:
- attractive force toward the goal
- repulsive force away from obstacles
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool
from tf2_ros import (TransformListener, Buffer,
                     LookupException, ConnectivityException,
                     ExtrapolationException)
from rclpy.qos import QoSProfile
from rclpy.duration import Duration
from math import sqrt, atan2, cos, sin, pi
 
 
class KhatibPotentialFieldPlanner(Node):
 
    def __init__(self):
        super().__init__('potential_field_planner')
 
        qos = QoSProfile(depth=300)
 
        # ── Parameter sesuai notasi Khatib 1986 ──────────────
        
        self.declare_parameter('zeta',           1.0)   
        self.declare_parameter('eta',            0.3)   
        self.declare_parameter('rho_o',          0.35) 
        self.declare_parameter('goal_threshold', 0.2)   
        self.declare_parameter('max_linear_vel', 0.22)  # batas linear (m/s)
        self.declare_parameter('max_angular_vel',1.0)   # batas angular (rad/s)
        self.declare_parameter('lookahead_distance', 0.4)
        self.declare_parameter('min_lookahead_distance', 0.15)
        self.declare_parameter('final_approach_distance', 0.75)
        self.declare_parameter('force_smooth_alpha', 0.10)
        self.declare_parameter('force_deadband', 0.01)
        self.declare_parameter('min_target_step', 0.10)
 
        self.zeta            = self.get_parameter('zeta').value
        self.eta             = self.get_parameter('eta').value
        self.rho_o           = self.get_parameter('rho_o').value
        self.goal_threshold  = self.get_parameter('goal_threshold').value
        self.max_linear_vel  = self.get_parameter('max_linear_vel').value
        self.max_angular_vel = self.get_parameter('max_angular_vel').value
        self.lookahead_distance = self.get_parameter('lookahead_distance').value
        self.min_lookahead_distance = self.get_parameter('min_lookahead_distance').value
        self.final_approach_distance = self.get_parameter('final_approach_distance').value
        self.force_smooth_alpha = self.get_parameter('force_smooth_alpha').value
        self.force_deadband = self.get_parameter('force_deadband').value
        self.min_target_step = self.get_parameter('min_target_step').value
 
        # ── Subscribers ───────────────────────────────────────
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos)
        self.global_path_sub = self.create_subscription(
            Path, '/global_path', self.global_path_callback, qos)
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, qos)
 
        # ── Publishers ────────────────────────────────────────
        self.local_path_pub  = self.create_publisher(Path, '/local_path', 1)
        self.target_pose_pub = self.create_publisher(PoseStamped, '/target_pose', 10)
        self.obstacle_pub    = self.create_publisher(Bool, '/obstacle_detected', 1)
        self.navigation_stop_pub = self.create_publisher(Bool, '/navigation_stop', 1)
 
        # ── TF ────────────────────────────────────────────────
        self.tf_buffer   = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
 
        # ── State ─────────────────────────────────────────────
        self.current_scan        = None
        self.global_path         = None
        self.current_pose        = None
        self.target_waypoint_idx = 0
        self.smooth_fx = 0.0
        self.smooth_fy = 0.0
 
        self.timer = self.create_timer(0.05, self.control_loop)  # 20 Hz
 
        self.get_logger().info(
            f'Khatib APF (1986) initialized | '
            f'ζ={self.zeta} η={self.eta} ρo={self.rho_o}m'
        )
 
    # ─────────────────────────────────────────────────────────
    #  Callbacks
    # ─────────────────────────────────────────────────────────
 
    def scan_callback(self, msg):
        self.current_scan = msg
 
    def global_path_callback(self, msg):
        self.global_path         = msg
        self.target_waypoint_idx = 0
        self.navigation_stop_pub.publish(Bool(data=len(msg.poses) == 0))

        self.get_logger().info(
            f'Global path received: {len(msg.poses)} waypoints')
 
    def odom_callback(self, msg):
        self.current_pose = msg.pose.pose
 
    # ─────────────────────────────────────────────────────────
    #  Helper
    # ─────────────────────────────────────────────────────────
 
    def quaternion_to_yaw(self, orientation):
        """Konversi quaternion → yaw (rad)."""
        x, y, z, w = (orientation.x, orientation.y,
                      orientation.z, orientation.w)
        return atan2(2.0 * (w*z + x*y),
                     1.0 - 2.0 * (y*y + z*z))
 
    def get_robot_pose(self):
        """Ambil pose robot dari TF, fallback ke odom."""
        try:
            tf = self.tf_buffer.lookup_transform(
                'map', 'base_footprint',
                rclpy.time.Time(),
                timeout=Duration(seconds=1.0)
            )
            pose = PoseStamped()
            pose.pose.position.x  = tf.transform.translation.x
            pose.pose.position.y  = tf.transform.translation.y
            pose.pose.position.z  = tf.transform.translation.z
            pose.pose.orientation = tf.transform.rotation
            return pose.pose
        except (LookupException, ConnectivityException,
                ExtrapolationException):
            return self.current_pose
 
    def get_target_waypoint(self, robot_pose):
        """
        Pilih waypoint target dari global path dengan lookahead.
        Advance index ketika robot sudah cukup dekat ke waypoint saat ini.
        """
        poses = self.global_path.poses
        n     = len(poses)
 
        # Advance jika sudah dekat waypoint saat ini
        while self.target_waypoint_idx < n - 1:
            wp = poses[self.target_waypoint_idx]
            dx = wp.pose.position.x - robot_pose.position.x
            dy = wp.pose.position.y - robot_pose.position.y
            if sqrt(dx*dx + dy*dy) < self.goal_threshold:
                self.target_waypoint_idx += 1
            else:
                break
 
        # Match PF reference: reduce lookahead during final approach.
        lookahead_idx  = self.target_waypoint_idx
        cumulative     = 0.0
        final_goal = poses[-1]
        distance_to_goal = sqrt(
            (robot_pose.position.x - final_goal.pose.position.x)**2 +
            (robot_pose.position.y - final_goal.pose.position.y)**2
        )
        lookahead_distance = self.get_adaptive_lookahead(distance_to_goal)
 
        for i in range(self.target_waypoint_idx, n - 1):
            cur = poses[i]
            nxt = poses[i + 1]
            seg = sqrt(
                (nxt.pose.position.x - cur.pose.position.x)**2 +
                (nxt.pose.position.y - cur.pose.position.y)**2
            )
            cumulative += seg
            if cumulative >= lookahead_distance:
                lookahead_idx = i + 1
                break
 
        return poses[lookahead_idx]

    def get_adaptive_lookahead(self, distance_to_goal):
        if self.final_approach_distance <= 0.0:
            return self.lookahead_distance
        ratio = min(1.0, distance_to_goal / self.final_approach_distance)
        return self.min_lookahead_distance + (
            self.lookahead_distance - self.min_lookahead_distance
        ) * ratio

    def smooth_force(self, fx, fy):
        alpha = self.force_smooth_alpha
        self.smooth_fx = alpha * fx + (1.0 - alpha) * self.smooth_fx
        self.smooth_fy = alpha * fy + (1.0 - alpha) * self.smooth_fy
        return self.smooth_fx, self.smooth_fy
 
    # ─────────────────────────────────────────────────────────
    #  Khatib Attractive Force  [Eq. 5 — FA = ζ(qg - q)]
    # ─────────────────────────────────────────────────────────
 
    def attractive_force(self, robot_pose, goal_pose):
        """
        FA = ζ · (qg - q)
 
        Ini translasi langsung dari gradient potensial attractive:
          UA = -½ζ·ρ(q,qg)²
          FA = -∇UA = ζ(qg - q)
        """
        dx = goal_pose.pose.position.x - robot_pose.position.x
        dy = goal_pose.pose.position.y - robot_pose.position.y
 
        fa_x = self.zeta * dx
        fa_y = self.zeta * dy
 
        return fa_x, fa_y
 
    # ─────────────────────────────────────────────────────────
    #  Khatib Repulsive Force  [Eq. 5 — FR = η(1/ρ-1/ρo)·(1/ρ²)·∂ρ/∂q]
    # ─────────────────────────────────────────────────────────
 
    def repulsive_force(self, robot_pose):
        """
        Untuk setiap obstacle i dalam jarak ρo:
 
          FR_i = η · (1/ρi - 1/ρo) · (1/ρi²) · ∂ρ/∂q
 
        di mana:
          ∂ρ/∂q = (q - qo) / ρ        [Eq. 4]
 
        Sehingga:
          FR_i = η · (1/ρi - 1/ρo) · (1/ρi²) · (q - qo)/ρi
               = η · (1/ρi - 1/ρo) · (q - qo) / ρi³
 
        Total: FR = Σ FR_i  untuk semua i dengan ρi < ρo
        """
        if self.current_scan is None:
            return 0.0, 0.0
 
        robot_yaw = self.quaternion_to_yaw(robot_pose.orientation)
        scan      = self.current_scan
 
        fr_x_total    = 0.0
        fr_y_total    = 0.0
        obs_detected  = False
 
        # Iterasi setiap ray laser — murni Khatib, tanpa clustering
        for i, rho_i in enumerate(scan.ranges):
 
            # Skip ray invalid atau di luar influence zone
            if rho_i < scan.range_min or rho_i > scan.range_max:
                continue
            if rho_i >= self.rho_o:
                continue
 
            obs_detected = True
 
            # Posisi obstacle dalam frame global
            angle_i      = scan.angle_min + i * scan.angle_increment
            global_angle = robot_yaw + angle_i
            obs_x = robot_pose.position.x + rho_i * cos(global_angle)
            obs_y = robot_pose.position.y + rho_i * sin(global_angle)
 
            # Vektor (q - qo)  →  arah dari obstacle ke robot
            dx_obs = robot_pose.position.x - obs_x
            dy_obs = robot_pose.position.y - obs_y
 
            # ρi sudah diketahui dari scan (jarak robot ke obstacle)
            # FR_i = η · (1/ρi - 1/ρo) · (q - qo) / ρi³
            coeff   = self.eta * (1.0/rho_i - 1.0/self.rho_o) / (rho_i**2)
            fr_x_total += coeff * dx_obs / rho_i
            fr_y_total += coeff * dy_obs / rho_i
 
        self.obstacle_pub.publish(Bool(data=obs_detected))
        return fr_x_total, fr_y_total
 
    # ─────────────────────────────────────────────────────────
    #  Control Loop
    # ─────────────────────────────────────────────────────────
 
    def control_loop(self):
        # Tunggu semua data tersedia
        if (self.current_scan is None or
                self.global_path is None or
                self.current_pose is None):
            return
 
        if len(self.global_path.poses) == 0:
            return
 
        robot_pose = self.get_robot_pose()
        if robot_pose is None:
            return
 
        # ── Cek goal akhir ────────────────────────────────────
        final_goal = self.global_path.poses[-1]
        dist_final = sqrt(
            (robot_pose.position.x - final_goal.pose.position.x)**2 +
            (robot_pose.position.y - final_goal.pose.position.y)**2
        )
        if dist_final < self.goal_threshold:
            self.get_logger().info(
                'Goal reached!', throttle_duration_sec=2.0)
            
            stop_msg = Bool()
            stop_msg.data = True
            self.navigation_stop_pub.publish(stop_msg)

            self.global_path = None
            return
 
        # ── Pilih waypoint target ─────────────────────────────
        target_wp = self.get_target_waypoint(robot_pose)
        path_yaw = atan2(
            target_wp.pose.position.y - robot_pose.position.y,
            target_wp.pose.position.x - robot_pose.position.x
        )
 
        # ── Hitung total force  F = FA + Σ FR_i  [Eq. 6] ─────
        fa_x, fa_y = self.attractive_force(robot_pose, target_wp)
        fr_x, fr_y = self.repulsive_force(robot_pose)
 
        fx = fa_x + fr_x   # F = FA + FR  [Eq. 6]
        fy = fa_y + fr_y

        if sqrt(fr_x * fr_x + fr_y * fr_y) < 0.01:
            self.smooth_fx = 0.0
            self.smooth_fy = 0.0
        fx, fy = self.smooth_force(fx, fy)
 
        # ── Hitung target pose dari resultant force ───────────
        magnitude = sqrt(fx*fx + fy*fy)
        # ── Buat dan publish target_pose ──────────────────────
        target_pose = PoseStamped()
        target_pose.header.frame_id = 'map'
        target_pose.header.stamp    = self.get_clock().now().to_msg()

        if magnitude < self.force_deadband:
            # Force resultan terlalu kecil; tetap kirim waypoint sebagai fallback.
            target_pose.pose = target_wp.pose
        else:
            desired_yaw = atan2(fy, fx)
            angle_diff = atan2(
                sin(desired_yaw - path_yaw),
                cos(desired_yaw - path_yaw)
            )
            max_path_deviation = pi / 3.0
            if abs(angle_diff) > max_path_deviation:
                desired_yaw = path_yaw + max_path_deviation * (
                    1.0 if angle_diff > 0.0 else -1.0
                )
                fx = cos(desired_yaw) * magnitude
                fy = sin(desired_yaw) * magnitude

            # Pertahankan arah gaya, tetapi hindari target terlalu dekat
            # sehingga PID langsung menganggap target telah tercapai.
            distance_to_goal = sqrt(
                (robot_pose.position.x - final_goal.pose.position.x)**2 +
                (robot_pose.position.y - final_goal.pose.position.y)**2
            )
            step = min(
                0.5,
                max(magnitude, self.min_target_step),
                distance_to_goal
            )
            target_pose.pose.position.x = (
                robot_pose.position.x + (fx / magnitude) * step
            )
            target_pose.pose.position.y = (
                robot_pose.position.y + (fy / magnitude) * step
            )
            target_pose.pose.position.z = 0.0

            target_yaw = atan2(fy, fx)
            target_pose.pose.orientation.z = sin(target_yaw / 2.0)
            target_pose.pose.orientation.w = cos(target_yaw / 2.0)
 
        self.target_pose_pub.publish(target_pose)
 
        # ── Buat dan publish local_path ───────────────────────
        local_path = Path()
        local_path.header.frame_id = 'map'
        local_path.header.stamp    = self.get_clock().now().to_msg()
 
        start_pose = PoseStamped()
        start_pose.header = local_path.header
        start_pose.pose   = robot_pose
        local_path.poses.append(start_pose)
        local_path.poses.append(target_pose)
 
        self.local_path_pub.publish(local_path)
 
        self.get_logger().info(
            f'dist_goal={dist_final:.3f}m | '
            f'|FA|={sqrt(fa_x**2+fa_y**2):.3f} '
            f'|FR|={sqrt(fr_x**2+fr_y**2):.3f} '
            f'|F|={magnitude:.3f}',
            throttle_duration_sec=1.0
        )
 
 
def main(args=None):
    rclpy.init(args=args)
    node = KhatibPotentialFieldPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass
 
 
if __name__ == '__main__':
    main()
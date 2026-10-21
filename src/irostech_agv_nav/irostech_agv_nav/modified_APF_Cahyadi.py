#!/usr/bin/env python3
"""
Potential Field Local Planner - Modified APF
Berdasarkan: Cahyadi & Wahyudie (2025)
"A Guaranteed Global Minimum Mobile Robots Navigation Based on Khatib's Potential Function"
IEEE Access, DOI: 10.1109/ACCESS.2025.3609816

Perbedaan utama dari Khatib klasik:
  - Fungsi potensial repulsif dikalikan (q - qg)^2
  - Hal ini menjamin goal sebagai SATU-SATUNYA global minimum
  - Menghilangkan local minima dan GNRON (Goal Non-Reachable with Obstacles Nearby)
  - Tersedia dua mode: STATIC (gain tetap) dan DYNAMIC (gain adaptif)

Persamaan utama (Eq. 26 paper):
  U = -½ζa(q-qg)² + ½ Σ ζbi(1/ρi - 1/ρoi)²(q-qg)²

Gradient (force) yang dihasilkan (Eq. 29, 31):
  ∇UA  = -ζa(q - qg)                              [attractive]
  ∇UBi =  ζbi [ Di·∇Di·(q-qg)² + Di²·(q-qg) ]   [composite repulsive]
  di mana Di = (1/ρi - 1/ρoi)

Subscribes: /scan, /global_path, /odom, /tf
Publishes:  /local_path, /target_pose, /obstacle_detected, /pf_visualization
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped, Point
from std_msgs.msg import Bool
from tf2_ros import TransformListener, Buffer, LookupException, ConnectivityException, ExtrapolationException
import numpy as np
from math import sqrt, atan2, cos, sin, pi
from rclpy.qos import QoSProfile
from rclpy.duration import Duration
from visualization_msgs.msg import Marker, MarkerArray


class PotentialFieldPlanner(Node):

    # ─────────────────────────────────────────────────────────────
    #  Mode kontrol: 'static'  → gain tetap (Algorithm 1 paper)
    #                'dynamic' → gain adaptif (Eq. 57-58 paper)
    # ─────────────────────────────────────────────────────────────
    CONTROL_MODE = 'static'   # ganti ke 'dynamic' untuk mode adaptif

    def __init__(self):
        super().__init__('potential_field_planner')

        qos = QoSProfile(depth=300)

        # ── Parameter navigasi ──────────────────────────────────
        self.declare_parameter('repulsive_range', 0.35)       # ρo — influence radius obstacle (m)
        self.declare_parameter('goal_threshold', 0.2)         # jarak dianggap sampai goal (m)
        self.declare_parameter('max_linear_vel', 0.22)        # TurtleBot3 Burger max (m/s)
        self.declare_parameter('max_angular_vel', 1.0)        # rad/s
        self.declare_parameter('lookahead_distance', 0.4)     # m
        self.declare_parameter('min_lookahead_distance', 0.15)
        self.declare_parameter('final_approach_distance', 0.75)
        self.declare_parameter('force_smooth_alpha', 0.15)    # EMA smoothing (lebih rendah = lebih smooth)
        self.declare_parameter('force_deadband', 0.05)        # abaikan force sangat kecil

        # ── Parameter APF Cahyadi 2025 (Static mode) ────────────
        # ζa: attractive gain — harus cukup besar untuk dominasi repulsif
        # Panduan: ζa > ζbi * (1/ρ - 1/ρo)² / ρ⁴  (Theorem 1, Eq. 39)
        self.declare_parameter('zeta_a', 1.5)                 # ζa attractive gain

        # ζb_base: baseline repulsive gain per obstacle
        # Panduan: ζbi = ζa*ρo⁴ / 4n  (worst-case bound, Eq. 41)
        # Untuk ζa=1.5, ρo=0.35, n≈10 ray cluster → ζb ≈ 1.5*(0.35⁴)/(4*10) ≈ 0.0007
        # Dinaikkan sedikit untuk respons nyata: 0.05
        self.declare_parameter('zeta_b_base', 0.05)           # ζb baseline per obstacle

        # kd: damping gain untuk stabilitas (Eq. 52)
        # Panduan optimal: kd = 2*sqrt(m*ζa), robot mass ~1kg → kd ≈ 2*sqrt(1.5) ≈ 2.45
        self.declare_parameter('kd_damping', 2.5)             # kd damping coefficient

        # ── Parameter APF Dynamic mode (Eq. 57-58 paper) ────────
        # η: learning rate — seberapa cepat gain beradaptasi
        self.declare_parameter('eta_a', 0.3)                  # ηa attractive adaptation rate (0,1]
        self.declare_parameter('eta_b', 0.05)                 # ηb repulsive adaptation rate (~0.2*ηa)
        self.declare_parameter('eta_d', 0.3)                  # ηd damping adaptation rate

        # Numerik safety
        self.declare_parameter('epsilon', 1e-6)               # ε untuk cegah divide-by-zero

        # Baca semua parameter
        self.repulsive_range    = self.get_parameter('repulsive_range').value
        self.goal_threshold     = self.get_parameter('goal_threshold').value
        self.max_linear_vel     = self.get_parameter('max_linear_vel').value
        self.max_angular_vel    = self.get_parameter('max_angular_vel').value
        self.lookahead_distance = self.get_parameter('lookahead_distance').value
        self.min_lookahead_distance = self.get_parameter('min_lookahead_distance').value
        self.final_approach_distance = self.get_parameter('final_approach_distance').value
        self.force_smooth_alpha = self.get_parameter('force_smooth_alpha').value
        self.force_deadband     = self.get_parameter('force_deadband').value

        self.zeta_a      = self.get_parameter('zeta_a').value
        self.zeta_b_base = self.get_parameter('zeta_b_base').value
        self.kd_damping  = self.get_parameter('kd_damping').value

        self.eta_a   = self.get_parameter('eta_a').value
        self.eta_b   = self.get_parameter('eta_b').value
        self.eta_d   = self.get_parameter('eta_d').value
        self.epsilon = self.get_parameter('epsilon').value

        # ── State adaptif (Dynamic mode) ────────────────────────
        # Initial value sesuai anjuran paper: nilai positif arbitrer
        self.zeta_a_dyn  = self.zeta_a       # akan beradaptasi
        self.zeta_b_dyn  = self.zeta_b_base  # akan beradaptasi per-obstacle
        self.kd_dyn      = self.kd_damping   # akan beradaptasi

        # ── Subscribers ─────────────────────────────────────────
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos)
        self.global_path_sub = self.create_subscription(
            Path, '/global_path', self.global_path_callback, qos)
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, qos)

        # ── Publishers ───────────────────────────────────────────
        self.local_path_pub  = self.create_publisher(Path, '/local_path', 1)
        self.target_pose_pub = self.create_publisher(PoseStamped, '/target_pose', 10)
        self.obstacle_pub    = self.create_publisher(Bool, '/obstacle_detected', 1)
        self.navigation_stop_pub = self.create_publisher(Bool, '/navigation_stop', 1)
        self.marker_pub      = self.create_publisher(MarkerArray, '/pf_visualization', 10)

        # ── TF ───────────────────────────────────────────────────
        self.tf_buffer   = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ── State variabel ───────────────────────────────────────
        self.current_scan      = None
        self.global_path       = None
        self.current_pose      = None
        self.current_velocity  = None
        self.target_waypoint_idx = 0

        # EMA smoothing untuk force resultant
        self.smooth_fx = 0.0
        self.smooth_fy = 0.0

        # Velocity robot (untuk damping term kd*q̇)
        self.robot_vx = 0.0
        self.robot_vy = 0.0

        # Stuck detection
        self.position_history = []
        self.stuck_threshold  = 0.25
        self.stuck_count      = 0

        # Timer kontrol 20Hz
        self.timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info(
            f'PF Planner [Cahyadi 2025] initialized | mode={self.CONTROL_MODE} | '
            f'ζa={self.zeta_a} ζb={self.zeta_b_base} kd={self.kd_damping} '
            f'ρo={self.repulsive_range}m'
        )

    # ─────────────────────────────────────────────────────────────
    #  Callbacks
    # ─────────────────────────────────────────────────────────────

    def scan_callback(self, msg):
        self.current_scan = msg

    def global_path_callback(self, msg):
        self.global_path = msg
        self.target_waypoint_idx = 0
        self.navigation_stop_pub.publish(Bool(data=len(msg.poses) == 0))
        self.get_logger().info(f'Global path received: {len(msg.poses)} waypoints')

    def odom_callback(self, msg):
        self.current_pose     = msg.pose.pose
        self.current_velocity = msg.twist.twist

        # Simpan velocity linear dalam frame global (approx dari yaw)
        yaw = self.quaternion_to_yaw(msg.pose.pose.orientation)
        vlin = msg.twist.twist.linear.x
        self.robot_vx = vlin * cos(yaw)
        self.robot_vy = vlin * sin(yaw)

        # History posisi untuk stuck detection
        current_time = self.get_clock().now()
        self.position_history.append({
            'time': current_time,
            'x': msg.pose.pose.position.x,
            'y': msg.pose.pose.position.y
        })
        cutoff = current_time - rclpy.duration.Duration(seconds=5)
        self.position_history = [p for p in self.position_history if p['time'] > cutoff]

    # ─────────────────────────────────────────────────────────────
    #  Helper: konversi quaternion → yaw
    # ─────────────────────────────────────────────────────────────

    def quaternion_to_yaw(self, orientation):
        x, y, z, w = orientation.x, orientation.y, orientation.z, orientation.w
        siny = 2.0 * (w * z + x * y)
        cosy = 1.0 - 2.0 * (y * y + z * z)
        return atan2(siny, cosy)

    # ─────────────────────────────────────────────────────────────
    #  Helper: pose robot dari TF / odom fallback
    # ─────────────────────────────────────────────────────────────

    def get_robot_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                'map', 'base_footprint',
                rclpy.time.Time(),
                timeout=Duration(seconds=1.0)
            )
            pose = PoseStamped()
            pose.pose.position.x    = tf.transform.translation.x
            pose.pose.position.y    = tf.transform.translation.y
            pose.pose.position.z    = tf.transform.translation.z
            pose.pose.orientation   = tf.transform.rotation
            return pose.pose
        except (LookupException, ConnectivityException, ExtrapolationException):
            return self.current_pose

    # ─────────────────────────────────────────────────────────────
    #  Waypoint lookahead
    # ─────────────────────────────────────────────────────────────

    def get_current_target_waypoint(self):
        if self.global_path is None or len(self.global_path.poses) == 0:
            return None
        robot_pose = self.get_robot_pose()
        if robot_pose is None:
            return None

        min_dist    = float('inf')
        closest_idx = self.target_waypoint_idx

        for i in range(self.target_waypoint_idx, len(self.global_path.poses)):
            wp   = self.global_path.poses[i]
            dist = sqrt((robot_pose.position.x - wp.pose.position.x)**2 +
                        (robot_pose.position.y - wp.pose.position.y)**2)
            if dist < min_dist:
                min_dist    = dist
                closest_idx = i
            if dist < self.goal_threshold and i == self.target_waypoint_idx:
                self.target_waypoint_idx = min(i + 1, len(self.global_path.poses) - 1)

        # Lookahead
        lookahead_idx      = closest_idx
        cumulative_distance = 0.0
        final_goal = self.global_path.poses[-1]
        distance_to_goal = sqrt(
            (robot_pose.position.x - final_goal.pose.position.x)**2 +
            (robot_pose.position.y - final_goal.pose.position.y)**2
        )
        lookahead_distance = self.get_adaptive_lookahead(distance_to_goal)

        for i in range(closest_idx, len(self.global_path.poses) - 1):
            cur  = self.global_path.poses[i]
            nxt  = self.global_path.poses[i + 1]
            seg  = sqrt((nxt.pose.position.x - cur.pose.position.x)**2 +
                        (nxt.pose.position.y - cur.pose.position.y)**2)
            cumulative_distance += seg
            if cumulative_distance >= lookahead_distance:
                lookahead_idx = i + 1
                break

        return self.global_path.poses[lookahead_idx]

    def get_adaptive_lookahead(self, distance_to_goal):
        if self.final_approach_distance <= 0.0:
            return self.lookahead_distance
        ratio = min(1.0, distance_to_goal / self.final_approach_distance)
        return self.min_lookahead_distance + (
            self.lookahead_distance - self.min_lookahead_distance
        ) * ratio

    # ─────────────────────────────────────────────────────────────
    #  CORE: Perhitungan force berdasarkan Cahyadi 2025
    # ─────────────────────────────────────────────────────────────

    def calculate_modified_apf_force(self, robot_pose, target_waypoint):
        """
        Implementasi Eq. 26-31 Cahyadi & Wahyudie (2025).

        Potential function:
          U = -½ζa·‖q-qg‖² + ½Σ ζbi·Di²·‖q-qg‖²

        Gradient (force = -∇U):
          FA  =  ζa·(qg - q)                              [attractive]
          FBi = -ζbi·[ 2Di·∇Di·‖q-qg‖² + Di²·(q-qg) ]   [composite]
              di mana Di = (1/ρi - 1/ρoi)
                      ∇Di = -(q-qoi)/ρi³                  [Eq. 30]

        Perbedaan kritis vs Khatib:
          Khatib:   FR ∝ (1/ρ-1/ρo)/ρ²           — bisa trap di local minima
          Paper:    FB ∝ Di²·(q-qg) + 2Di·∇Di·‖q-qg‖² — force → 0 saat q→qg
        """
        if self.current_scan is None:
            return 0.0, 0.0, 0.0, 0.0

        # Posisi robot & goal
        qx = robot_pose.position.x
        qy = robot_pose.position.y
        gx = target_waypoint.pose.position.x
        gy = target_waypoint.pose.position.y

        # Vektor (q - qg) dan ‖q - qg‖²
        dqx    = qx - gx
        dqy    = qy - gy
        dist_qg_sq = dqx**2 + dqy**2   # ‖q - qg‖²
        dist_qg    = sqrt(dist_qg_sq)

        # ── Attractive force: FA = ζa·(qg - q) ─────────────────
        # Dinormalisasi agar magnitude tidak tergantung jarak (unit attractive)
        if dist_qg > 0.01:
            fa_x = self.zeta_a * (-dqx) / dist_qg
            fa_y = self.zeta_a * (-dqy) / dist_qg
        else:
            fa_x = fa_y = 0.0

        # ── Composite repulsive force: FBi (Eq. 29-31) ──────────
        robot_yaw = self.quaternion_to_yaw(robot_pose.orientation)

        # Gunakan gain yang sesuai mode
        zeta_a_use = self.zeta_a_dyn if self.CONTROL_MODE == 'dynamic' else self.zeta_a
        zeta_b_use = self.zeta_b_dyn if self.CONTROL_MODE == 'dynamic' else self.zeta_b_base

        fb_x_total = 0.0
        fb_y_total = 0.0
        obstacle_detected = False
        scan = self.current_scan

        # Process every valid laser ray, matching the other APF implementations.
        for i, rho_i in enumerate(scan.ranges):
            if (rho_i < scan.range_min or
                    rho_i > scan.range_max or
                    rho_i >= self.repulsive_range):
                continue

            obstacle_detected = True

            # Posisi obstacle dalam frame global
            angle_i      = scan.angle_min + i * scan.angle_increment
            global_angle = robot_yaw + angle_i
            obs_x = qx + rho_i * cos(global_angle)
            obs_y = qy + rho_i * sin(global_angle)

            # Vektor (q - qoi)
            dx_obs = qx - obs_x
            dy_obs = qy - obs_y

            # Di = (1/ρi - 1/ρoi)  [Eq. sebelum Eq. 28]
            D_i = (1.0 / (rho_i + self.epsilon)) - (1.0 / self.repulsive_range)

            # ∇Di = -(q - qoi) / ρi³  [Eq. 30]
            rho_i_cubed  = (rho_i + self.epsilon) ** 3
            grad_Di_x    = -dx_obs / rho_i_cubed
            grad_Di_y    = -dy_obs / rho_i_cubed

            # ∇UBi = ζbi [ Di·∇Di·‖q-qg‖² + Di²·(q-qg) ]  [Eq. 31]
            # Force = -∇UBi (negatif gradient)
            term1_x = D_i * grad_Di_x * dist_qg_sq
            term1_y = D_i * grad_Di_y * dist_qg_sq
            term2_x = (D_i**2) * dqx
            term2_y = (D_i**2) * dqy

            fb_x_total += -zeta_b_use * (term1_x + term2_x)
            fb_y_total += -zeta_b_use * (term1_y + term2_y)


        if obstacle_detected:
            fb_mag = sqrt(fb_x_total**2 + fb_y_total**2)

            floor_fx = 0.0
            floor_fy = 0.0

            scan = self.current_scan
            robot_yaw = self.quaternion_to_yaw(robot_pose.orientation)
            min_rho = self.repulsive_range
            min_idx = 0

            for j, r in enumerate(scan.ranges):
                if scan.range_min <= r <= scan.range_max and r < min_rho:
                    min_rho = r
                    min_idx = j

                if min_rho < self.repulsive_range:
                    angle_j         = scan.angle_min + min_idx * scan.angle_increment
                    global_angle    = robot_yaw + angle_j
                    obs_x  = qx + min_rho * cos(global_angle)
                    obs_y  = qy + min_rho * sin(global_angle)
                    dx_obs = qx - obs_x
                    dy_obs = qy - obs_y

                    # Floor berbasis Khatib — tidak bergantung (q-qg)
                    ETA_FLOOR = 0.08
                    coeff     = ETA_FLOOR * (
                        1.0/min_rho - 1.0/self.repulsive_range
                    ) / (min_rho**2)
                    floor_fx  = coeff * dx_obs / min_rho
                    floor_fy  = coeff * dy_obs / min_rho
                    floor_mag = sqrt(floor_fx**2 + floor_fy**2)

                    # Pakai floor jika lebih besar dari Cahyadi result
                    if floor_mag > fb_mag:
                        fb_x_total = floor_fx
                        fb_y_total = floor_fy

        # ── Clamp repulsive agar tidak mengalahkan attractive ────
        # Berdasarkan Corollary 1.1: λmin(H) ≥ ζa(1 - n/4ρo⁴) > 0
        # Praktisnya: batasi |FB| ≤ 2.5 * |FA|
        fb_mag = sqrt(fb_x_total**2 + fb_y_total**2)
        fa_mag = sqrt(fa_x**2 + fa_y**2)
        max_fb = fa_mag * 2.5
        if fb_mag > max_fb and fb_mag > 1e-6:
            fb_x_total = fb_x_total / fb_mag * max_fb
            fb_y_total = fb_y_total / fb_mag * max_fb

        # ── Damping term: -kd·q̇  (Eq. 52) ──────────────────────
        kd_use   = self.kd_dyn if self.CONTROL_MODE == 'dynamic' else self.kd_damping
        fd_x     = -kd_use * self.robot_vx
        fd_y     = -kd_use * self.robot_vy

        # ── Update parameter adaptif jika mode dynamic ───────────
        if self.CONTROL_MODE == 'dynamic':
            self._update_adaptive_gains(dist_qg_sq, rho_i if obstacle_detected else self.repulsive_range)

        # Publish obstacle status
        self.obstacle_pub.publish(Bool(data=obstacle_detected))

        return fa_x, fa_y, fb_x_total, fb_y_total

    def _update_adaptive_gains(self, dist_qg_sq, min_rho):
        """
        Update gain adaptif berdasarkan Eq. 58 paper:
          ζ̇a  = ηa  ( ‖q-qg‖² - ζa  )
          ζ̇bi = ηbi ( Di²·‖q-qg‖² - ζbi )
          k̇d  = ηd  ( ‖v‖² - kd )

        Implementasi diskret (Euler forward, dt=0.05s):
          ζa(t+1)  = ζa(t)  + ηa·dt·(‖q-qg‖² - ζa)
        """
        dt = 0.05  # sesuai timer 20Hz

        # Di untuk obstacle terdekat
        D_i = (1.0 / (min_rho + self.epsilon)) - (1.0 / self.repulsive_range)
        D_i = max(0.0, D_i)  # hanya aktif dalam influence zone

        vel_sq = self.robot_vx**2 + self.robot_vy**2

        # Update law (Eq. 58)
        self.zeta_a_dyn += self.eta_a * dt * (dist_qg_sq - self.zeta_a_dyn)
        self.zeta_b_dyn += self.eta_b * dt * ((D_i**2) * dist_qg_sq - self.zeta_b_dyn)
        self.kd_dyn     += self.eta_d * dt * (vel_sq - self.kd_dyn)

        # Pastikan semua gain tetap positif (syarat Theorem 4)
        self.zeta_a_dyn = max(0.1, self.zeta_a_dyn)
        self.zeta_b_dyn = max(0.001, self.zeta_b_dyn)
        self.kd_dyn     = max(0.1, self.kd_dyn)

    # ─────────────────────────────────────────────────────────────
    #  EMA Smoothing
    # ─────────────────────────────────────────────────────────────

    def smooth_force(self, fx, fy):
        """Exponential Moving Average untuk kurangi jerkiness."""
        alpha = self.force_smooth_alpha
        self.smooth_fx = alpha * fx + (1.0 - alpha) * self.smooth_fx
        self.smooth_fy = alpha * fy + (1.0 - alpha) * self.smooth_fy
        return self.smooth_fx, self.smooth_fy

    # ─────────────────────────────────────────────────────────────
    #  Stuck detection
    # ─────────────────────────────────────────────────────────────

    def check_oscillation(self):
        if len(self.position_history) < 20:
            return False

        # Jangan deteksi stuck jika dekat goal
        if self.global_path and len(self.global_path.poses) > 0:
            rp = self.get_robot_pose()
            if rp:
                fg   = self.global_path.poses[-1]
                dist = sqrt((rp.position.x - fg.pose.position.x)**2 +
                            (rp.position.y - fg.pose.position.y)**2)
                if dist < self.goal_threshold * 2:
                    return False

        recent = self.position_history[-40:]
        if len(recent) < 2:
            return False

        total = sum(
            sqrt((recent[i]['x'] - recent[i-1]['x'])**2 +
                 (recent[i]['y'] - recent[i-1]['y'])**2)
            for i in range(1, len(recent))
        )

        if total < self.stuck_threshold:
            self.stuck_count += 1
        else:
            self.stuck_count = max(0, self.stuck_count - 2)

        return self.stuck_count > 10

    # ─────────────────────────────────────────────────────────────
    #  Hitung target pose menggunakan Modified APF
    # ─────────────────────────────────────────────────────────────

    def calculate_potential_field_target(self):
        robot_pose = self.get_robot_pose()
        if robot_pose is None:
            return None, None, None, None, None

        target_waypoint = self.get_current_target_waypoint()
        if target_waypoint is None:
            return None, None, None, None, None

        # Hitung force menggunakan Modified APF (Cahyadi 2025)
        fa_x, fa_y, fb_x, fb_y = self.calculate_modified_apf_force(
            robot_pose, target_waypoint
        )

        path_yaw = atan2(
            target_waypoint.pose.position.y - robot_pose.position.y,
            target_waypoint.pose.position.x - robot_pose.position.x
        )

        # Total force
        fx_total = fa_x + fb_x
        fy_total = fa_y + fb_y

        # Recovery jika stuck — boost attractive, kurangi repulsive
        if self.check_oscillation():
            self.get_logger().warn(
                'Robot stuck — applying recovery boost', throttle_duration_sec=2.0)
            fx_total = fa_x * 2.0 + fb_x * 0.2
            fy_total = fa_y * 2.0 + fb_y * 0.2

        if sqrt(fb_x * fb_x + fb_y * fb_y) < 0.01:
            self.smooth_fx = 0.0
            self.smooth_fy = 0.0

        # Smoothing EMA
        fx_smooth, fy_smooth = self.smooth_force(fx_total, fy_total)

        # Deadband — jika force sangat kecil, ikuti waypoint langsung
        force_magnitude = sqrt(fx_smooth**2 + fy_smooth**2)
        if force_magnitude < self.force_deadband:
            return target_waypoint, fa_x, fa_y, fb_x, fb_y

        desired_yaw = atan2(fy_smooth, fx_smooth)
        angle_diff = atan2(
            sin(desired_yaw - path_yaw),
            cos(desired_yaw - path_yaw)
        )
        max_path_deviation = pi / 3.0
        if abs(angle_diff) > max_path_deviation:
            desired_yaw = path_yaw + max_path_deviation * (
                1.0 if angle_diff > 0.0 else -1.0
            )
            fx_smooth = cos(desired_yaw) * force_magnitude
            fy_smooth = sin(desired_yaw) * force_magnitude

        # Hitung target position
        final_goal = self.global_path.poses[-1]
        distance_to_goal = sqrt(
            (robot_pose.position.x - final_goal.pose.position.x)**2 +
            (robot_pose.position.y - final_goal.pose.position.y)**2
        )
        target_distance = min(0.5, force_magnitude, distance_to_goal)
        target_x = robot_pose.position.x + (fx_smooth / force_magnitude) * target_distance
        target_y = robot_pose.position.y + (fy_smooth / force_magnitude) * target_distance

        # Buat target pose
        target_pose = PoseStamped()
        target_pose.header.frame_id = 'map'
        target_pose.header.stamp    = self.get_clock().now().to_msg()
        target_pose.pose.position.x = target_x
        target_pose.pose.position.y = target_y
        target_pose.pose.position.z = 0.0

        target_yaw = atan2(fy_smooth, fx_smooth)
        target_pose.pose.orientation.z = sin(target_yaw / 2.0)
        target_pose.pose.orientation.w = cos(target_yaw / 2.0)

        return target_pose, fa_x, fa_y, fb_x, fb_y

    # ─────────────────────────────────────────────────────────────
    #  Local path
    # ─────────────────────────────────────────────────────────────

    def create_local_path(self, target_pose):
        if target_pose is None:
            return None
        robot_pose = self.get_robot_pose()
        if robot_pose is None:
            return None

        local_path = Path()
        local_path.header.frame_id = 'map'
        local_path.header.stamp    = self.get_clock().now().to_msg()

        cur = PoseStamped()
        cur.header  = local_path.header
        cur.pose    = robot_pose
        local_path.poses.append(cur)
        local_path.poses.append(target_pose)

        return local_path

    # ─────────────────────────────────────────────────────────────
    #  Main control loop
    # ─────────────────────────────────────────────────────────────

    def control_loop(self):
        if self.global_path is None or len(self.global_path.poses) == 0:
            self.get_logger().info(
                'Waiting for a non-empty global path...',
                throttle_duration_sec=3.0
            )
            return

        robot_pose = self.get_robot_pose()
        if robot_pose is None or self.current_pose is None:
            self.get_logger().warn('No pose available', throttle_duration_sec=3.0)
            return

        robot_pose = self.current_pose

        # Cek apakah sudah mencapai goal
        final_goal  = self.global_path.poses[-1]
        dist_to_goal = sqrt(
            (robot_pose.position.x - final_goal.pose.position.x)**2 +
            (robot_pose.position.y - final_goal.pose.position.y)**2
        )

        self.get_logger().info(
            f'Dist to goal: {dist_to_goal:.3f}m | mode={self.CONTROL_MODE}',
            throttle_duration_sec=1.0
        )

        if dist_to_goal < self.goal_threshold:
            self.get_logger().info('Goal reached!')
            self.navigation_stop_pub.publish(Bool(data=True))
            self.global_path = None
            self.stuck_count = 0
            self.position_history.clear()
            # Reset adaptive gains ke nilai awal
            self.zeta_a_dyn = self.zeta_a
            self.zeta_b_dyn = self.zeta_b_base
            self.kd_dyn     = self.kd_damping
            return

        # Hitung target dengan Modified APF
        target_pose, fa_x, fa_y, fb_x, fb_y = self.calculate_potential_field_target()
        if target_pose is None:
            return

        self.target_pose_pub.publish(target_pose)

        local_path = self.create_local_path(target_pose)
        if local_path is not None:
            self.local_path_pub.publish(local_path)

        # Visualisasi
        if fa_x is not None:
            self.publish_force_markers(robot_pose, fa_x, fa_y, fb_x, fb_y,
                                       fa_x + fb_x, fa_y + fb_y)

    # ─────────────────────────────────────────────────────────────
    #  Visualisasi marker
    # ─────────────────────────────────────────────────────────────

    def publish_force_markers(self, robot_pose, fa_x, fa_y, fb_x, fb_y, ft_x, ft_y):
        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()
        VIZ_SCALE = 0.3  # panjang arrow maksimum (meter)

        forces = [
            (fa_x, fa_y, 0.0, 1.0, 0.0, 0, 'attractive'),   # hijau
            (fb_x, fb_y, 1.0, 0.0, 0.0, 1, 'repulsive'),    # merah
            (ft_x, ft_y, 0.0, 0.0, 1.0, 2, 'resultant'),    # biru
        ]

        for fx, fy, r, g, b, mid, ns in forces:
            mag = sqrt(fx**2 + fy**2)
            if mag < 0.01:
                continue

            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp    = now
            m.ns              = ns
            m.id              = mid
            m.type            = Marker.ARROW
            m.action          = Marker.ADD

            start = Point()
            start.x = robot_pose.position.x
            start.y = robot_pose.position.y
            start.z = 0.1

            length = min(VIZ_SCALE, mag * VIZ_SCALE)
            end = Point()
            end.x = robot_pose.position.x + (fx / mag) * length
            end.y = robot_pose.position.y + (fy / mag) * length
            end.z = 0.1

            m.points    = [start, end]
            m.scale.x   = 0.02   # shaft diameter
            m.scale.y   = 0.05   # head diameter
            m.scale.z   = 0.05   # head length
            m.color.r   = r
            m.color.g   = g
            m.color.b   = b
            m.color.a   = 0.8
            m.lifetime.nanosec = 100_000_000

            marker_array.markers.append(m)

        # Lingkaran repulsive range
        rm = Marker()
        rm.header.frame_id    = 'map'
        rm.header.stamp       = now
        rm.ns                 = 'repulsive_range'
        rm.id                 = 3
        rm.type               = Marker.CYLINDER
        rm.action             = Marker.ADD
        rm.pose.position.x    = robot_pose.position.x
        rm.pose.position.y    = robot_pose.position.y
        rm.pose.position.z    = 0.0
        rm.pose.orientation.w = 1.0
        rm.scale.x            = self.repulsive_range * 2
        rm.scale.y            = self.repulsive_range * 2
        rm.scale.z            = 0.005
        rm.color.r            = 1.0
        rm.color.g            = 0.5
        rm.color.b            = 0.0
        rm.color.a            = 0.08
        rm.lifetime.nanosec   = 100_000_000

        marker_array.markers.append(rm)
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
        except Exception:
            pass


if __name__ == '__main__':
    main()
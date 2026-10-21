#!/usr/bin/env python3
"""
A* Global Planner Node for TurtleBot3 - FIXED VERSION
Subscribes to: /map, /goal_pose, /tf
Publishes: /global_path, /planning_status
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import String, Bool
from tf2_ros import (TransformListener, Buffer,
                     LookupException, ConnectivityException,
                     ExtrapolationException)
import numpy as np
import heapq
from math import sqrt, atan2, cos, sin
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.duration import Duration
 
 
class AStarPlanner(Node):
 
    def __init__(self):
        super().__init__('astar_planner')
 
        # ── Parameters ────────────────────────────────────────
        self.declare_parameter('grid_resolution',       0.1)
        self.declare_parameter('robot_radius',          0.105)  # TurtleBot3 Burger
        self.declare_parameter('inflation_radius',      0.15)   # robot radius plus safety margin
        self.declare_parameter('clearance_cost_radius', 0.35)  # prefer space around corners
        self.declare_parameter('clearance_cost_gain',   2.0)
        self.declare_parameter('max_planning_time',     5.0)
        self.declare_parameter('replanning_threshold',  0.5)    # was 2.0 — lebih sensitif
        self.declare_parameter('replan_interval',       2.0)    # periodic replan (detik)
        self.declare_parameter('obstacle_replan_count', 5)      # berapa kali obstacle detected sebelum replan
 
        self.grid_resolution       = self.get_parameter('grid_resolution').value
        self.robot_radius          = self.get_parameter('robot_radius').value
        self.inflation_radius      = self.get_parameter('inflation_radius').value
        self.clearance_cost_radius = self.get_parameter('clearance_cost_radius').value
        self.clearance_cost_gain   = self.get_parameter('clearance_cost_gain').value
        self.max_planning_time     = self.get_parameter('max_planning_time').value
        self.replanning_threshold  = self.get_parameter('replanning_threshold').value
        self.replan_interval       = self.get_parameter('replan_interval').value
        self.obstacle_replan_count = self.get_parameter('obstacle_replan_count').value
 
        qos = QoSProfile(depth=100)
        goal_qos = QoSProfile(depth=10)
        goal_qos.reliability = ReliabilityPolicy.BEST_EFFORT
 
        # ── Subscribers ───────────────────────────────────────
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, qos)
        self.goal_sub = self.create_subscription(
            PoseStamped, '/goal_pose', self.goal_callback, goal_qos)
        self.amcl_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/amcl_pose', self.amcl_callback, qos)
        self.obstacle_sub = self.create_subscription(
            Bool, '/obstacle_detected', self.obstacle_callback, qos)
        self.navigation_stop_sub = self.create_subscription(
            Bool, '/navigation_stop', self.navigation_stop_callback, qos)
 
        # ── Publishers ────────────────────────────────────────
        self.path_pub   = self.create_publisher(Path, '/global_path', 1)
        self.status_pub = self.create_publisher(String, '/planning_status', 1)
 
        # ── TF ────────────────────────────────────────────────
        self.tf_buffer   = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
 
        # ── State ─────────────────────────────────────────────
        self.current_map  = None
        self.current_goal = None
        self.current_pose = None
        self.last_path    = None
 
        # Replanning state
        self.is_planning          = False   # guard agar tidak double plan
        self.obstacle_count       = 0       # counter obstacle detection
        self.last_replan_time     = self.get_clock().now()
        self.goal_reached         = False
 
        # ── Timers ────────────────────────────────────────────
        # Deviation check — lebih sering dari sebelumnya
        self.deviation_timer = self.create_timer(0.5, self.check_deviation)
 
        # Periodic replan — pastikan path selalu fresh
        self.replan_timer = self.create_timer(
            self.replan_interval, self.periodic_replan)
 
        self.get_logger().info(
            f'A* Planner initialized | '
            f'replan_threshold={self.replanning_threshold}m | '
            f'replan_interval={self.replan_interval}s'
        )
 
    # ─────────────────────────────────────────────────────────
    #  Callbacks
    # ─────────────────────────────────────────────────────────
 
    def map_callback(self, msg):
        self.current_map = msg
        self.get_logger().info(
            f'Map received: {msg.info.width}x{msg.info.height}',
            throttle_duration_sec=5.0)
 
    def goal_callback(self, msg):
        """Goal baru → langsung replan dari posisi robot sekarang."""
        self.current_goal  = msg
        self.goal_reached  = False
        self.obstacle_count = 0
        self.is_planning = False  # reset guard agar bisa plan lagi
        self.last_path = None
        self.get_logger().info(
            f'New goal: ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})')
        self.plan_path()
 
    def amcl_callback(self, msg):
        self.current_pose = msg.pose.pose
 
    def obstacle_callback(self, msg):
        """
        Hitung berapa kali obstacle terdeteksi secara berturut-turut.
        Jika melebihi threshold → trigger replan.
        Ini mencegah replan terus-menerus karena obstacle noise.
        """
        if not msg.data:
            self.obstacle_count = 0
            return
 
        self.obstacle_count += 1
        if self.obstacle_count >= self.obstacle_replan_count:
            self.obstacle_count = 0
            self.get_logger().info(
                'Obstacle persisten terdeteksi — trigger replan')
            self.plan_path()

    def navigation_stop_callback(self, msg):
        if msg.data:
            self.goal_reached = True
            self.last_path = None
            self.obstacle_count = 0
 
    # ─────────────────────────────────────────────────────────
    #  Replanning Triggers
    # ─────────────────────────────────────────────────────────
 
    def check_deviation(self):
        """
        Cek setiap 0.5 detik apakah robot menyimpang dari path.
        Replan jika deviasi > replanning_threshold.
        """
        if (self.last_path is None or
                self.current_goal is None or
                self.goal_reached or
                len(self.last_path.poses) == 0):
            return
 
        current_pose = self.get_robot_pose()
        if current_pose is None:
            return
 
        # Cek apakah sudah sampai goal
        final = self.last_path.poses[-1]
        dist_to_goal = sqrt(
            (current_pose.position.x - final.pose.position.x)**2 +
            (current_pose.position.y - final.pose.position.y)**2
        )
        if dist_to_goal < 0.3:
            self.goal_reached = True
            return
 
        # Hitung jarak minimum ke path
        min_dist = float('inf')
        for pose in self.last_path.poses:
            d = sqrt(
                (current_pose.position.x - pose.pose.position.x)**2 +
                (current_pose.position.y - pose.pose.position.y)**2
            )
            min_dist = min(min_dist, d)
 
        if min_dist > self.replanning_threshold:
            self.get_logger().info(
                f'Deviation {min_dist:.2f}m > threshold {self.replanning_threshold}m '
                f'— replanning')
            self.plan_path()
 
    def periodic_replan(self):
        """
        Replan berkala untuk pastikan path selalu mengikuti
        kondisi map terbaru (SLAM terus update map).
        Hanya replan jika robot sedang aktif navigasi.
        """
        if (self.current_goal is None or
                self.goal_reached or
                self.last_path is None):
            return
 
        current_pose = self.get_robot_pose()
        if current_pose is None:
            return
 
        # Tidak perlu replan jika sudah dekat goal
        final = self.last_path.poses[-1]
        dist = sqrt(
            (current_pose.position.x - final.pose.position.x)**2 +
            (current_pose.position.y - final.pose.position.y)**2
        )
        if dist < 0.5:
            return
 
        self.get_logger().info('Periodic replan triggered')
        self.plan_path()
 
    # ─────────────────────────────────────────────────────────
    #  Helper: Robot Pose
    # ─────────────────────────────────────────────────────────
 
    def get_robot_pose(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                'map', 'base_footprint',
                rclpy.time.Time(),
                timeout=Duration(seconds=1.0)
            )
            pose = PoseStamped()
            pose.pose.position.x  = transform.transform.translation.x
            pose.pose.position.y  = transform.transform.translation.y
            pose.pose.position.z  = transform.transform.translation.z
            pose.pose.orientation = transform.transform.rotation
            return pose.pose
        except (LookupException, ConnectivityException, ExtrapolationException) as e:
            self.get_logger().warn(
                f'TF lookup failed: {str(e)}', throttle_duration_sec=5.0)
            return self.current_pose
 
    # ─────────────────────────────────────────────────────────
    #  Grid Utilities
    # ─────────────────────────────────────────────────────────
 
    def world_to_grid(self, world_x, world_y):
        if self.current_map is None:
            return None, None
        gx = int((world_x - self.current_map.info.origin.position.x) /
                 self.current_map.info.resolution)
        gy = int((world_y - self.current_map.info.origin.position.y) /
                 self.current_map.info.resolution)
        return gx, gy
 
    def grid_to_world(self, gx, gy):
        if self.current_map is None:
            return None, None
        wx = gx * self.current_map.info.resolution + \
             self.current_map.info.origin.position.x
        wy = gy * self.current_map.info.resolution + \
             self.current_map.info.origin.position.y
        return wx, wy
 
    def is_valid_cell(self, gx, gy):
        if self.current_map is None:
            return False
        if (gx < 0 or gx >= self.current_map.info.width or
                gy < 0 or gy >= self.current_map.info.height):
            return False
        idx = gy * self.current_map.info.width + gx
        return self.current_map.data[idx] < 50

    def is_valid_cell_inflated(self, gx, gy):
        if self.current_map is None:
            return False

        inflation_cells = int(self.inflation_radius / self.current_map.info.resolution)

        for dx in range(-inflation_cells,  inflation_cells + 1):
            for dy in range(-inflation_cells, inflation_cells + 1):
                if sqrt(dx**2 + dy**2) > inflation_cells:
                    continue
                nx, ny = gx + dx, gy + dy
                if (nx < 0 or nx >= self.current_map.info.width or
                        ny < 0 or ny >= self.current_map.info.height):
                    return False
                idx = ny * self.current_map.info.width + nx 
                if self.current_map.data[idx] >= 50:
                    return False
        return True  
 
    def get_neighbors(self, gx, gy):
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = gx + dx, gy + dy
                if self.is_valid_cell_inflated(nx, ny):
                    is_diagonal = abs(dx) + abs(dy) == 2
                    if (is_diagonal and
                            (not self.is_valid_cell_inflated(gx + dx, gy) or
                             not self.is_valid_cell_inflated(gx, gy + dy))):
                        continue
                    cost = 1.414 if is_diagonal else 1.0
                    cost += self.clearance_cost(gx, gy, nx, ny)
                    neighbors.append((nx, ny, cost))
        return neighbors

    def clearance_cost(self, gx, gy, nx, ny):
        """Penalize valid cells that are close to an obstacle."""
        resolution = self.current_map.info.resolution
        radius_cells = max(1, int(self.clearance_cost_radius / resolution))
        nearest_distance = self.clearance_cost_radius

        for offset_x in range(-radius_cells, radius_cells + 1):
            for offset_y in range(-radius_cells, radius_cells + 1):
                if sqrt(offset_x**2 + offset_y**2) > radius_cells:
                    continue
                obstacle_x = nx + offset_x
                obstacle_y = ny + offset_y
                if (0 <= obstacle_x < self.current_map.info.width and
                        0 <= obstacle_y < self.current_map.info.height):
                    index = obstacle_y * self.current_map.info.width + obstacle_x
                    if self.current_map.data[index] >= 50:
                        nearest_distance = min(
                            nearest_distance,
                            sqrt(offset_x**2 + offset_y**2) * resolution)

        if nearest_distance >= self.clearance_cost_radius:
            return 0.0
        return self.clearance_cost_gain * (
            self.clearance_cost_radius / max(nearest_distance, resolution) - 1.0)
 
    def heuristic(self, gx1, gy1, gx2, gy2):
        return sqrt((gx1-gx2)**2 + (gy1-gy2)**2)



    # ────────────────────────────────────────────────────────
    #  Goal Utilities
    # ────────────────────────────────────────────────────────

    def find_best_reachable_goal(self, robot_x, robot_y, goal_x, goal_y):
        ggx, ggy = self.world_to_grid(goal_x, goal_y)

        # Jika goal masih valid, tidak perlu cari alternatif
        if ggx is not None and self.is_valid_cell_inflated(ggx, ggy):
            return goal_x, goal_y

        self.get_logger().warn(
            f'Goal ({goal_x:.2f},{goal_y:.2f}) sekarang di dalam obstacle '
            f'— mencari titik terbaik yang bisa dicapai...'
        )

        # Cari titik bebas terdekat ke goal dalam radius bertahap
        best_x, best_y = None, None
        best_dist_to_goal = float('inf')

        # Pencarian spiral dari goal keluar
        for radius in range(1, 30):  # max 30 cell = 3m jika resolution 0.1
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    # Hanya cek di ring terluar radius ini
                    if abs(dx) != radius and abs(dy) != radius:
                        continue

                    cx = ggx + dx
                    cy = ggy + dy

                    if not self.is_valid_cell_inflated(cx, cy):
                        continue

                    # Konversi ke world
                    wx, wy = self.grid_to_world(cx, cy)
                    if wx is None:
                        continue

                    # Jarak titik ini ke goal original
                    dist = sqrt((wx - goal_x)**2 + (wy - goal_y)**2)
                    if dist < best_dist_to_goal:
                        best_dist_to_goal = dist
                        best_x, best_y = wx, wy

            # Kalau sudah ketemu di radius ini, stop
            if best_x is not None:
                self.get_logger().info(
                    f'Titik terbaik ditemukan: ({best_x:.2f},{best_y:.2f}) '
                    f'jarak {best_dist_to_goal:.2f}m dari goal original'
                )
                return best_x, best_y

        # Tidak ketemu sama sekali → return None
        self.get_logger().error('Tidak ada titik bebas di sekitar goal')
        return None, None


    # ─────────────────────────────────────────────────────────
    #  A* Search
    # ─────────────────────────────────────────────────────────
 
    def astar_search(self, sx, sy, gx, gy):
        sgx, sgy = self.world_to_grid(sx, sy)
        ggx, ggy = self.world_to_grid(gx, gy)
 
        if (sgx is None or not self.is_valid_cell_inflated(sgx, sgy) or
            ggx is None or not self.is_valid_cell_inflated(ggx, ggy)):
            self.get_logger().error(
                f'Invalid start/goal cell: '
                f'start=({sgx},{sgy}) goal=({ggx},{ggy})')
            return None
 
        open_set  = [(0, sgx, sgy)]
        closed_set = set()
        came_from  = {}
        g_score    = {(sgx, sgy): 0}
        f_score    = {(sgx, sgy): self.heuristic(sgx, sgy, ggx, ggy)}
 
        iterations    = 0
        max_iterations = 100000
 
        while open_set and iterations < max_iterations:
            iterations += 1
            _, cx, cy = heapq.heappop(open_set)
 
            if (cx, cy) in closed_set:
                continue
            closed_set.add((cx, cy))
 
            if cx == ggx and cy == ggy:
                path = []
                while (cx, cy) in came_from:
                    wx, wy = self.grid_to_world(cx, cy)
                    path.append((wx, wy))
                    cx, cy = came_from[(cx, cy)]
                wx, wy = self.grid_to_world(sgx, sgy)
                path.append((wx, wy))
                path.reverse()
                self.get_logger().info(
                    f'Path found: {len(path)} waypoints, '
                    f'{iterations} iterations')
                return path
 
            for nx, ny, move_cost in self.get_neighbors(cx, cy):
                if (nx, ny) in closed_set:
                    continue
                tg = g_score[(cx, cy)] + move_cost
                if ((nx, ny) not in g_score or tg < g_score[(nx, ny)]):
                    came_from[(nx, ny)] = (cx, cy)
                    g_score[(nx, ny)]   = tg
                    f_score[(nx, ny)]   = tg + self.heuristic(nx, ny, ggx, ggy)
                    heapq.heappush(open_set,
                                   (f_score[(nx, ny)], nx, ny))
 
        self.get_logger().error(
            f'No path found after {iterations} iterations')
        return None
 
    # ─────────────────────────────────────────────────────────
    #  Path Smoothing
    # ─────────────────────────────────────────────────────────
 
    def smooth_path(self, path):
        # Keep A* waypoints unchanged; averaging can move them into clearance margins.
        return path
 
    # ─────────────────────────────────────────────────────────
    #  Path Message
    # ─────────────────────────────────────────────────────────
 
    def create_path_message(self, path):
        path_msg = Path()
        path_msg.header.frame_id = 'map'
        path_msg.header.stamp    = self.get_clock().now().to_msg()
        for x, y in path:
            pose = PoseStamped()
            pose.header.frame_id    = 'map'
            pose.header.stamp       = path_msg.header.stamp
            pose.pose.position.x    = x
            pose.pose.position.y    = y
            pose.pose.position.z    = 0.0
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        return path_msg
 
    # ─────────────────────────────────────────────────────────
    #  Main Planning Function
    # ─────────────────────────────────────────────────────────
 
    def plan_path(self):
        if self.is_planning:
            return

        if self.current_map is None or self.current_goal is None:
            return

        current_pose = self.get_robot_pose()
        if current_pose is None:
            return

        self.is_planning = True
        start_time = self.get_clock().now()

        try:
            goal_x = self.current_goal.pose.position.x
            goal_y = self.current_goal.pose.position.y

            # ── Cari goal terbaik yang bisa dicapai ──────────────
            # Ini yang handle kasus goal di obstacle yang baru terpetakan
            actual_goal_x, actual_goal_y = self.find_best_reachable_goal(
                current_pose.position.x,
                current_pose.position.y,
                goal_x, goal_y
            )

            if actual_goal_x is None:
                self.get_logger().error('Tidak ada titik yang bisa dicapai')
                status = String()
                status.data = 'PLANNING_FAILED'
                self.status_pub.publish(status)
                return

            # Log jika goal digeser
            if (abs(actual_goal_x - goal_x) > 0.05 or
                    abs(actual_goal_y - goal_y) > 0.05):
                self.get_logger().warn(
                    f'Goal digeser dari ({goal_x:.2f},{goal_y:.2f}) '
                    f'ke ({actual_goal_x:.2f},{actual_goal_y:.2f}) '
                    f'karena obstacle'
                )

            path = self.astar_search(
                current_pose.position.x,
                current_pose.position.y,
                actual_goal_x,   # ← pakai goal yang sudah disesuaikan
                actual_goal_y
            )

            planning_time = (
                self.get_clock().now() - start_time
            ).nanoseconds / 1e9

            if path is None:
                self.path_pub.publish(self.create_path_message([]))
                status = String()
                status.data = 'PLANNING_FAILED'
                self.status_pub.publish(status)
                return

            smoothed  = self.smooth_path(path)
            path_msg  = self.create_path_message(smoothed)
            self.path_pub.publish(path_msg)
            self.last_path = path_msg
            self.last_replan_time = self.get_clock().now()

            status = String()
            status.data = f'PLANNING_SUCCESS,{len(smoothed)},{planning_time:.3f}'
            self.status_pub.publish(status)

            self.get_logger().info(
                f'Path replanned | {len(smoothed)} waypoints | '
                f'{planning_time:.3f}s'
            )

        finally:
            self.is_planning = False
    
 
def main(args=None):
    rclpy.init(args=args)
    node = AStarPlanner()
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

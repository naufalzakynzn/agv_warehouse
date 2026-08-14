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
from rclpy.qos import QoSProfile
from rclpy.duration import Duration
 
 
class AStarPlanner(Node):
 
    def __init__(self):
        super().__init__('astar_planner')
 
        # ── Parameters ────────────────────────────────────────
        self.declare_parameter('grid_resolution',       0.1)
        self.declare_parameter('robot_radius',          0.105)  # TurtleBot3 Burger
        self.declare_parameter('max_planning_time',     5.0)
        self.declare_parameter('replanning_threshold',  0.5)    # was 2.0 — lebih sensitif
        self.declare_parameter('replan_interval',       2.0)    # periodic replan (detik)
        self.declare_parameter('obstacle_replan_count', 5)      # berapa kali obstacle detected sebelum replan
 
        self.grid_resolution       = self.get_parameter('grid_resolution').value
        self.robot_radius          = self.get_parameter('robot_radius').value
        self.max_planning_time     = self.get_parameter('max_planning_time').value
        self.replanning_threshold  = self.get_parameter('replanning_threshold').value
        self.replan_interval       = self.get_parameter('replan_interval').value
        self.obstacle_replan_count = self.get_parameter('obstacle_replan_count').value
 
        qos = QoSProfile(depth=100)
 
        # ── Subscribers ───────────────────────────────────────
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, qos)
        self.goal_sub = self.create_subscription(
            PoseStamped, '/goal_pose', self.goal_callback, qos)
        self.amcl_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/amcl_pose', self.amcl_callback, qos)
        self.obstacle_sub = self.create_subscription(
            Bool, '/obstacle_detected', self.obstacle_callback, qos)
 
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
 
    def get_neighbors(self, gx, gy):
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = gx + dx, gy + dy
                if self.is_valid_cell(nx, ny):
                    cost = 1.414 if abs(dx) + abs(dy) == 2 else 1.0
                    neighbors.append((nx, ny, cost))
        return neighbors
 
    def heuristic(self, gx1, gy1, gx2, gy2):
        return sqrt((gx1-gx2)**2 + (gy1-gy2)**2)
 
    # ─────────────────────────────────────────────────────────
    #  A* Search
    # ─────────────────────────────────────────────────────────
 
    def astar_search(self, sx, sy, gx, gy):
        sgx, sgy = self.world_to_grid(sx, sy)
        ggx, ggy = self.world_to_grid(gx, gy)
 
        if (sgx is None or not self.is_valid_cell(sgx, sgy) or
                ggx is None or not self.is_valid_cell(ggx, ggy)):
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
        if len(path) < 3:
            return path
        smoothed = [path[0]]
        for i in range(1, len(path) - 1):
            px, py = path[i-1]
            cx, cy = path[i]
            nx, ny = path[i+1]
            smoothed.append(((px+cx+nx)/3.0, (py+cy+ny)/3.0))
        smoothed.append(path[-1])
        return smoothed
 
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
        """
        Replan dari posisi robot SAAT INI ke goal.
        Guard dengan is_planning agar tidak double-plan.
        """
        if self.is_planning:
            self.get_logger().warn(
                'Planning already in progress, skipping',
                throttle_duration_sec=1.0)
            return
 
        if self.current_map is None or self.current_goal is None:
            self.get_logger().warn(
                'Cannot plan: missing map or goal',
                throttle_duration_sec=5.0)
            return
 
        # ── Ambil posisi robot SAAT INI sebagai start ─────────
        # Ini yang memastikan A* selalu replan dari posisi terkini
        current_pose = self.get_robot_pose()
        if current_pose is None:
            self.get_logger().warn(
                'Cannot get robot pose, skipping planning',
                throttle_duration_sec=5.0)
            return
 
        self.is_planning = True
        start_time = self.get_clock().now()
 
        try:
            path = self.astar_search(
                current_pose.position.x,   # ← selalu dari posisi robot sekarang
                current_pose.position.y,
                self.current_goal.pose.position.x,
                self.current_goal.pose.position.y
            )
 
            planning_time = (
                self.get_clock().now() - start_time
            ).nanoseconds / 1e9
 
            if path is None:
                self.get_logger().error('No path found to goal')
                status = String()
                status.data = 'PLANNING_FAILED'
                self.status_pub.publish(status)
                return
 
            smoothed   = self.smooth_path(path)
            path_msg   = self.create_path_message(smoothed)
 
            # Publish path baru
            self.path_pub.publish(path_msg)
            self.last_path = path_msg
            self.last_replan_time = self.get_clock().now()
 
            status = String()
            status.data = (f'PLANNING_SUCCESS,{len(smoothed)},'
                           f'{planning_time:.3f}')
            self.status_pub.publish(status)
 
            self.get_logger().info(
                f'Path replanned from '
                f'({current_pose.position.x:.2f},{current_pose.position.y:.2f}) '
                f'→ goal | {len(smoothed)} waypoints | {planning_time:.3f}s')
 
        finally:
            # Selalu release guard meski terjadi exception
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

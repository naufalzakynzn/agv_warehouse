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
from std_msgs.msg import String
from tf2_ros import TransformListener, Buffer, LookupException, ConnectivityException, ExtrapolationException
import numpy as np
import heapq
from math import sqrt, atan2, cos, sin
from rclpy.qos import QoSProfile
from rclpy.duration import Duration 

class AStarPlanner(Node):
    def __init__(self):
        super().__init__('astar_planner')
        
        # Parameters
        self.declare_parameter('grid_resolution', 0.1)
        self.declare_parameter('robot_radius', 0.2)
        self.declare_parameter('max_planning_time', 5.0)
        self.declare_parameter('replanning_threshold', 2.0)
        
        
        self.grid_resolution = self.get_parameter('grid_resolution').value
        self.robot_radius = self.get_parameter('robot_radius').value
        self.max_planning_time = self.get_parameter('max_planning_time').value
        self.replanning_threshold = self.get_parameter('replanning_threshold').value
        
        qos = QoSProfile(depth=100)

        # Subscribers
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, qos)
        self.goal_sub = self.create_subscription(
            PoseStamped, '/goal_pose', self.goal_callback, qos)
        self.amcl_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/amcl_pose', self.amcl_callback, qos)
        
        # Publishers
        self.path_pub = self.create_publisher(Path, '/global_path', 1)
        self.status_pub = self.create_publisher(String, '/planning_status', 1)
        
        # TF - INCREASED buffer duration
        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # State variables
        self.current_map = None
        self.current_goal = None
        self.current_pose = None
        self.last_path = None
        
        # Timer for replanning check
        self.timer = self.create_timer(1.0, self.check_replanning)
        
        self.get_logger().info('A* Global Planner initialized')
    
    def map_callback(self, msg):
        """Process incoming map data"""
        self.current_map = msg
        self.get_logger().info('Map received: {}x{}'.format(msg.info.width, msg.info.height))

    
    def goal_callback(self, msg):
        """Process new goal"""
        self.current_goal = msg
        self.get_logger().info('New goal received: ({:.2f}, {:.2f})'.format(
            msg.pose.position.x, msg.pose.position.y))
        self.plan_path()
    
    def amcl_callback(self, msg):
        """Process AMCL pose updates"""
        self.current_pose = msg.pose.pose
    
    def get_robot_pose(self):
        """Get current robot pose from TF - FIXED VERSION"""
        try:
            # METHOD 1: Use Time() without arguments to get latest
            transform = self.tf_buffer.lookup_transform(
                'map',
                'base_footprint',
                rclpy.time.Time(),  # FIXED: Empty Time() gets latest
                timeout=Duration(seconds=1.0)  # Increased timeout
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
            self.get_logger().warn(f'TF lookup failed: {str(e)}', throttle_duration_sec=5.0)
            
            # Fallback to AMCL pose if available
            if self.current_pose is not None:
                self.get_logger().debug('Using AMCL pose as fallback')
                return self.current_pose
            
            return None
    
    def world_to_grid(self, world_x, world_y):
        """Convert world coordinates to grid coordinates"""
        if self.current_map is None:
            return None, None
        
        grid_x = int((world_x - self.current_map.info.origin.position.x) / 
                    self.current_map.info.resolution)
        grid_y = int((world_y - self.current_map.info.origin.position.y) / 
                    self.current_map.info.resolution)
        
        return grid_x, grid_y
    
    def grid_to_world(self, grid_x, grid_y):
        """Convert grid coordinates to world coordinates"""
        if self.current_map is None:
            return None, None
        
        world_x = grid_x * self.current_map.info.resolution + \
                  self.current_map.info.origin.position.x
        world_y = grid_y * self.current_map.info.resolution + \
                  self.current_map.info.origin.position.y
        
        return world_x, world_y

    def is_valid_cell(self, grid_x, grid_y):
        """Check if grid cell is valid and free"""
        if self.current_map is None:
            return False
        
        if (grid_x < 0 or grid_x >= self.current_map.info.width or
            grid_y < 0 or grid_y >= self.current_map.info.height):
            return False
        
        index = grid_y * self.current_map.info.width + grid_x
        cell_value = self.current_map.data[index]
        return cell_value < 50
    
    def get_neighbors(self, grid_x, grid_y):
        """Get valid neighboring cells"""
        neighbors = []
        
        # 8-connected neighbors
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                
                nx, ny = grid_x + dx, grid_y + dy
                if self.is_valid_cell(nx, ny):
                    # Cost is higher for diagonal moves
                    cost = 1.414 if abs(dx) + abs(dy) == 2 else 1.0
                    neighbors.append((nx, ny, cost))
        
        return neighbors
    
    def heuristic(self, grid_x1, grid_y1, grid_x2, grid_y2):
        """Euclidean distance heuristic"""
        return sqrt((grid_x1 - grid_x2)**2 + (grid_y1 - grid_y2)**2)
    
    def astar_search(self, start_x, start_y, goal_x, goal_y):
        """A* pathfinding algorithm"""
        start_grid_x, start_grid_y = self.world_to_grid(start_x, start_y)
        goal_grid_x, goal_grid_y = self.world_to_grid(goal_x, goal_y)
        
        if (start_grid_x is None or not self.is_valid_cell(start_grid_x, start_grid_y) or
            goal_grid_x is None or not self.is_valid_cell(goal_grid_x, goal_grid_y)):
            self.get_logger().error(f'Invalid start or goal cell: start=({start_grid_x},{start_grid_y}), goal=({goal_grid_x},{goal_grid_y})')
            return None
        
        # A* data structures
        open_set = [(0, start_grid_x, start_grid_y)]
        closed_set = set()
        came_from = {}
        g_score = {(start_grid_x, start_grid_y): 0}
        f_score = {(start_grid_x, start_grid_y): 
                  self.heuristic(start_grid_x, start_grid_y, goal_grid_x, goal_grid_y)}
        
        iterations = 0
        max_iterations = 100000
        
        while open_set and iterations < max_iterations:
            iterations += 1
            _, current_x, current_y = heapq.heappop(open_set)
            
            if (current_x, current_y) in closed_set:
                continue
            
            closed_set.add((current_x, current_y))
            
            # Goal reached
            if current_x == goal_grid_x and current_y == goal_grid_y:
                path = []
                while (current_x, current_y) in came_from:
                    world_x, world_y = self.grid_to_world(current_x, current_y)
                    path.append((world_x, world_y))
                    current_x, current_y = came_from[(current_x, current_y)]
                
                # Add start position
                world_x, world_y = self.grid_to_world(start_grid_x, start_grid_y)
                path.append((world_x, world_y))
                path.reverse()
                
                self.get_logger().info(f'Path found with {len(path)} waypoints after {iterations} iterations')
                return path
            
            # Explore neighbors
            for neighbor_x, neighbor_y, move_cost in self.get_neighbors(current_x, current_y):
                if (neighbor_x, neighbor_y) in closed_set:
                    continue
                
                tentative_g_score = g_score[(current_x, current_y)] + move_cost
                
                if ((neighbor_x, neighbor_y) not in g_score or 
                    tentative_g_score < g_score[(neighbor_x, neighbor_y)]):
                    
                    came_from[(neighbor_x, neighbor_y)] = (current_x, current_y)
                    g_score[(neighbor_x, neighbor_y)] = tentative_g_score
                    f_score[(neighbor_x, neighbor_y)] = (tentative_g_score + 
                        self.heuristic(neighbor_x, neighbor_y, goal_grid_x, goal_grid_y))
                    
                    heapq.heappush(open_set, (f_score[(neighbor_x, neighbor_y)], 
                                            neighbor_x, neighbor_y))
        
        self.get_logger().error(f'No path found after {iterations} iterations')
        return None  # No path found
    
    def smooth_path(self, path):
        """Apply simple path smoothing"""
        if len(path) < 3:
            return path

        smoothed_path = [path[0]]
        for i in range(1, len(path) - 1):
            prev_x, prev_y = path[i-1]
            curr_x, curr_y = path[i]
            next_x, next_y = path[i+1]
            smooth_x = (prev_x + curr_x + next_x) / 3.0
            smooth_y = (prev_y + curr_y + next_y) / 3.0
            smoothed_path.append((smooth_x, smooth_y))
        smoothed_path.append(path[-1])
        return smoothed_path
    
    def create_path_message(self, path):
        """Create ROS Path message from path coordinates"""
        path_msg = Path()
        path_msg.header.frame_id = 'map'
        path_msg.header.stamp = self.get_clock().now().to_msg()
        
        for x, y in path:
            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.header.stamp = path_msg.header.stamp
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0
            
            path_msg.poses.append(pose)
        
        return path_msg
    
    def plan_path(self):
        """Main path planning function"""
        if self.current_map is None or self.current_goal is None:
            self.get_logger().warn('Cannot plan: missing map or goal', throttle_duration_sec=5.0)
            return
        
        # Get current robot pose
        current_pose = self.get_robot_pose()
        if current_pose is None:
            self.get_logger().warn('Cannot get robot pose, skipping planning', throttle_duration_sec=5.0)
            return
        
        # Plan path using A*
        start_time = self.get_clock().now()
        path = self.astar_search(
            current_pose.position.x, current_pose.position.y,
            self.current_goal.pose.position.x, self.current_goal.pose.position.y
        )
        
        planning_time = (self.get_clock().now() - start_time).nanoseconds / 1e9
        
        if path is None:
            self.get_logger().error('No path found to goal')
            status_msg = String()
            status_msg.data = 'PLANNING_FAILED'
            self.status_pub.publish(status_msg)
            return
        
        # Smooth the path
        smoothed_path = self.smooth_path(path)
        
        # Create and publish path message
        path_msg = self.create_path_message(smoothed_path)
        self.path_pub.publish(path_msg)
        self.last_path = path_msg
        
        # Publish status
        status_msg = String()
        status_msg.data = f'PLANNING_SUCCESS,{len(smoothed_path)},{planning_time:.3f}'
        self.status_pub.publish(status_msg)
        
        self.get_logger().info(f'Path planned: {len(smoothed_path)} waypoints, '
                             f'{planning_time:.3f}s')
    
    def check_replanning(self):
        """Check if replanning is needed"""
        if (self.last_path is None or self.current_goal is None or 
            len(self.last_path.poses) == 0):
            return
        
        current_pose = self.get_robot_pose()
        if current_pose is None:
            return
        
        # Check if robot is too far from planned path
        min_distance = float('inf')
        for pose in self.last_path.poses:
            dist = sqrt((current_pose.position.x - pose.pose.position.x)**2 + 
                       (current_pose.position.y - pose.pose.position.y)**2)
            min_distance = min(min_distance, dist)
        
        if min_distance > self.replanning_threshold:
            self.get_logger().info(f'Replanning triggered: deviation {min_distance:.2f}m')
            self.plan_path()

def main(args=None):
    rclpy.init(args=args)
    node = AStarPlanner()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

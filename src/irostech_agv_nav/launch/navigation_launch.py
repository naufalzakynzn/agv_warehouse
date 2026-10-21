#!/usr/bin/env python3
"""
Complete Navigation System Launch File - SIMULATION
TurtleBot3 Gazebo + SLAM Toolbox + EKF + A* + Obstacle Avoidance + Adaptive PID

OBSTACLE AVOIDANCE METHODS:
  1. Potential Field (PF) - Force-based approach for smooth local navigation
  2. Cell Decomposition (CD) - Grid-based approach dividing space into feasible cells

To switch between methods, comment/uncomment the corresponding node in the return statement.
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    slam_params_file = LaunchConfiguration('slam_params_file')

    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',  
        description='Use simulation time'
    )

    declare_slam_params_file = DeclareLaunchArgument(
        'slam_params_file',
        default_value=PathJoinSubstitution([
            FindPackageShare('irostech_agv_nav'),
            'config',
            'slam_params.yaml'
        ]),
        description='Path to SLAM parameters file'
    )

    # ============================================
    # SIMULATION - TurtleBot3 Gazebo
    # ============================================
    turtlebot3_simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('turtlebot3_gazebo'),
                'launch',
                'turtlebot3_dqn_stage4.launch.py'
            ])
        ]),
        launch_arguments={
            'use_sim_time': use_sim_time
        }.items()
    )

    # ============================================
    # EKF - Fuse IMU untuk odom yang lebih baik
    # ============================================
    ekf_node = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        output='screen',
        parameters=[
            PathJoinSubstitution([
                FindPackageShare('irostech_agv_nav'),
                'config',
                'ekf_params_sim.yaml'
            ]),
            {'use_sim_time': use_sim_time}
        ]
    )

    # ============================================
    # SLAM TOOLBOX
    # ============================================
    slam_toolbox_node = Node(
        package='slam_toolbox',
        executable='async_slam_toolbox_node',
        name='slam_toolbox',
        parameters=[
            slam_params_file,
            {'use_sim_time': use_sim_time}
        ],
        output='screen'
    )

    # ============================================
    # NAVIGATION STACK
    # ============================================
    astar_planner_node = Node(
        package='irostech_agv_nav',
        executable='astar_planner',
        name='astar_planner',
        parameters=[{
            'grid_resolution': 0.1,
            'robot_radius': 0.105, 
            'inflation_radius': 0.15,  
            'clearance_cost_radius': 0.25,
            'clearance_cost_gain': 1.0,
            'max_planning_time': 5.0,
            'replanning_threshold': 0.3,    
            'replan_interval': 2.0,     
            'obstacle_replan_count': 5,       
        }],
        output='screen'
    )

    # ============================================
    # OBSTACLE AVOIDANCE (Choose ONE method)
    # ============================================
    # METHOD 1: Potential Field Planner
    # Uses attractive and repulsive forces for smooth local path generation
    potential_field_node = Node(
        package='irostech_agv_nav',
        executable='potential_field_planner',
        name='potential_field_planner',
        parameters=[{
            'attractive_gain': 1.0,
            'repulsive_gain': 0.10,
            'repulsive_range': 0.35,
            'goal_threshold': 0.2, # 0.2
            'max_linear_vel': 0.22,
            'max_angular_vel': 1.0,
            'lookahead_distance': 0.4,
            'min_lookahead_distance': 0.15,
            'final_approach_distance': 0.75,
            'force_smooth_alpha': 0.10,
            'force_deadband': 0.01,
        }],
        output='screen'
    )

    # METHOD 2: Khatib Potential Field Planner
    # Classical artificial potential field using attractive and repulsive forces
    
    khatib_pf_node = Node(
        package='irostech_agv_nav',
        executable='khatib_potentialfield_code',
        name='khatib_potentialfield_code',
        parameters=[{
            'zeta': 1.0,
            'eta': 0.10,
            'rho_o': 0.35,
            'goal_threshold': 0.2,
            'max_linear_vel': 0.22,
            'max_angular_vel': 1.0,
            'lookahead_distance': 0.4,
            'min_lookahead_distance': 0.15,
            'final_approach_distance': 0.75,
            'force_smooth_alpha': 0.10,
            'min_target_step': 0.10,
        }],
        output='screen'
    )

    modified_APF_node = Node(
        package='irostech_agv_nav',
        executable='modified_APF_Cahyadi',
        name='modified_APF_Cahyadi',
        parameters=[{
            # ── Batas fisik TurtleBot3 Burger ──────────────────
            'max_linear_vel':  0.22,    # hardware limit Burger (m/s)
            'max_angular_vel': 1.0,     # konservatif dari limit 2.84 rad/s
            'repulsive_range': 0.35,    # influence radius obstacle (m)
            'goal_threshold':  0.2,     # toleransi goal (m)
            'lookahead_distance': 0.4,  # lookahead waypoint (m)
            'min_lookahead_distance': 0.15,
            'final_approach_distance': 0.75,
 
            # ── Parameter APF Cahyadi 2025 ─────────────────────
            'zeta_a':       1.5,        # ζa attractive gain
            'zeta_b_base':  0.05,       # ζb repulsive gain baseline
            'kd_damping':   2.5,        # kd damping ≈ 2*sqrt(1*1.5)
 
            # ── Smoothing & stabilitas ─────────────────────────
            'force_smooth_alpha': 0.10, # disamakan dengan PF pembanding
            'force_deadband':     0.01, # sama dengan PF biasa
            'epsilon':        1e-6,     # numerik safety (cegah divide-by-zero)
 
            # ── Parameter Dynamic mode (aktif jika CONTROL_MODE='dynamic') ──
            'eta_a': 0.3,               # ηa attractive adaptation rate
            'eta_b': 0.05,              # ηb repulsive adaptation rate (~0.2*ηa)
            'eta_d': 0.3,               # ηd damping adaptation rate
        }],
        output='screen'
    )

    adaptive_pid_node = Node(
        package='irostech_agv_nav',
        executable='adaptive_pid_controller',
        name='adaptive_pid_controller',
        parameters=[{
            'kp_linear': 1.0,
            'ki_linear': 0.0,
            'kd_linear': 0.1,
            'kp_angular': 1.0,
            'ki_angular': 0.0,
            'kd_angular': 0.3,
            'adaptive_gain': 0.2,
            'error_threshold': 0.5,
            'max_adaptation': 1.2,
            'max_linear_vel': 0.22,
            'max_angular_vel': 1.0,
            'min_linear_vel': 0.05,
            'goal_tolerance': 0.05,
            'control_frequency': 50.0,
            'lookahead_time': 0.8,
        }],
        output='screen'
    )

    goal_publisher_node = Node(
        package='irostech_agv_nav',
        executable='goal_publisher',
        name='goal_publisher',
        output='screen'
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare('irostech_agv_nav'),
            'rviz',
            'navigation.rviz'
        ])],
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen'
    )

    return LaunchDescription([
        declare_use_sim_time,
        declare_slam_params_file,

        # Simulasi Gazebo (sudah include TF, odom, IMU)
        turtlebot3_simulation,

        # EKF (fuse IMU → odom lebih akurat)
        ekf_node,

        # SLAM (map → odom)
        slam_toolbox_node,

        # Navigation
        astar_planner_node,
        
        # Obstacle Avoidance: Uncomment ONE of the following:
        # potential_field_node,              # Use Potential Field method
        khatib_pf_node,                  # Use Khatib Potential Field method
        # modified_APF_node,               # Use Modified APF Cahyadi method    
        
        adaptive_pid_node,
        goal_publisher_node,

        # Visualisasi
        rviz_node,
    ])

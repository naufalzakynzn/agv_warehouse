import argparse
import csv
import numpy as np
from pathlib import Path
from math import atan2, cos, degrees, sin, sqrt

from rosbags.rosbag2 import Reader
from rosbags.typesys import get_typestore, Stores


def extract_bag(bag_path: str):
    bag_path = Path(bag_path)
    output_csv = bag_path.parent / f'{bag_path.name}_extracted.csv'

    # Storage untuk semua data
    odom_data     = []   # (timestamp, x, y, vlin, vang, yaw_rad)
    cmdvel_data   = []   # (timestamp, linear, angular)
    scan_data     = []   # (timestamp, min_range)
    status_data   = []   # (timestamp, status_string)

    print(f'Reading: {bag_path}')

    typestore = get_typestore(Stores.ROS2_HUMBLE)

    with Reader(bag_path) as reader:
        for connection, timestamp, rawdata in reader.messages():

            t = timestamp / 1e9  # nanosec → detik

            if connection.topic == '/odom':
                msg = typestore.deserialize_cdr(rawdata, connection.msgtype)
                orientation = msg.pose.pose.orientation
                yaw = atan2(
                    2.0 * (orientation.w * orientation.z +
                           orientation.x * orientation.y),
                    1.0 - 2.0 * (orientation.y**2 + orientation.z**2)
                )
                odom_data.append((
                    t,
                    msg.pose.pose.position.x,
                    msg.pose.pose.position.y,
                    msg.twist.twist.linear.x,
                    msg.twist.twist.angular.z,
                    yaw
                ))

            elif connection.topic == '/cmd_vel':
                msg = typestore.deserialize_cdr(rawdata, connection.msgtype)
                cmdvel_data.append((
                    t,
                    msg.linear.x,
                    msg.angular.z
                ))

            elif connection.topic == '/scan':
                msg = typestore.deserialize_cdr(rawdata, connection.msgtype)
                valid = [r for r in msg.ranges
                         if msg.range_min <= r <= msg.range_max]
                min_r = min(valid) if valid else 999.0
                scan_data.append((t, min_r))

            elif connection.topic == '/planning_status':
                msg = typestore.deserialize_cdr(rawdata, connection.msgtype)
                status_data.append((t, msg.data))

    # ── Hitung Metrik ────────────────────────────────────────

    # Path Length
    path_length = 0.0
    for i in range(1, len(odom_data)):
        dx = odom_data[i][1] - odom_data[i-1][1]
        dy = odom_data[i][2] - odom_data[i-1][2]
        path_length += sqrt(dx**2 + dy**2)

    # Time to Goal
    time_to_goal = odom_data[-1][0] - odom_data[0][0] if odom_data else 0

    # Avg & Variance velocity
    lin_vels  = [d[3] for d in odom_data]
    ang_vels  = [d[4] for d in odom_data]
    avg_lin   = np.mean(lin_vels)
    avg_ang   = np.mean(np.abs(ang_vels))
    var_ang   = np.var(ang_vels)

    # Accumulated absolute heading change, with angle wrapping at +/- pi.
    total_heading_change_rad = 0.0
    for i in range(1, len(odom_data)):
        previous_yaw = odom_data[i - 1][5]
        current_yaw = odom_data[i][5]
        delta_yaw = atan2(
            sin(current_yaw - previous_yaw),
            cos(current_yaw - previous_yaw)
        )
        total_heading_change_rad += abs(delta_yaw)
    total_heading_change_deg = degrees(total_heading_change_rad)

    # Min obstacle distance
    min_obs = min([d[1] for d in scan_data]) if scan_data else 999.0

    # Collision & near-miss
    collision_count  = sum(1 for d in scan_data if d[1] < 0.105)
    near_miss_count  = sum(1 for d in scan_data if 0.105 <= d[1] < 0.20)

    # Direction changes
    direction_changes = 0
    last_sign = 0
    for d in cmdvel_data:
        sign = 1 if d[2] > 0.05 else (-1 if d[2] < -0.05 else 0)
        if sign != 0 and sign != last_sign:
            direction_changes += 1
        last_sign = sign

    # Success
    success = any('SUCCESS' in d[1] for d in status_data)

    # Simpan sampel odometri termasuk yaw untuk analisis time-series.
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'timestamp_s', 'x_m', 'y_m', 'linear_velocity_mps',
            'angular_velocity_radps', 'yaw_rad', 'yaw_deg'
        ])
        for sample in odom_data:
            writer.writerow([
                sample[0], sample[1], sample[2], sample[3], sample[4],
                sample[5], degrees(sample[5])
            ])

    # ── Print Ringkasan ──────────────────────────────────────
    print('\n' + '='*50)
    print(f'HASIL: {bag_path.name}')
    print('='*50)
    print(f'CSV odometry/yaw tersimpan: {output_csv}')
    print(f'Success            : {"✅ Ya" if success else "❌ Tidak"}')
    print(f'Path Length        : {path_length:.3f} m')
    print(f'Time to Goal       : {time_to_goal:.2f} s')
    print(f'Avg Linear Vel     : {avg_lin:.4f} m/s')
    print(f'Avg Angular Vel    : {avg_ang:.4f} rad/s')
    print(f'Angular Vel Var    : {var_ang:.6f} rad²/s²')
    print(f'Total Heading Change: {total_heading_change_deg:.2f} deg')
    print(f'Min Obstacle Dist  : {min_obs:.3f} m')
    print(f'Collision Count    : {collision_count}')
    print(f'Near-Miss Count    : {near_miss_count}')
    print(f'Direction Changes  : {direction_changes}')
    print('='*50)

    # ── Simpan ke CSV ────────────────────────────────────────
    summary_csv = bag_path.parent / f'{bag_path.name}_summary.csv'
    with open(summary_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'bag_name', 'success',
            'path_length_m', 'time_to_goal_s',
            'avg_linear_vel', 'avg_angular_vel',
            'angular_vel_variance',
            'total_heading_change_deg',
            'min_obstacle_dist_m',
            'collision_count', 'near_miss_count',
            'direction_changes'
        ])
        writer.writerow([
            bag_path.name,
            success,
            round(path_length, 4),
            round(time_to_goal, 4),
            round(avg_lin, 4),
            round(avg_ang, 4),
            round(var_ang, 6),
            round(total_heading_change_deg, 2),
            round(min_obs, 4),
            collision_count,
            near_miss_count,
            direction_changes
        ])

    print(f'\nCSV tersimpan: {summary_csv}')
    return summary_csv


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bag', required=True,
                        help='Path ke folder bag ros2')
    args = parser.parse_args()
    extract_bag(args.bag)

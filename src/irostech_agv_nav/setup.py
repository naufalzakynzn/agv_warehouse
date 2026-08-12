from setuptools import setup
import os
from glob import glob

package_name = 'irostech_agv_nav'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Nugraha',
    maintainer_email='ynugraha@irostech.com',
    description='AGV navigation stack using A*, Obstacle Avoidance (Potential Field / Cell Decomposition), Adaptive PID',
    license='MIT',
    entry_points={
        'console_scripts': [
            'agv_controller_node = irostech_agv_nav.agv_controller_node:main',
            'astar_planner = irostech_agv_nav.astar_planner:main',
            'potential_field_planner = irostech_agv_nav.potential_field_planner:main',
            'khatib_potentialfield_code = irostech_agv_nav.khatib_potentialfield_code:main',
            'modified_APF_Cahyadi = irostech_agv_nav.modified_APF_Cahyadi:main',
            'adaptive_pid_controller = irostech_agv_nav.adaptive_pid_controller:main',
            'goal_publisher = irostech_agv_nav.goal_publisher:main'
        ],
    },
)



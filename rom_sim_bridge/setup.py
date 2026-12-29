from setuptools import setup
import os
from glob import glob

package_name = 'rom_sim_bridge'

def recursive_files(src_dir):
    """Install every file under src_dir, grouped per destination directory."""
    result = []
    for root, _dirs, files in os.walk(src_dir):
        if not files:
            continue
        rel = os.path.relpath(root, src_dir)
        dest = os.path.join('share', package_name, src_dir)
        if rel not in ('.', ''):
            dest = os.path.join(dest, rel)
        result.append((dest, [os.path.join(root, f) for f in sorted(files)]))
    return result

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/models/turtlebot3_burger_sim', glob('models/turtlebot3_burger_sim/*')),
    ]
    + recursive_files('data/maps')
    + recursive_files('data/waypoints'),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ROM Simulation',
    maintainer_email='sim@example.com',
    description='Simulation bridge for ROM robot GUI',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'bridge_node = rom_sim_bridge.bridge_node:main',
            'service_monitor = rom_sim_bridge.service_monitor:main',
        ],
    },
)

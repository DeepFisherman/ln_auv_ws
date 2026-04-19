from setuptools import find_packages, setup


package_name = 'rt_bridge'


setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/rt_bridge.launch.py']),
        ('share/' + package_name + '/config', ['config/hierarchical_ppo.yaml']),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='ln',
    maintainer_email='ln@local',
    description='TCP bridge for Gazebo AUV and Stable-Baselines3 training.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'bridge_server = rt_bridge.bridge_server:main',
            'train_sb3 = rt_bridge.train_sb3:main',
        ],
    },
)

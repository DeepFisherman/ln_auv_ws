from setuptools import find_packages, setup


package_name = 'rl_training'


setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'numpy', 'pyyaml'],
    zip_safe=True,
    maintainer='ln',
    maintainer_email='ln@local',
    description='SB3 training scripts for AUV via rt_bridge TCP bridge.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'train_ppo = rl_training.train_ppo:main',
            'continue_train = rl_training.continue_train:main',
            'preflight_check = rl_training.preflight_check:main',
            'eval_model = rl_training.eval_model:main',
        ],
    },
)

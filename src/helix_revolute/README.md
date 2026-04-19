# Helix Revolute Robot (Rebuild)

This package rebuilds the helix robot description and simulation stack after migration loss.

## What Is Included

- `urdf/helix_revolute.urdf.xacro`
  - Two-body revolute structure (front/back base)
  - Collision as two horizontal cylinders (`D=120mm`, `L=140mm`, `gap=80mm`)
  - 3 thrusters (front/back with mesh, one virtual vertical thruster)
  - UUV hydrodynamics plugin on front/back links
  - Mid-yaw revolute control Gazebo plugin
- `src/mid_yaw_joint_control_plugin.cpp`
  - Position/velocity command control for the mid-yaw joint
  - Damping, torque limit, timeout handling
  - Joint state publishing
- `launch/ocean_wave_spawn.launch.py`
  - `ocean_waves` world + robot spawn + optional teleop
- `scripts/helix_keyboard_teleop.py`
  - Keyboard control for surge/heave/mid-yaw

## Build

```bash
cd /home/ln/code/auv_ws
colcon build --packages-select helix_revolute
source install/setup.bash
```

## Launch (Ocean Waves + Spawn)

```bash
ros2 launch helix_revolute ocean_wave_spawn.launch.py
```

Optional pose args:

```bash
ros2 launch helix_revolute ocean_wave_spawn.launch.py x:=0 y:=0 z:=-60 yaw:=0.0
```

## Launch (Plain Gazebo)

```bash
ros2 launch helix_revolute gazebo.launch.py
```

## RViz Display

```bash
ros2 launch helix_revolute display.launch.py
```

## Keyboard Teleop

If not started by launch:

```bash
ros2 run helix_revolute helix_keyboard_teleop.py
```

Keys:

- `w/s`: increase/decrease forward thrust command (`surge_cmd`)
- `a/d`: increase/decrease left-right differential thrust (`diff_cmd`), used for yaw by front/back thrust split
- `i/k`: increase/decrease vertical thruster command (`id_2`) for depth/heave control
- `j/l`: increase/decrease mid-yaw hinge position command (rad), sent to `/mid_yaw/position_cmd`
- `space`: zero thruster commands
- `m`: reset mid-yaw to zero
- `q`: quit

Default teleop limits are intentionally conservative:

- surge step: `1.0`
- differential step: `0.5`
- vertical step: `1.0`
- mid-yaw step: `0.01 rad`
- max surge/diff/vertical: `35 / 12 / 25`

## Notes

- Inertia values are currently placeholders and should be replaced with measured values later.
- Hydrodynamics parameters are initialized conservatively for stability and can be tuned.

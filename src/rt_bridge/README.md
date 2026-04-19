# rt_bridge

TCP bridge package for AUV Gazebo simulation and Stable-Baselines3 training.

## What it provides

- ROS2 bridge server:
  - subscribes simulation state (`/<ns>/pose_gt`, `/<ns>/joint_states`)
  - publishes control (`/<ns>/thrusters/id_[0..2]/input`, `/<ns>/mid_yaw/position_cmd`)
  - exposes TCP JSON API for `reset`, `step`, `get_obs`
- Path generation placeholders (`line` / `circle` waypoints)
- SB3 training entrypoint over TCP environment

Action and reward logic are intentionally placeholder implementations and should be replaced when policy design is finalized.

## TCP Protocol

One JSON object per line.

Request examples:

```json
{"cmd":"reset"}
{"cmd":"step","action":[0.1,0.1,0.0,0.0]}
{"cmd":"get_obs"}
{"cmd":"ping"}
```

Response example:

```json
{
  "ok": true,
  "obs": [0.0, 0.0, -5.0, 0.0, 0.0, 0.0, ...],
  "reward": -1.23,
  "terminated": false,
  "truncated": false,
  "info": {"distance_to_target": 1.22}
}
```

## Build

```bash
cd /home/ln/code/auv_ws
source /opt/ros/foxy/setup.bash
colcon build --packages-select rt_bridge
source install/setup.bash
```

## Run bridge server

```bash
ros2 launch rt_bridge rt_bridge.launch.py namespace:=helix_revolute tcp_port:=9900
```

Or directly:

```bash
ros2 run rt_bridge bridge_server --ros-args -p namespace:=helix_revolute -p tcp_port:=9900
```

## Train with SB3

Install dependencies (in your Python env):

```bash
pip install stable-baselines3 gymnasium
```

Run training:

```bash
python3 -m rt_bridge.train_sb3 --host 127.0.0.1 --port 9900 --algo ppo --total-timesteps 200000
```

## Notes for next iteration

- Replace placeholder reward in `rt_bridge/bridge_server.py` (`_compute_placeholder_reward`)
- Replace placeholder done logic in `rt_bridge/bridge_server.py`
- Tune action scaling and safety constraints in `_publish_action`
- Add domain randomization and curriculum in `path_generator.py`

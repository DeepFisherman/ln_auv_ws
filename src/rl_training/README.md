# rl_training

Stable-Baselines3 training tools for AUV control via rt_bridge TCP.

## Folder layout

- `tb/`: TensorBoard logs
- `models/`: saved checkpoints and final models
- `eval/`: periodic path evaluation JSON outputs

## Scripts

- Basic PPO training: `rl_training.train_ppo`
- Continue training from checkpoint: `rl_training.continue_train`

## Build

```bash
cd /home/ln/code/auv_ws
source /opt/ros/foxy/setup.bash
colcon build --packages-select rl_training
source install/setup.bash
```

## Train from scratch

```bash
python3 -m rl_training.train_ppo \
  --host 127.0.0.1 \
  --port 9900 \
  --total-timesteps 200000 \
  --run-name ppo_run_01
```

## Continue training

```bash
python3 -m rl_training.continue_train \
  --model-path /home/ln/code/auv_ws/src/rl_training/models/ppo_run_01/final_model.zip \
  --host 127.0.0.1 \
  --port 9900 \
  --additional-timesteps 100000 \
  --run-name ppo_run_01_resume
```

## Notes

- Reward/action/done policy is currently placeholder logic implemented in rt_bridge server.
- Replace bridge-side placeholder reward when moving to production training.

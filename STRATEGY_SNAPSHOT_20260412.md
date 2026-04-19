# Hierarchical PPO Strategy Snapshot (Reproducible)

This snapshot captures the current effective training strategy in the workspace as of 2026-04-12.

## 1) Source of Truth

- Unified config: /home/ln/code/auv_ws/src/rt_bridge/config/hierarchical_ppo.yaml
- Bridge dynamics and reward: /home/ln/code/auv_ws/src/rt_bridge/rt_bridge/bridge_server.py
- Training entry: /home/ln/code/auv_ws/src/rl_training/rl_training/train_ppo.py
- Continue-training entry: /home/ln/code/auv_ws/src/rl_training/rl_training/continue_train.py
- Env wrapper: /home/ln/code/auv_ws/src/rl_training/rl_training/tcp_env.py
- Callbacks/metrics: /home/ln/code/auv_ws/src/rl_training/rl_training/eval_utils.py

Important current control status:
- Curvature feedforward into bend reference has been removed.
- Bend reference now comes from RL action only (with inner-loop constraints).

## 2) Runtime Stack and Process Order

1. Start simulator and bridge stack:

```bash
cd /home/ln/code/auv_ws
./scripts/start_training_stack.sh --config /home/ln/code/auv_ws/src/rt_bridge/config/hierarchical_ppo.yaml --gui false --follow-logs true
```

2. Start training:

```bash
cd /home/ln/code/auv_ws
./scripts/run_hierarchical_training.sh /home/ln/code/auv_ws/src/rt_bridge/config/hierarchical_ppo.yaml
```

3. Stop stack when needed:

```bash
cd /home/ln/code/auv_ws
./scripts/stop_training_stack.sh
```

## 3) Environment Interface

- Communication: TCP JSON request/response.
- Default host/port:
  - training.env.host = 127.0.0.1
  - training.env.port = 9900
- Action space: Box[-1, 1], shape=(3,)
- Observation space: Box[-inf, inf], shape=(22,)
- Gym API: Gymnasium (terminated + truncated)

Reset protocol:
- Command: cmd=reset
- Merges reset options from config and runtime overrides.

Step protocol:
- Command: cmd=step, action=[a_surge, a_bend, a_depth]

## 4) Observation Definition (obs_dim=22)

Order used by bridge _build_obs_vector:

1. p_near_b.x
2. p_near_b.y
3. p_near_b.z
4. p_look_b.x
5. p_look_b.y
6. p_look_b.z
7. sin(psi_near)
8. cos(psi_near)
9. sin(psi_look)
10. cos(psi_look)
11. u
12. v
13. w
14. r
15. delta
16. delta_dot
17. z_error = z - z_ref
18. kappa_near_norm = clamp(kappa_near / kappa_scale)
19. kappa_look_norm = clamp(kappa_look / kappa_scale)
20. last_action_surge
21. last_action_bend
22. last_action_depth

## 5) Action Mapping and Inner Loops

Outer action (RL):
- a_surge -> u_ref = u0 + surge_action_sign * a_surge * delta_u_max
- a_bend -> delta_ref = clamp(a_bend * delta_max_rad)
- a_depth -> z_ref_cmd = z_path + a_depth * delta_z_max

Inner loops:
- Surge: PI/PID + anti-windup + thrust rate limit
- Bend: PD + effort clamp + bend angle/rate/acceleration constraints
- Depth: PID + anti-windup + thrust rate limit + reference filter

## 6) Reward Function (Current)

Total reward per step:

R = R_progress
  + R_progress_corridor
  + R_tracking
  + R_heading
  + R_lookahead
  + R_depth
  + R_yaw_rate
  + R_energy
  + R_smooth
  + R_stall
  + R_backtrack
  + R_fail_penalty(if fail)
  + R_fail_terminal(if fail)
  + R_goal(if path completed)

Detailed terms:

- Progress gate:
  - within_progress_corridor = |e_lat| <= progress_corridor_lat AND |e_depth_path| <= progress_corridor_depth
  - progress_term_gated = delta_s if within_progress_corridor else 0
  - R_progress = w_p * progress_term_gated

- Corridor excess penalty:
  - offtrack_lat_excess = max(0, |e_lat| - progress_corridor_lat)
  - offtrack_depth_excess = max(0, |e_depth_path| - progress_corridor_depth)
  - R_progress_corridor = -w_progress_offtrack * (offtrack_lat_excess + offtrack_depth_excess)

- Tracking (Huber-style):
  - track_err_now = huber(e_lat, track_huber_delta) + track_depth_alpha * huber(e_depth_path, track_huber_delta)
  - track_err_prev = same on previous step
  - R_tracking_improve = w_track * (track_err_prev - track_err_now)
  - R_tracking_abs = -w_track_abs * track_err_now
  - R_tracking = R_tracking_improve + R_tracking_abs

- Heading/depth/regularization:
  - R_heading = -w_head * (1 - cos(psi_near))
  - R_lookahead = -w_la * (1 - cos(psi_look))
  - R_depth = -w_depth * |e_z|
  - R_yaw_rate = -w_yaw_rate * |r|
  - R_energy = -w_energy * (a0^2 + a1^2 + a2^2)
  - R_smooth = -w_smooth * sum((a_t - a_{t-1})^2)

- Event penalties:
  - stall_flag: delta_s < eps_s and speed_norm < eps_v -> R_stall = -w_stall
  - back_flag: delta_s < -eps_b -> R_backtrack = -w_back

- Terminal rewards:
  - fail -> add -w_fail and r_fail
  - path completed -> add r_goal

## 7) Termination and Failure Conditions

Episode terminates on:

- Path completed
- Collision
- Out of workspace bounds
- Unstable attitude (roll/pitch beyond limits with grace and consecutive-step logic)
- Path deviation:
  - |e_lat| > max_lateral_error, or
  - |e_depth_path| > max_depth_error, or
  - goal_escape near path end (distance to final goal > goal_escape_distance)

Failure reason tags include:
- collision
- out_of_bounds
- unstable
- goal_escape
- path_deviation

## 8) Current Key Config Values

Bridge/control/reward critical values:

- control_dt: 0.1
- inner_loop_hz: 50.0
- max_episode_steps: 3500
- waypoint_tolerance: 0.22
- goal_reach_tolerance: 1.00
- goal_escape_distance: 4.50

- u0: 0.3
- delta_u_max: 0.8
- delta_max_rad: 0.78539816339
- delta_z_max: 2.0

- bend_kp: 12.0
- bend_kd: 2.5
- bend_rate_limit: 0.8
- bend_acc_limit: 5.0

- w_p: 7.0
- progress_corridor_lat: 2.0
- progress_corridor_depth: 1.5
- w_progress_offtrack: 0.5

- w_track: 5.0
- w_track_abs: 0.30
- track_huber_delta: 0.35
- track_depth_alpha: 1.2

- w_head: 2.0
- w_la: 3.0
- w_depth: 1.0
- w_yaw_rate: 0.3
- w_energy: 0.02
- w_smooth: 0.2
- w_stall: 1.0
- w_back: 1.0
- w_fail: 1.0
- r_goal: 100.0
- r_fail: -40.0

- lookahead_steps: 4
- kappa_near_offset: 2
- kappa_look_offset: 6
- kappa_scale: 0.25

Training PPO values:

- total_timesteps: 2000000
- n_steps: 2048
- batch_size: 256
- learning_rate: 3e-4
- gamma: 0.99
- gae_lambda: 0.95
- clip_range: 0.2
- ent_coef: 0.003
- vf_coef: 0.5
- max_grad_norm: 0.5
- n_epochs: 10
- policy net: [256, 256]
- activation: swish (SiLU)
- ortho_init: true
- log_std_init: -0.5

Evaluation defaults:

- eval_freq: 25000
- n_eval_episodes: 3
- max_eval_steps: 1200
- deterministic: true
- save_best_model: true
- best_model_name: best_model

## 9) Normalization and Logging

- Train env is wrapped by VecNormalize(norm_obs=True, norm_reward=False, clip_obs=10.0)
- Eval env also uses VecNormalize with synced stats
- VecNormalize stats are saved to models/*/vecnormalize.pkl
- Reward components are logged to TensorBoard from info[reward_component_*]
- Episode outcome metrics include:
  - episode_outcomes/path_completed_rate
  - episode_outcomes/goal_escape_fail_ratio

## 10) Continue Training (From Checkpoint)

CLI entry:

```bash
cd /home/ln/code/auv_ws
python -m rl_training.continue_train \
  --model-path /home/ln/code/auv_ws/src/rl_training/models/<run_name>/<checkpoint>.zip \
  --config /home/ln/code/auv_ws/src/rt_bridge/config/hierarchical_ppo.yaml \
  --additional-timesteps 200000
```

Behavior:
- Loads vecnormalize.pkl from checkpoint folder if present.
- Uses reset_num_timesteps=False.
- Saves outputs under a new continue run directory.

## 11) Evaluation Command

```bash
cd /home/ln/code/auv_ws
./scripts/eval_model.sh /home/ln/code/auv_ws/src/rl_training/models/<run_name>/best_model.zip --n-eval-episodes 5
```

## 12) Reproducibility Checklist

Before running:

1. Same unified config path.
2. Same simulator stack startup procedure.
3. Same training seed (training.ppo.seed).
4. Same VecNormalize handling (load/save).
5. Same path seed strategy and reset options.
6. No hidden local edits in bridge/reward code.

If these are identical, this snapshot is reproducible for training behavior and metric semantics.
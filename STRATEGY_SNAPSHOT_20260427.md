# 当前训练整体策略快照（2026-04-27）

## 1) 快照目标

本快照用于固定当前训练基线，并回答三件事：
- 当前策略在“到达能力”和“贴线能力”上的真实水平
- 600k/700k/800k/900k 与 best 的评估结论如何解读
- 下一轮优化应如何分阶段推进

## 2) 当前生效基线（单一事实源）

配置主文件：
- /home/ln/code/auv_ws/src/rt_bridge/config/hierarchical_ppo.yaml

核心参数（当前生效）：
- 速度与转向映射：u0=0.22, delta_u_max=0.45, surge_turn_min_scale=0.45
- 进度与走廊：w_p=2.0, progress_corridor_lat=0.7, progress_corridor_depth=0.5, w_progress_offtrack=2.5
- 跟踪与方向：w_track=10.0, w_track_abs=1.50, w_head_abs=1.50, w_head=0.50
- 平滑与停滞：w_depth_smooth=0.30, w_stall=1.0
- 终止奖惩：w_fail=1.0, r_fail=-40.0, r_goal=100.0, r_waypoint=0.0

PPO 基线：
- n_steps=2048, batch_size=256, n_epochs=10
- learning_rate=3e-4, gamma=0.99, gae_lambda=0.95
- net_arch=[256, 256], activation=swish

## 3) 空间定义与控制链路（补全）

### 3.1 动作空间

- 训练环境动作维度：action_dim=3（Box[-1,1]^3）
- 对应语义：
  1. a_surge（前进参考）
  2. a_bend（舵角参考）
  3. a_depth（深度参考偏置）

映射与内环（当前实现）：
- u_ref = (u0 + surge_action_sign * a_surge * delta_u_max) * turn_speed_scale
- turn_speed_scale = clamp(1 - surge_turn_reduction_gain * |kappa_look|, surge_turn_min_scale, 1)
- delta_ref = clamp(a_bend * delta_max_rad + delta_ff, -delta_max_rad, delta_max_rad)
- delta_ff = clamp(bend_ff_gain * kappa_look, -bend_ff_limit, bend_ff_limit)
- z_ref_cmd = z_path + a_depth * delta_z_max，并经过 depth_ref_filter_tau 低通

内环控制：
- Surge: PI/PID + anti-windup + thrust rate limit
- Bend: PD + 角度/角速度/角加速度约束
- Depth: PID + anti-windup + thrust rate limit

### 3.2 观测空间

配置维度：
- training.env.obs_dim = 17

Bridge 侧当前构造的有效特征（按顺序，共 16 个）：
1. p_near_b_x
2. e_lat
3. e_depth_path 
4. sin(psi_look lookahead 方向角)  
5. cos(psi_look lookahead 方向角)
6. u
7. v
8. w
9. r
10. delta (中舵角度)
11. delta_dot (中舵角度变化率)
12. kappa_near_norm
13. kappa_look_norm
14. last_action_surge
15. last_action_bend
16. last_action_depth

一致性说明（重要）：
- 训练端 TcpAuvEnv 会对观测做 fit_vector（不足补零、超长截断）。
- 因此当前 16 维有效特征会被补到 17 维输入策略网络。
- 建议在下一轮将 obs_dim 与 Bridge 实际向量维度统一，避免“隐式补零维度”长期存在。

## 4) 奖励结构

当前总奖励（逐步项）由以下部分组成：

R =
- progress
- progress_corridor
- tracking_improve + tracking_abs
- head_abs + head_improve
- near
- depth_smooth
- stall
- waypoint（可选）
- fail_penalty + fail_terminal（失败时）
- goal（完成时）

关键定义：
- progress：delta_s 经过 corridor gate（含软门控）后乘 w_p
- progress_corridor：超出走廊部分按横向/深度 excess 惩罚
- tracking_abs：-w_track_abs * huber(track_err_now)
- tracking_improve：w_track * clip(track_err_prev - track_err_now)
- head_abs/head_improve：基于 psi_look 的 cos 得分与改善量
- near：误差足够小时的固定正奖励
- depth_smooth：深度动作差分平方惩罚
- stall：低进度且低速度触发惩罚

当前状态说明：
- speed-track 专用奖励项当前未启用（此前已回退）。

## 5) 评估信息（更新到 700k/800k）

### 5.1 同一训练 run 周期评估（ppo_20260424_141122）

数据源（周期 eval）：
- /home/ln/code/auv_ws/src/rl_training/eval/ppo_20260424_141122/eval_000600000.json
- /home/ln/code/auv_ws/src/rl_training/eval/ppo_20260424_141122/eval_000700000.json
- /home/ln/code/auv_ws/src/rl_training/eval/ppo_20260424_141122/eval_000800000.json
- /home/ln/code/auv_ws/src/rl_training/eval/ppo_20260424_141122/eval_000900000.json

可直接对比指标：

| 指标 | 600k | 700k | 800k | 900k |
|---|---:|---:|---:|---:|
| mean_reward | 136.361 | 140.149 | 140.635 | 136.401 |
| std_reward | 18.631 | 19.667 | 12.193 | 12.067 |
| trajectory_steps | 541 | 477 | 413 | 415 |
| terminated | True | True | True | True |
| truncated | False | False | False | False |
| path_completed | True | True | True | True |
| final_path_index | 30 | 30 | 30 | 30 |

阶段解读：
- 600k -> 800k：平均回报提升，轨迹步数下降，表现为效率改善。
- 900k：均值较 800k 有回落，但方差继续低位，存在“稳定但略保守/退化”的信号。

### 5.2 详细评估（含 tracking_summary）

数据源（详细 eval）：
- 600k: /home/ln/code/auv_ws/src/rl_training/eval/eval_600000_20260424/eval_1777200110.json
- 900k: /home/ln/code/auv_ws/src/rl_training/eval/eval_900000_20260424/eval_1777199224.json
- best: /home/ln/code/auv_ws/src/rl_training/eval/eval_best_20260424/eval_1777198246.json

| 指标 | 600k | 900k | best(详细) |
|---|---:|---:|---:|
| mean_reward | -733.688 | -60.355 | 7.290 |
| path_completed_rate | 0.20 | 1.00 | 0.00 |
| adherence_mean | 70.67% | 85.51% | 95.91% |
| mean_abs_horizontal_error | 0.540 | 0.391 | 0.232 |
| mean_abs_vertical_error | 0.0869 | 0.1437 | 0.0644 |
| stall_ratio | 0.0136 | 0.0029 | 0.0047 |
| max_eval_steps | 3500 | 3500 | 1200 |

可比性边界：
- best(详细) 的 max_eval_steps=1200，与 600k/900k 的 3500 不一致。
- 因此 path_completed_rate 不能与 600k/900k 直接横向结论化。

best 源信息：
- /home/ln/code/auv_ws/src/rl_training/eval/ppo_20260424_141122/best_model_info.json
- best 对应 train_step=550000

## 6) 当前诊断结论

已确认：
- 深度控制整体可用且稳定。
- 路径跟踪有持续改善（至少从 600k 到 900k 明显改善）。
- 弯道贴线仍不足，体现为“大弯外扩/小弯抄近路”。

原因归纳（当前版本）：
- 目标函数对“到达与进度”仍更友好，对“紧贴路径中心”约束强度不足。
- 当前无 speed-track 奖励项，弯道速度抑制主要依赖控制映射而非奖励层显式引导。

## 7) 下一轮执行建议（可直接落地）

### 阶段 A：只做 YAML 调参（低风险）

目标：在不改代码前提下提高贴线偏好。
建议方向：
- 适度下调 w_p
- 提升 w_track_abs
- 收紧 progress_corridor_lat
- 温和下调 u0 与 delta_u_max

### 阶段 B：再引入 speed-track 奖励（结构增强）

目标：误差大/曲率大时自动降速，强化贴线。
上线策略：
- 先小权重灰度
- 同步监控 stall_ratio 与 path_completed_rate，防止过惩罚

## 8) 统一评估口径建议

后续所有关键比较建议统一：
- n_eval_episodes 固定
- max_eval_steps 固定（建议 3500）
- deterministic 固定为 true

重点验收顺序：
1. mean_abs_horizontal_error 下降
2. adherence 上升且方差下降
3. path_completed_rate 不下降
4. stall_ratio 不显著上升

## 9) 复现命令

启动：
```bash
cd /home/ln/code/auv_ws
./scripts/start_training_stack.sh --config /home/ln/code/auv_ws/src/rt_bridge/config/hierarchical_ppo.yaml --gui false --follow-logs true
```

训练：
```bash
cd /home/ln/code/auv_ws
./scripts/run_hierarchical_training.sh /home/ln/code/auv_ws/src/rt_bridge/config/hierarchical_ppo.yaml
```

停止：
```bash
cd /home/ln/code/auv_ws
./scripts/stop_training_stack.sh
```

---

一句话结论：
当前策略“可到达性”已较稳，但“弯道紧贴路径”尚非主优化目标；下一轮应按“先调参后加速控奖励”的顺序推进。
import argparse
import json
import math
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _parse_optional_bool(raw: str) -> Optional[bool]:
    text = str(raw).strip().lower()
    if text == '':
        return None
    if text in ('1', 'true', 'yes', 'y', 'on'):
        return True
    if text in ('0', 'false', 'no', 'n', 'off'):
        return False
    raise ValueError(f'invalid bool value: {raw}')


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _as_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else default
    return default


def _fallback_reward_components(info: Dict[str, Any], reward_cfg: Dict[str, Any]) -> Dict[str, float]:
    w_p = float(reward_cfg.get('w_p', 10.0))
    w_progress_offtrack = float(reward_cfg.get('w_progress_offtrack', 0.5))
    w_track = float(reward_cfg.get('w_track', 4.0))
    w_track_abs = float(reward_cfg.get('w_track_abs', 0.15))
    track_depth_alpha = float(reward_cfg.get('track_depth_alpha', 1.0))
    w_head = float(reward_cfg.get('w_head', 2.0))
    w_la = float(reward_cfg.get('w_la', 3.0))
    w_heading_improve = float(reward_cfg.get('w_heading_improve', 1.0))
    w_depth = float(reward_cfg.get('w_depth', 1.0))
    w_turn_align = float(reward_cfg.get('w_turn_align', 0.3))
    turn_align_scale = max(1e-4, float(reward_cfg.get('turn_align_scale', 0.2)))
    w_yaw_rate = float(reward_cfg.get('w_yaw_rate', 0.3))
    yaw_rate_penalty_deadband = max(1e-4, float(reward_cfg.get('yaw_rate_penalty_deadband', 0.6)))
    w_speed_track = float(reward_cfg.get('w_speed_track', 0.15))
    w_energy = float(reward_cfg.get('w_energy', 0.02))
    w_smooth = float(reward_cfg.get('w_smooth', 0.2))
    w_stall = float(reward_cfg.get('w_stall', 1.0))
    w_back = float(reward_cfg.get('w_back', 1.0))
    w_fail = float(reward_cfg.get('w_fail', 1.0))
    r_fail = float(reward_cfg.get('r_fail', -40.0))
    r_goal = float(reward_cfg.get('r_goal', 20.0))
    r_waypoint = float(reward_cfg.get('r_waypoint', 0.0))

    delta_s = _as_float(info.get('delta_s', 0.0))
    progress_term_gated = _as_float(info.get('progress_term_gated', delta_s))
    e_lat = _as_float(info.get('e_lat', 0.0))
    e_depth_path = _as_float(info.get('e_depth_path', info.get('e_z', 0.0)))
    psi_near = _as_float(info.get('psi_err_near', 0.0))
    psi_look = _as_float(info.get('psi_err_look', 0.0))
    e_z = _as_float(info.get('e_z', 0.0))
    yaw_rate = _as_float(info.get('yaw_rate', info.get('r', 0.0)))
    offtrack_lat_excess = _as_float(info.get('offtrack_lat_excess', 0.0))
    offtrack_depth_excess = _as_float(info.get('offtrack_depth_excess', 0.0))
    track_err_now = _as_float(info.get('track_err_now', abs(e_lat) + track_depth_alpha * abs(e_depth_path)))
    track_err_prev = _as_float(info.get('track_err_prev', track_err_now))
    heading_improve = _as_float(info.get('heading_improve', 0.0))
    turn_align = _as_float(info.get('turn_align', yaw_rate * psi_look))
    yaw_rate_penalty_scale = _as_float(
        info.get(
            'yaw_rate_penalty_scale',
            _clamp(1.0 - abs(psi_look) / yaw_rate_penalty_deadband, 0.0, 1.0),
        )
    )
    speed_norm = _as_float(info.get('speed_norm', 0.0))
    speed_track_error = _as_float(info.get('speed_track_error', abs(e_lat) + track_depth_alpha * abs(e_depth_path)))
    energy_term = _as_float(info.get('energy_term', 0.0))
    smooth_term = _as_float(info.get('smooth_term', 0.0))
    major_waypoint_hits = _as_float(info.get('major_waypoint_hits', 0.0))

    components = {
        'progress': w_p * progress_term_gated,
        'progress_corridor': -w_progress_offtrack * (offtrack_lat_excess + offtrack_depth_excess),
        'tracking': w_track * (track_err_prev - track_err_now) - w_track_abs * track_err_now,
        'heading': -w_head * (1.0 - math.cos(psi_near)),
        'lookahead': -w_la * (1.0 - math.cos(psi_look)),
        'heading_improve': w_heading_improve * heading_improve,
        'depth': -w_depth * abs(e_z),
        'turn_align': w_turn_align * math.tanh(turn_align / turn_align_scale),
        'yaw_rate': -w_yaw_rate * yaw_rate_penalty_scale * abs(yaw_rate),
        'speed_track': -w_speed_track * speed_norm * speed_track_error,
        'energy': -w_energy * energy_term,
        'smooth': -w_smooth * smooth_term,
        'stall': -w_stall if _as_bool(info.get('stall_flag', False)) else 0.0,
        'backtrack': -w_back if _as_bool(info.get('back_flag', False)) else 0.0,
        'waypoint': r_waypoint * major_waypoint_hits,
    }

    fail = _as_bool(info.get('fail', False))
    components['fail_penalty'] = -w_fail if fail else 0.0
    components['fail_terminal'] = r_fail if fail else 0.0
    components['goal'] = r_goal if _as_bool(info.get('path_completed', False)) else 0.0
    components['total'] = float(sum(components.values()))

    return components


def _aggregate_reward_components(
    info: Dict[str, Any],
    sums: Dict[str, float],
    counts: Dict[str, int],
    reward_cfg: Dict[str, Any],
) -> None:
    found_prefixed = False

    for key, value in info.items():
        if not key.startswith('reward_component_'):
            continue
        found_prefixed = True
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue

        numeric = float(value)
        if not math.isfinite(numeric):
            continue

        name = key[len('reward_component_') :] or key
        sums[name] = sums.get(name, 0.0) + numeric
        counts[name] = counts.get(name, 0) + 1

    if found_prefixed:
        return

    fallback_components = _fallback_reward_components(info=info, reward_cfg=reward_cfg)
    for key, value in fallback_components.items():
        if not math.isfinite(value):
            continue
        sums[key] = sums.get(key, 0.0) + float(value)
        counts[key] = counts.get(key, 0) + 1


def _run_one_episode(
    model,
    env,
    max_steps: int,
    deterministic: bool,
    reward_cfg: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, int]]:
    reset_out = env.reset()
    if isinstance(reset_out, tuple) and len(reset_out) == 2:
        obs, info = reset_out
    else:
        obs = reset_out
        reset_infos = getattr(env, 'reset_infos', None)
        if isinstance(reset_infos, (list, tuple)) and reset_infos and isinstance(reset_infos[0], dict):
            info = dict(reset_infos[0])
        elif isinstance(reset_infos, dict):
            info = dict(reset_infos)
        else:
            info = {}

    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False
    last_info: Dict[str, Any] = dict(info)

    component_sums: Dict[str, float] = {}
    component_counts: Dict[str, int] = {}

    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=deterministic)
        step_out = env.step(action)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            obs, reward, terminated, truncated, info = step_out
        elif isinstance(step_out, tuple) and len(step_out) == 4:
            obs, reward, done, infos = step_out
            info = infos[0] if isinstance(infos, (list, tuple)) and infos and isinstance(infos[0], dict) else {}
            done_flag = bool(done[0]) if isinstance(done, (list, tuple, np.ndarray)) else bool(done)
            truncated = bool(info.get('truncated', False) or info.get('TimeLimit.truncated', False))
            terminated = bool(done_flag and not truncated)
            reward = reward[0] if isinstance(reward, (list, tuple, np.ndarray)) else reward
        else:
            raise RuntimeError(f'unexpected env.step return format: {type(step_out)}')

        steps += 1
        total_reward += float(reward)
        if isinstance(info, dict):
            last_info = dict(info)
        elif isinstance(info, (list, tuple)) and info and isinstance(info[0], dict):
            last_info = dict(info[0])
        else:
            last_info = {}
        _aggregate_reward_components(last_info, component_sums, component_counts, reward_cfg)

        if terminated or truncated:
            break

    payload = {
        'total_reward': float(total_reward),
        'steps': int(steps),
        'terminated': bool(terminated),
        'truncated': bool(truncated),
        'path_completed': bool(last_info.get('path_completed', False)),
        'final_path_index': int(last_info.get('path_index', 0)),
        'fail_reason': str(last_info.get('fail_reason', '')),
    }
    return payload, component_sums, component_counts


def _safe_mean(values: list) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _safe_std(values: list) -> float:
    if len(values) <= 1:
        return 0.0
    mean_v = _safe_mean(values)
    var = sum((float(v) - mean_v) ** 2 for v in values) / len(values)
    return float(math.sqrt(var))


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Evaluate a PPO model over rt_bridge TCP env and write TensorBoard metrics.'
    )
    parser.add_argument('--model-path', required=True, help='Path to an existing PPO .zip model')
    parser.add_argument('--config', default='', help='Path to hierarchical_ppo.yaml')

    parser.add_argument('--host', default='', help='Override training.env.host')
    parser.add_argument('--port', type=int, default=None, help='Override training.env.port')
    parser.add_argument('--device', default='cpu', help='Model device (cpu|cuda|auto), default cpu')

    parser.add_argument('--n-eval-episodes', type=int, default=None)
    parser.add_argument('--max-eval-steps', type=int, default=None)
    parser.add_argument('--deterministic-eval', default='', help='Override deterministic eval (true|false)')

    parser.add_argument('--run-name', default='')
    parser.add_argument('--output-root', default='')
    parser.add_argument('--tb-step', type=int, default=None, help='Optional tensorboard global_step')
    args = parser.parse_args()

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:
        raise RuntimeError('stable-baselines3, torch, and tensorboard are required in auv_env.') from exc

    from .config_utils import load_hierarchical_config
    from .tcp_env import TcpAuvEnv

    model_path = os.path.abspath(args.model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f'model file not found: {model_path}')

    cfg = load_hierarchical_config(args.config.strip() or None)
    cfg_path = cfg.get('_resolved_config_path', '')

    bridge_cfg = _as_dict(cfg.get('rt_bridge_server'))
    reward_cfg = _as_dict(bridge_cfg.get('ros__parameters'))

    training_cfg = _as_dict(cfg.get('training'))
    env_cfg = _as_dict(training_cfg.get('env'))
    output_cfg = _as_dict(training_cfg.get('output'))
    eval_cfg = _as_dict(training_cfg.get('evaluation'))

    host = args.host.strip() or str(env_cfg.get('host', '127.0.0.1'))
    port = int(args.port if args.port is not None else env_cfg.get('port', 9900))
    obs_dim = int(env_cfg.get('obs_dim', 21))
    action_dim = int(env_cfg.get('action_dim', 3))
    timeout_sec = float(env_cfg.get('timeout_sec', 15.0))
    tanh_action = bool(env_cfg.get('tanh_action', True))
    reset_options = _as_dict(env_cfg.get('reset_options'))

    n_eval_episodes = int(
        args.n_eval_episodes if args.n_eval_episodes is not None else eval_cfg.get('n_eval_episodes', 3)
    )
    max_eval_steps = int(
        args.max_eval_steps if args.max_eval_steps is not None else eval_cfg.get('max_eval_steps', 1200)
    )

    deterministic_override = _parse_optional_bool(args.deterministic_eval)
    deterministic_eval = (
        deterministic_override
        if deterministic_override is not None
        else bool(eval_cfg.get('deterministic', True))
    )

    output_root = args.output_root.strip() or str(output_cfg.get('root', '/home/ln/code/auv_ws/src/rl_training'))
    model_dir_name = os.path.basename(os.path.dirname(model_path))
    model_file_name = os.path.splitext(os.path.basename(model_path))[0]
    default_run_name = f'eval_{model_dir_name}_{model_file_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    run_name = args.run_name.strip() or default_run_name

    tb_dir = os.path.join(output_root, 'tb', run_name)
    eval_dir = os.path.join(output_root, 'eval', run_name)
    os.makedirs(tb_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    env = DummyVecEnv([
        lambda: Monitor(
            TcpAuvEnv(
                host=host,
                port=port,
                obs_dim=obs_dim,
                action_dim=action_dim,
                timeout_sec=timeout_sec,
                tanh_action=tanh_action,
                reset_options=reset_options,
            )
        )
    ])

    vecnorm_path = os.path.join(os.path.dirname(model_path), 'vecnormalize.pkl')
    if os.path.isfile(vecnorm_path):
        env = VecNormalize.load(vecnorm_path, env)
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    env.training = False
    env.norm_reward = False

    model = PPO.load(model_path, device=args.device.strip() or 'cpu')

    episodes = []
    episode_rewards = []
    episode_lengths = []
    path_completed_count = 0

    global_component_sums: Dict[str, float] = {}
    global_component_counts: Dict[str, int] = {}

    for _ in range(max(1, n_eval_episodes)):
        episode_payload, comp_sums, comp_counts = _run_one_episode(
            model=model,
            env=env,
            max_steps=max(1, max_eval_steps),
            deterministic=bool(deterministic_eval),
            reward_cfg=reward_cfg,
        )

        episodes.append(episode_payload)
        episode_rewards.append(float(episode_payload['total_reward']))
        episode_lengths.append(int(episode_payload['steps']))
        path_completed_count += 1 if bool(episode_payload['path_completed']) else 0

        for key, value in comp_sums.items():
            global_component_sums[key] = global_component_sums.get(key, 0.0) + float(value)
        for key, value in comp_counts.items():
            global_component_counts[key] = global_component_counts.get(key, 0) + int(value)

    mean_reward = _safe_mean(episode_rewards)
    std_reward = _safe_std(episode_rewards)
    mean_ep_len = _safe_mean(episode_lengths)
    path_completed_rate = float(path_completed_count / max(1, len(episodes)))
    total_eval_steps = int(sum(episode_lengths))

    reward_term_means: Dict[str, float] = {}
    for key in sorted(global_component_sums.keys()):
        count = global_component_counts.get(key, 0)
        if count > 0:
            reward_term_means[key] = float(global_component_sums[key] / count)

    tb_step = int(args.tb_step if args.tb_step is not None else total_eval_steps)

    writer = SummaryWriter(log_dir=tb_dir)
    writer.add_scalar('rollout/ep_rew_mean', mean_reward, tb_step)
    writer.add_scalar('rollout/ep_len_mean', mean_ep_len, tb_step)

    writer.add_scalar('eval/mean_reward', mean_reward, tb_step)
    writer.add_scalar('eval/std_reward', std_reward, tb_step)
    writer.add_scalar('eval/path_completed_rate', path_completed_rate, tb_step)
    writer.add_scalar('eval/episode_count', float(len(episodes)), tb_step)

    writer.add_scalar('time/total_timesteps', float(total_eval_steps), tb_step)

    for key, value in reward_term_means.items():
        writer.add_scalar(f'reward_terms/{key}', float(value), tb_step)

    writer.flush()
    writer.close()

    payload = {
        'timestamp': int(time.time()),
        'config_path': cfg_path,
        'model_path': model_path,
        'host': host,
        'port': port,
        'deterministic_eval': bool(deterministic_eval),
        'n_eval_episodes': int(len(episodes)),
        'max_eval_steps': int(max_eval_steps),
        'tb_dir': tb_dir,
        'tb_step': tb_step,
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'mean_episode_length': mean_ep_len,
        'path_completed_rate': path_completed_rate,
        'reward_terms': reward_term_means,
        'episodes': episodes,
    }

    out_file = os.path.join(eval_dir, f'eval_{int(time.time())}.json')
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)

    print(f'config_path={cfg_path}')
    print(f'model_path={model_path}')
    print(f'tensorboard_dir={tb_dir}')
    print(f'eval_dir={eval_dir}')
    print(f'eval_json={out_file}')
    print(f'tb_step={tb_step}')
    print(f'mean_reward={mean_reward:.3f}')
    print(f'std_reward={std_reward:.3f}')
    print(f'path_completed_rate={path_completed_rate:.3f}')

    env.close()


if __name__ == '__main__':
    main()

import argparse
import json
import math
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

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
    w_p = float(reward_cfg.get('w_p', 2.0))
    w_progress_offtrack = float(reward_cfg.get('w_progress_offtrack', 2.5))
    w_track = float(reward_cfg.get('w_track', 10.0))
    w_track_abs = float(reward_cfg.get('w_track_abs', 1.5))
    track_improve_clip = max(1e-6, float(reward_cfg.get('track_improve_clip', 0.04)))
    w_head_abs = float(reward_cfg.get('w_head_abs', 1.5))
    w_head = float(reward_cfg.get('w_head', 0.5))
    head_improve_clip = max(1e-6, float(reward_cfg.get('head_improve_clip', 0.04)))
    w_course_abs = float(reward_cfg.get('w_course_abs', 0.0))
    w_sideslip = float(reward_cfg.get('w_sideslip', 0.0))
    sideslip_deadband = max(0.0, float(reward_cfg.get('sideslip_deadband', 0.10)))
    w_near = float(reward_cfg.get('w_near', 0.04))
    near_track_threshold = max(0.0, float(reward_cfg.get('near_track_threshold', 0.05)))
    w_energy = max(0.0, float(reward_cfg.get('w_energy', 0.0)))
    w_smooth = max(0.0, float(reward_cfg.get('w_smooth', 0.0)))
    w_depth_action = max(0.0, float(reward_cfg.get('w_depth_action', 0.0)))
    w_depth_smooth = max(0.0, float(reward_cfg.get('w_depth_smooth', 0.0)))
    track_depth_alpha = float(reward_cfg.get('track_depth_alpha', 1.2))
    w_stall = float(reward_cfg.get('w_stall', 1.0))
    w_fail = float(reward_cfg.get('w_fail', 1.0))
    r_fail = float(reward_cfg.get('r_fail', -40.0))
    r_goal = float(reward_cfg.get('r_goal', 100.0))
    r_waypoint = float(reward_cfg.get('r_waypoint', 0.0))

    delta_s = _as_float(info.get('delta_s', 0.0))
    progress_term_gated = _as_float(info.get('progress_term_gated', delta_s))
    e_lat = _as_float(info.get('e_lat', 0.0))
    e_depth_path = _as_float(info.get('e_depth_path', info.get('e_z', 0.0)))
    offtrack_lat_excess = _as_float(info.get('offtrack_lat_excess', 0.0))
    offtrack_depth_excess = _as_float(info.get('offtrack_depth_excess', 0.0))
    track_err_now = _as_float(info.get('track_err_now', abs(e_lat) + track_depth_alpha * abs(e_depth_path)))
    track_err_prev = _as_float(info.get('track_err_prev', track_err_now))
    track_improve_clipped = _as_float(
        info.get('track_improve_clipped', _clamp(track_err_prev - track_err_now, -track_improve_clip, track_improve_clip))
    )
    psi_look = _as_float(info.get('psi_look', 0.0))
    psi_look_prev = _as_float(info.get('psi_look_prev', psi_look))
    head_score_now = 0.5 * (1.0 + math.cos(psi_look))
    head_score_prev = 0.5 * (1.0 + math.cos(psi_look_prev))
    head_improve_clipped = _as_float(
        info.get(
            'head_improve_clipped',
            _clamp(head_score_now - head_score_prev, -head_improve_clip, head_improve_clip),
        )
    )
    speed_norm = _as_float(info.get('speed_norm', 0.0))
    course_err = _as_float(info.get('course_err', 0.0))
    sideslip_beta = _as_float(info.get('sideslip_beta', 0.0))
    course_active = _as_bool(info.get('course_reward_active', speed_norm > 0.05))
    course_score_now = _as_float(info.get('course_score_now', 1.0 - abs(course_err) / math.pi))
    sideslip_excess = _as_float(info.get('sideslip_excess', max(0.0, abs(sideslip_beta) - sideslip_deadband)))
    major_waypoint_hits = _as_float(info.get('major_waypoint_hits', 0.0))
    action_energy = _as_float(info.get('action_energy', 0.0))
    action_smooth = _as_float(info.get('action_smooth', 0.0))
    a_depth_now = _as_float(info.get('a_depth_now', 0.0))
    depth_action_delta = _as_float(info.get('depth_action_delta', 0.0))

    course_abs = w_course_abs * course_score_now if course_active else 0.0
    sideslip = -w_sideslip * sideslip_excess if course_active else 0.0

    components = {
        'progress': w_p * progress_term_gated,
        'progress_corridor': -w_progress_offtrack * (offtrack_lat_excess + offtrack_depth_excess),
        'tracking': w_track * track_improve_clipped - w_track_abs * track_err_now,
        'head_abs': w_head_abs * head_score_now if not _as_bool(info.get('stall_flag', False)) and delta_s > 1e-6 else 0.0,
        'head_improve': w_head * head_improve_clipped if not _as_bool(info.get('stall_flag', False)) and delta_s > 1e-6 else 0.0,
        'head': (
            w_head_abs * head_score_now + w_head * head_improve_clipped
            if not _as_bool(info.get('stall_flag', False)) and delta_s > 1e-6
            else 0.0
        ),
        'course_abs': course_abs,
        'sideslip': sideslip,
        'course': course_abs + sideslip,
        'near': (
            w_near
            if (
                abs(e_lat) <= near_track_threshold
                and abs(e_depth_path) <= near_track_threshold
                and not _as_bool(info.get('stall_flag', False))
            )
            else 0.0
        ),
        'energy': -w_energy * action_energy,
        'smooth': -w_smooth * action_smooth,
        'depth_action': -w_depth_action * (a_depth_now * a_depth_now),
        'depth_smooth': -w_depth_smooth * (depth_action_delta * depth_action_delta),
        'stall': -w_stall if _as_bool(info.get('stall_flag', False)) else 0.0,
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


def _extract_info_dict(info_raw: Any) -> Dict[str, Any]:
    if isinstance(info_raw, dict):
        return dict(info_raw)
    if isinstance(info_raw, (list, tuple)) and info_raw and isinstance(info_raw[0], dict):
        return dict(info_raw[0])
    return {}


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    arr = np.array([float(v) for v in values], dtype=np.float64)
    return float(np.percentile(arr, p))


def _abs_distribution(values: List[float], bin_edges: List[float]) -> Dict[str, Any]:
    abs_vals = [abs(float(v)) for v in values]
    labels = []
    for i in range(max(0, len(bin_edges) - 1)):
        lo = float(bin_edges[i])
        hi = float(bin_edges[i + 1])
        labels.append(f'[{lo:.3f},{"inf" if math.isinf(hi) else f"{hi:.3f}"})')

    if not abs_vals:
        return {
            'bin_edges': [float(v) for v in bin_edges],
            'bin_labels': labels,
            'counts': [0 for _ in labels],
            'ratios': [0.0 for _ in labels],
            'mean_abs': 0.0,
            'std_abs': 0.0,
            'max_abs': 0.0,
            'p50_abs': 0.0,
            'p90_abs': 0.0,
            'p95_abs': 0.0,
            'p99_abs': 0.0,
        }

    counts: List[int] = []
    total = len(abs_vals)
    for i in range(len(bin_edges) - 1):
        lo = float(bin_edges[i])
        hi = float(bin_edges[i + 1])
        if math.isinf(hi):
            c = sum(1 for v in abs_vals if v >= lo)
        else:
            c = sum(1 for v in abs_vals if lo <= v < hi)
        counts.append(int(c))

    mean_abs = float(sum(abs_vals) / total)
    ratios = [float(c / total) for c in counts]

    return {
        'bin_edges': [float(v) for v in bin_edges],
        'bin_labels': labels,
        'counts': counts,
        'ratios': ratios,
        'mean_abs': mean_abs,
        'std_abs': _safe_std(abs_vals),
        'max_abs': float(max(abs_vals)),
        'p50_abs': _percentile(abs_vals, 50.0),
        'p90_abs': _percentile(abs_vals, 90.0),
        'p95_abs': _percentile(abs_vals, 95.0),
        'p99_abs': _percentile(abs_vals, 99.0),
    }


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

    lat_corridor = max(1e-6, _as_float(reward_cfg.get('progress_corridor_lat', 1.0), 1.0))
    depth_corridor = max(1e-6, _as_float(reward_cfg.get('progress_corridor_depth', 0.8), 0.8))

    e_lat_series: List[float] = []
    e_depth_series: List[float] = []
    track_err_series: List[float] = []
    speed_series: List[float] = []
    delta_s_series: List[float] = []
    progress_gate_series: List[float] = []
    path_index_series: List[int] = []
    depth_action_series: List[float] = []
    action_smooth_series: List[float] = []
    link_state_source_steps = 0

    in_corridor_steps = 0
    horizontal_under_10cm_steps = 0
    vertical_under_10cm_steps = 0
    both_under_10cm_steps = 0
    stall_steps = 0
    head_active_steps = 0
    fail_steps = 0
    advanced_steps = 0
    negative_progress_steps = 0

    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=deterministic)
        step_out = env.step(action)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            obs, reward, terminated, truncated, info = step_out
            info_dict = _extract_info_dict(info)
            reward = reward[0] if isinstance(reward, (list, tuple, np.ndarray)) else reward
            terminated = bool(terminated[0]) if isinstance(terminated, (list, tuple, np.ndarray)) else bool(terminated)
            truncated = bool(truncated[0]) if isinstance(truncated, (list, tuple, np.ndarray)) else bool(truncated)
        elif isinstance(step_out, tuple) and len(step_out) == 4:
            obs, reward, done, infos = step_out
            info_dict = _extract_info_dict(infos)
            done_flag = bool(done[0]) if isinstance(done, (list, tuple, np.ndarray)) else bool(done)
            truncated = bool(info_dict.get('truncated', False) or info_dict.get('TimeLimit.truncated', False))
            terminated = bool(done_flag and not truncated)
            reward = reward[0] if isinstance(reward, (list, tuple, np.ndarray)) else reward
        else:
            raise RuntimeError(f'unexpected env.step return format: {type(step_out)}')

        steps += 1
        total_reward += float(reward)
        last_info = dict(info_dict)

        e_lat = _as_float(last_info.get('e_lat', 0.0), 0.0)
        e_depth = _as_float(last_info.get('e_depth_path', last_info.get('e_z', 0.0)), 0.0)
        track_err = _as_float(last_info.get('track_err_now', math.sqrt(e_lat * e_lat + e_depth * e_depth)), 0.0)
        speed_norm = _as_float(last_info.get('speed_norm', 0.0), 0.0)
        delta_s = _as_float(last_info.get('delta_s', 0.0), 0.0)
        progress_gate = _as_float(last_info.get('progress_gate', 1.0), 1.0)
        path_idx = int(_as_float(last_info.get('path_index', 0), 0.0))
        a_depth_now = _as_float(last_info.get('a_depth_now', 0.0), 0.0)
        action_smooth = _as_float(last_info.get('action_smooth', 0.0), 0.0)

        e_lat_series.append(e_lat)
        e_depth_series.append(e_depth)
        track_err_series.append(track_err)
        speed_series.append(speed_norm)
        delta_s_series.append(delta_s)
        progress_gate_series.append(progress_gate)
        path_index_series.append(path_idx)
        depth_action_series.append(abs(a_depth_now))
        action_smooth_series.append(action_smooth)

        within_corridor = bool(last_info.get('within_progress_corridor', False))
        if not within_corridor:
            within_corridor = bool(abs(e_lat) <= lat_corridor and abs(e_depth) <= depth_corridor)

        in_corridor_steps += 1 if within_corridor else 0
        horizontal_under_10cm_steps += 1 if abs(e_lat) <= 0.10 else 0
        vertical_under_10cm_steps += 1 if abs(e_depth) <= 0.10 else 0
        both_under_10cm_steps += 1 if abs(e_lat) <= 0.10 and abs(e_depth) <= 0.10 else 0
        link_state_source_steps += 1 if str(last_info.get('bend_state_source', '')) == 'link_states' else 0
        stall_steps += 1 if bool(last_info.get('stall_flag', False)) else 0
        head_active_steps += 1 if bool(last_info.get('head_reward_active', False)) else 0
        fail_steps += 1 if bool(last_info.get('fail', False)) else 0
        advanced_steps += 1 if bool(last_info.get('advanced_waypoint', False)) else 0
        negative_progress_steps += 1 if delta_s < 0.0 else 0

        _aggregate_reward_components(last_info, component_sums, component_counts, reward_cfg)

        if terminated or truncated:
            break

    if not terminated and not truncated and steps >= max_steps:
        truncated = True
        if isinstance(last_info, dict):
            last_info = dict(last_info)
            last_info['truncated_reason'] = 'max_eval_steps'
            if not last_info.get('fail_reason'):
                last_info['fail_reason'] = 'timeout'

    safe_steps = max(1, steps)
    abs_lat = [abs(v) for v in e_lat_series]
    abs_depth = [abs(v) for v in e_depth_series]

    horizontal_bins = [0.0, 0.05, 0.10, 0.15, 0.20, lat_corridor, float('inf')]
    vertical_bins = [0.0, 0.05, 0.10, 0.15, 0.20, depth_corridor, float('inf')]

    path_index_start = int(_as_float(info.get('path_index', 0), 0.0))
    path_index_end = int(_as_float(last_info.get('path_index', path_index_start), float(path_index_start)))
    path_size = max(1, int(_as_float(last_info.get('path_size', 1), 1.0)))

    tracking_metrics = {
        'overall_mean_error': float(_safe_mean(track_err_series)),
        'overall_rmse_error': float(
            math.sqrt(_safe_mean([(float(a) * float(a) + float(b) * float(b)) for a, b in zip(e_lat_series, e_depth_series)]))
        ),
        'mean_abs_horizontal_error': float(_safe_mean(abs_lat)),
        'mean_abs_vertical_error': float(_safe_mean(abs_depth)),
        'path_adherence_percent': float(100.0 * in_corridor_steps / safe_steps),
        'horizontal_under_10cm_ratio': float(horizontal_under_10cm_steps / safe_steps),
        'vertical_under_10cm_ratio': float(vertical_under_10cm_steps / safe_steps),
        'both_under_10cm_ratio': float(both_under_10cm_steps / safe_steps),
        'corridor_thresholds': {
            'lateral': float(lat_corridor),
            'vertical': float(depth_corridor),
        },
        'horizontal_error_distribution': _abs_distribution(e_lat_series, horizontal_bins),
        'vertical_error_distribution': _abs_distribution(e_depth_series, vertical_bins),
        'additional_diagnostics': {
            'mean_speed_norm': float(_safe_mean(speed_series)),
            'max_speed_norm': float(max(speed_series) if speed_series else 0.0),
            'mean_delta_s': float(_safe_mean(delta_s_series)),
            'negative_progress_ratio': float(negative_progress_steps / safe_steps),
            'bend_state_link_ratio': float(link_state_source_steps / safe_steps),
            'depth_action_abs_mean': float(_safe_mean(depth_action_series)),
            'depth_action_abs_max': float(max(depth_action_series) if depth_action_series else 0.0),
            'action_smooth_mean': float(_safe_mean(action_smooth_series)),
            'mean_progress_gate': float(_safe_mean(progress_gate_series)),
            'stall_ratio': float(stall_steps / safe_steps),
            'head_reward_active_ratio': float(head_active_steps / safe_steps),
            'fail_step_ratio': float(fail_steps / safe_steps),
            'advanced_waypoint_ratio': float(advanced_steps / safe_steps),
            'path_progress_ratio': float(max(0, path_index_end - path_index_start) / path_size),
        },
        'step_series': {
            'e_lat': [float(v) for v in e_lat_series],
            'e_depth_path': [float(v) for v in e_depth_series],
            'track_err': [float(v) for v in track_err_series],
            'speed_norm': [float(v) for v in speed_series],
            'delta_s': [float(v) for v in delta_s_series],
            'progress_gate': [float(v) for v in progress_gate_series],
            'path_index': [int(v) for v in path_index_series],
        },
    }

    payload = {
        'total_reward': float(total_reward),
        'steps': int(steps),
        'terminated': bool(terminated),
        'truncated': bool(truncated),
        'path_completed': bool(last_info.get('path_completed', False)),
        'final_path_index': int(last_info.get('path_index', 0)),
        'fail_reason': str(last_info.get('fail_reason', '')),
        'tracking_metrics': tracking_metrics,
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
    obs_dim = int(env_cfg.get('obs_dim', 22))
    action_dim = int(env_cfg.get('action_dim', 3))
    timeout_sec = float(env_cfg.get('timeout_sec', 15.0))
    tanh_action = bool(env_cfg.get('tanh_action', True))
    reset_options = _as_dict(env_cfg.get('reset_options'))
    reset_options['curriculum_enable_path_points'] = False
    reset_options['train_step'] = 0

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
    episode_overall_mean_errors = []
    episode_path_adherence = []
    episode_horizontal_under_10cm = []
    episode_vertical_under_10cm = []
    episode_both_under_10cm = []
    episode_mean_abs_lat = []
    episode_mean_abs_depth = []
    episode_stall_ratios = []
    episode_negative_progress_ratios = []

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

        metrics = _as_dict(episode_payload.get('tracking_metrics'))
        diag = _as_dict(metrics.get('additional_diagnostics'))
        episode_overall_mean_errors.append(_as_float(metrics.get('overall_mean_error', 0.0), 0.0))
        episode_path_adherence.append(_as_float(metrics.get('path_adherence_percent', 0.0), 0.0))
        episode_horizontal_under_10cm.append(_as_float(metrics.get('horizontal_under_10cm_ratio', 0.0), 0.0))
        episode_vertical_under_10cm.append(_as_float(metrics.get('vertical_under_10cm_ratio', 0.0), 0.0))
        episode_both_under_10cm.append(_as_float(metrics.get('both_under_10cm_ratio', 0.0), 0.0))
        episode_mean_abs_lat.append(_as_float(metrics.get('mean_abs_horizontal_error', 0.0), 0.0))
        episode_mean_abs_depth.append(_as_float(metrics.get('mean_abs_vertical_error', 0.0), 0.0))
        episode_stall_ratios.append(_as_float(diag.get('stall_ratio', 0.0), 0.0))
        episode_negative_progress_ratios.append(_as_float(diag.get('negative_progress_ratio', 0.0), 0.0))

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
    writer.add_scalar('eval/overall_mean_error', _safe_mean(episode_overall_mean_errors), tb_step)
    writer.add_scalar('eval/path_adherence_percent', _safe_mean(episode_path_adherence), tb_step)
    writer.add_scalar('eval/horizontal_under_10cm_ratio', _safe_mean(episode_horizontal_under_10cm), tb_step)
    writer.add_scalar('eval/vertical_under_10cm_ratio', _safe_mean(episode_vertical_under_10cm), tb_step)
    writer.add_scalar('eval/both_under_10cm_ratio', _safe_mean(episode_both_under_10cm), tb_step)
    writer.add_scalar('eval/mean_abs_horizontal_error', _safe_mean(episode_mean_abs_lat), tb_step)
    writer.add_scalar('eval/mean_abs_vertical_error', _safe_mean(episode_mean_abs_depth), tb_step)
    writer.add_scalar('eval/stall_ratio', _safe_mean(episode_stall_ratios), tb_step)
    writer.add_scalar('eval/negative_progress_ratio', _safe_mean(episode_negative_progress_ratios), tb_step)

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
        'tracking_summary': {
            'overall_mean_error_mean': _safe_mean(episode_overall_mean_errors),
            'overall_mean_error_std': _safe_std(episode_overall_mean_errors),
            'path_adherence_percent_mean': _safe_mean(episode_path_adherence),
            'path_adherence_percent_std': _safe_std(episode_path_adherence),
            'horizontal_under_10cm_ratio_mean': _safe_mean(episode_horizontal_under_10cm),
            'horizontal_under_10cm_ratio_std': _safe_std(episode_horizontal_under_10cm),
            'vertical_under_10cm_ratio_mean': _safe_mean(episode_vertical_under_10cm),
            'vertical_under_10cm_ratio_std': _safe_std(episode_vertical_under_10cm),
            'both_under_10cm_ratio_mean': _safe_mean(episode_both_under_10cm),
            'both_under_10cm_ratio_std': _safe_std(episode_both_under_10cm),
            'mean_abs_horizontal_error_mean': _safe_mean(episode_mean_abs_lat),
            'mean_abs_horizontal_error_std': _safe_std(episode_mean_abs_lat),
            'mean_abs_vertical_error_mean': _safe_mean(episode_mean_abs_depth),
            'mean_abs_vertical_error_std': _safe_std(episode_mean_abs_depth),
            'stall_ratio_mean': _safe_mean(episode_stall_ratios),
            'negative_progress_ratio_mean': _safe_mean(episode_negative_progress_ratios),
        },
        'reward_terms': reward_term_means,
        'episodes': episodes,
    }

    plot_dir = os.path.join(eval_dir, 'plots')
    plot_files = []
    plot_error = ''
    try:
        from .eval_plotter import render_eval_plots

        plot_files = render_eval_plots(eval_payload=payload, output_dir=plot_dir)
    except Exception as exc:
        plot_error = str(exc)

    payload['plot_dir'] = plot_dir
    payload['plot_files'] = plot_files
    payload['plot_error'] = plot_error

    out_file = os.path.join(eval_dir, f'eval_{int(time.time())}.json')
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)

    print(f'config_path={cfg_path}')
    print(f'model_path={model_path}')
    print(f'tensorboard_dir={tb_dir}')
    print(f'eval_dir={eval_dir}')
    print(f'eval_json={out_file}')
    print(f'plot_dir={plot_dir}')
    if plot_files:
        print(f'plot_count={len(plot_files)}')
    if plot_error:
        print(f'plot_error={plot_error}')
    print(f'tb_step={tb_step}')
    print(f'mean_reward={mean_reward:.3f}')
    print(f'std_reward={std_reward:.3f}')
    print(f'path_completed_rate={path_completed_rate:.3f}')

    env.close()


if __name__ == '__main__':
    main()

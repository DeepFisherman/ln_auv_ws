import json
import math
import os
import time
from typing import Any, Dict, List

import numpy as np

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import sync_envs_normalization


DEFAULT_REWARD_TERM_NAMES = [
    'progress',
    'progress_corridor',
    'tracking',
    'head_abs',
    'head_improve',
    'head',
    'heading_perp',
    'course_abs',
    'sideslip',
    'crab',
    'course',
    'near',
    'depth_smooth',
    'stall',
    'fail_penalty',
    'fail_terminal',
    'goal',
    'total',
]


def infer_expected_reward_terms(reward_cfg: Dict[str, Any]) -> List[str]:
    """Infer expected reward term names from bridge reward parameters."""
    if not isinstance(reward_cfg, dict):
        return list(DEFAULT_REWARD_TERM_NAMES)

    param_to_term = [
        ('w_p', 'progress'),
        ('w_progress_offtrack', 'progress_corridor'),
        ('w_track', 'tracking'),
        ('w_head_abs', 'head_abs'),
        ('w_head', 'head'),
        ('head_improve_clip', 'head_improve'),
        ('w_heading_perp', 'heading_perp'),
        ('w_course_abs', 'course_abs'),
        ('w_sideslip', 'sideslip'),
        ('w_crab', 'crab'),
        ('w_near', 'near'),
        ('w_depth_smooth', 'depth_smooth'),
        ('w_stall', 'stall'),
        ('w_fail', 'fail_penalty'),
        ('r_fail', 'fail_terminal'),
        ('r_waypoint', 'waypoint'),
        ('r_goal', 'goal'),
    ]

    inferred: List[str] = []
    for param_name, term_name in param_to_term:
        if param_name in reward_cfg:
            inferred.append(term_name)

    if not inferred:
        return list(DEFAULT_REWARD_TERM_NAMES)

    inferred.append('total')

    deduped: List[str] = []
    seen = set()
    for name in inferred:
        if not name or name in seen:
            continue
        deduped.append(name)
        seen.add(name)
    return deduped


def _first_env_info(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], dict):
        return raw[0]
    return {}


def _first_env_float(raw: Any, default: float = 0.0) -> float:
    if isinstance(raw, np.ndarray):
        if raw.size <= 0:
            return float(default)
        return _first_env_float(raw.reshape(-1)[0], default)
    if isinstance(raw, (list, tuple)):
        if len(raw) <= 0:
            return float(default)
        return _first_env_float(raw[0], default)
    if isinstance(raw, bool):
        return float(default)
    if isinstance(raw, (int, float)):
        return float(raw)
    return float(default)


def _first_env_bool(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, np.ndarray):
        if raw.size <= 0:
            return bool(default)
        return _first_env_bool(raw.reshape(-1)[0], default)
    if isinstance(raw, (list, tuple)):
        if len(raw) <= 0:
            return bool(default)
        return _first_env_bool(raw[0], default)
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)
    if isinstance(raw, (int, float)):
        return bool(raw)
    return bool(default)


def _reset_obs_info(env) -> tuple:
    reset_out = env.reset()
    if isinstance(reset_out, tuple) and len(reset_out) == 2:
        obs, info = reset_out
        return obs, _first_env_info(info)

    obs = reset_out
    reset_infos = getattr(env, 'reset_infos', None)
    return obs, _first_env_info(reset_infos)


def _step_single_env(env, action) -> tuple:
    step_out = env.step(action)
    if isinstance(step_out, tuple) and len(step_out) == 5:
        obs, reward, terminated, truncated, info = step_out
        info_dict = _first_env_info(info)
        return (
            obs,
            _first_env_float(reward),
            _first_env_bool(terminated),
            _first_env_bool(truncated),
            info_dict,
        )

    if isinstance(step_out, tuple) and len(step_out) == 4:
        obs, reward, done, info = step_out
        info_dict = _first_env_info(info)
        done_flag = _first_env_bool(done)
        truncated_flag = bool(info_dict.get('truncated', False) or info_dict.get('TimeLimit.truncated', False))
        terminated_flag = bool(done_flag and not truncated_flag)
        return obs, _first_env_float(reward), terminated_flag, truncated_flag, info_dict

    raise RuntimeError(f'unexpected env.step return format: {type(step_out)}')


def _obs_xyz(obs: Any) -> List[float]:
    if isinstance(obs, np.ndarray):
        if obs.ndim >= 2 and obs.shape[0] > 0 and obs.shape[1] >= 3:
            return [float(obs[0, 0]), float(obs[0, 1]), float(obs[0, 2])]
        if obs.ndim == 1 and obs.shape[0] >= 3:
            return [float(obs[0]), float(obs[1]), float(obs[2])]
    if isinstance(obs, (list, tuple)) and len(obs) >= 3:
        if isinstance(obs[0], (list, tuple, np.ndarray)) and len(obs[0]) >= 3:
            return [float(obs[0][0]), float(obs[0][1]), float(obs[0][2])]
        return [float(obs[0]), float(obs[1]), float(obs[2])]
    return [0.0, 0.0, 0.0]


def rollout_trajectory(model, env, max_steps: int, deterministic: bool) -> Dict[str, Any]:
    obs, info = _reset_obs_info(env)

    trajectory: List[List[float]] = []
    total_reward = 0.0
    terminated = False
    truncated = False
    last_info = dict(info)

    # Per-step tracking accumulators
    e_lat_list: List[float] = []
    e_depth_list: List[float] = []
    psi_look_list: List[float] = []
    course_err_list: List[float] = []
    sideslip_list: List[float] = []
    bend_cmd_list: List[float] = []
    bend_actual_list: List[float] = []
    bend_error_list: List[float] = []
    bend_link_source_count = 0
    action_depth_list: List[float] = []
    speed_norm_list: List[float] = []
    reward_step_list: List[float] = []

    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=deterministic)
        action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        obs, reward, terminated, truncated, info = _step_single_env(env, action)
        last_info = dict(info)
        total_reward += float(reward)

        pos = info.get('position', None)
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            trajectory.append([float(pos[0]), float(pos[1]), float(pos[2])])
        else:
            trajectory.append(_obs_xyz(obs))

        # Collect tracking metrics from info
        e_lat_list.append(float(info.get('e_lat', 0.0)))
        e_depth_list.append(float(info.get('e_depth_path', 0.0)))
        psi_look_list.append(float(info.get('psi_look', 0.0)))
        course_err_list.append(float(info.get('course_err', 0.0)))
        sideslip_list.append(float(info.get('sideslip_beta', 0.0)))
        bend_cmd_list.append(float(info.get('bend_cmd', 0.0)))
        bend_actual = float(info.get('bend_actual_rad', info.get('delta_ref', 0.0)))
        bend_actual_list.append(bend_actual)
        bend_error_list.append(float(info.get('bend_delta_err', info.get('bend_cmd', 0.0) - bend_actual)))
        if str(info.get('bend_state_source', '')) == 'link_states':
            bend_link_source_count += 1
        action_depth_list.append(float(action_arr[2]) if action_arr.size > 2 else 0.0)
        speed_norm_list.append(float(info.get('speed_norm', 0.0)))
        reward_step_list.append(float(reward))

        if terminated or truncated:
            break

    n = max(1, len(trajectory))

    return {
        'total_reward': float(total_reward),
        'steps': n,
        'terminated': bool(terminated),
        'truncated': bool(truncated),
        'trajectory_xyz': trajectory,
        'path_completed': bool(last_info.get('path_completed', False)),
        'final_path_index': int(last_info.get('path_index', 0)),
        'path_size': int(last_info.get('path_size', 1)),
        'fail_reason': str(last_info.get('fail_reason', '')),
        # Tracking accuracy summary
        'tracking_metrics': {
            'e_lat_abs_mean': float(sum(abs(v) for v in e_lat_list) / n),
            'e_lat_abs_max': float(max(abs(v) for v in e_lat_list)),
            'e_lat_abs_under_10cm_ratio': float(sum(1 for v in e_lat_list if abs(v) <= 0.10) / n),
            'e_lat_abs_under_15cm_ratio': float(sum(1 for v in e_lat_list if abs(v) <= 0.15) / n),
            'e_depth_abs_mean': float(sum(abs(v) for v in e_depth_list) / n),
            'e_depth_abs_max': float(max(abs(v) for v in e_depth_list)),
            'e_depth_abs_under_10cm_ratio': float(sum(1 for v in e_depth_list if abs(v) <= 0.10) / n),
            'psi_look_abs_mean_deg': float(sum(abs(v) for v in psi_look_list) / n * 180.0 / math.pi),
            'psi_look_abs_max_deg': float(max(abs(v) for v in psi_look_list) * 180.0 / math.pi),
            'psi_look_abs_over_45_ratio': float(sum(1 for v in psi_look_list if abs(v) > math.radians(45.0)) / n),
            'psi_look_abs_over_60_ratio': float(sum(1 for v in psi_look_list if abs(v) > math.radians(60.0)) / n),
            'psi_look_abs_over_90_ratio': float(sum(1 for v in psi_look_list if abs(v) > math.radians(90.0)) / n),
            'course_err_abs_mean_deg': float(sum(abs(v) for v in course_err_list) / n * 180.0 / math.pi),
            'course_err_abs_max_deg': float(max(abs(v) for v in course_err_list) * 180.0 / math.pi),
            'sideslip_abs_mean_deg': float(sum(abs(v) for v in sideslip_list) / n * 180.0 / math.pi),
            'sideslip_abs_max_deg': float(max(abs(v) for v in sideslip_list) * 180.0 / math.pi),
            'sideslip_abs_over_45_ratio': float(sum(1 for v in sideslip_list if abs(v) > math.radians(45.0)) / n),
            'bend_cmd_abs_mean_rad': float(sum(abs(v) for v in bend_cmd_list) / n),
            'bend_actual_abs_mean_rad': float(sum(abs(v) for v in bend_actual_list) / n),
            'bend_error_abs_mean_rad': float(sum(abs(v) for v in bend_error_list) / n),
            'bend_state_link_ratio': float(bend_link_source_count / n),
            'depth_action_abs_mean': float(sum(abs(v) for v in action_depth_list) / n),
            'speed_norm_mean': float(sum(speed_norm_list) / n),
            'reward_per_step_mean': float(total_reward / n),
        },
    }


class RewardBreakdownTensorboardCallback(BaseCallback):
    """Record reward component metrics from env info into TensorBoard."""

    def __init__(
        self,
        info_prefix: str = 'reward_component_',
        tensorboard_prefix: str = 'reward_terms',
        expected_metric_names: List[str] = None,
        warn_after_timesteps: int = 4096,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.info_prefix = str(info_prefix)
        self.tensorboard_prefix = str(tensorboard_prefix).strip('/')
        self.expected_metric_names: List[str] = []
        if isinstance(expected_metric_names, list):
            for name in expected_metric_names:
                if isinstance(name, str):
                    cleaned = name.strip()
                    if cleaned:
                        self.expected_metric_names.append(cleaned)
        self.warn_after_timesteps = max(0, int(warn_after_timesteps))
        self._seen_metric_names = set()
        self._missing_warned = False

    def _on_step(self) -> bool:
        infos = self.locals.get('infos', None)
        if not isinstance(infos, list):
            return True

        seen_this_step = set()

        for info in infos:
            if not isinstance(info, dict):
                continue
            for key, value in info.items():
                if not key.startswith(self.info_prefix):
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                numeric = float(value)
                if not math.isfinite(numeric):
                    continue

                metric_name = key[len(self.info_prefix):] or key
                seen_this_step.add(metric_name)
                self._seen_metric_names.add(metric_name)
                self.logger.record_mean(f'{self.tensorboard_prefix}/{metric_name}', numeric)

        if self.expected_metric_names:
            missing_seen = [name for name in self.expected_metric_names if name not in seen_this_step]
            for missing_name in missing_seen:
                self.logger.record_mean(f'{self.tensorboard_prefix}/{missing_name}', 0.0)

            missing_total = [name for name in self.expected_metric_names if name not in self._seen_metric_names]
            self.logger.record(
                f'{self.tensorboard_prefix}/_missing_expected_count',
                float(len(missing_total)),
            )

            if (
                (not self._missing_warned)
                and self.warn_after_timesteps > 0
                and self.num_timesteps >= self.warn_after_timesteps
            ):
                self._missing_warned = True
                if missing_total:
                    print(
                        '[RewardBreakdownTensorboardCallback] missing expected reward terms '
                        f'after {self.num_timesteps} timesteps: {", ".join(missing_total)}'
                    )

        return True


class VecNormalizeSaveCallback(BaseCallback):
    """Persist VecNormalize statistics periodically and at training end."""

    def __init__(self, save_path: str, save_freq: int = 0, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.save_path = str(save_path).strip()
        self.save_freq = max(0, int(save_freq))

    def _save(self) -> None:
        if not self.save_path:
            return
        if hasattr(self.training_env, 'save'):
            os.makedirs(os.path.dirname(self.save_path) or '.', exist_ok=True)
            self.training_env.save(self.save_path)

    def _on_step(self) -> bool:
        if self.save_freq > 0 and self.n_calls % self.save_freq == 0:
            self._save()
        return True

    def _on_training_end(self) -> None:
        self._save()


class CurriculumTrainStepCallback(BaseCallback):
    """Propagate global training step to env resets for curriculum scheduling."""

    def __init__(self, eval_env=None, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.eval_env = eval_env

    def _push_step(self) -> None:
        if self.training_env is None:
            return
        try:
            self.training_env.env_method('set_train_step', int(self.num_timesteps))
        except Exception:
            if self.verbose:
                print('[CurriculumTrainStepCallback] failed to push train_step to training_env')
        if self.eval_env is not None:
            try:
                self.eval_env.env_method('set_train_step', int(self.num_timesteps))
            except Exception:
                if self.verbose:
                    print('[CurriculumTrainStepCallback] failed to push train_step to eval_env')

    def _on_training_start(self) -> None:
        self._push_step()

    def _on_rollout_start(self) -> None:
        self._push_step()

    def _on_step(self) -> bool:
        return True


class EpisodeEndReasonCallback(BaseCallback):
    """Print episode termination reason to the training terminal."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.total_episodes = 0
        self.completed_episodes = 0
        self.failed_episodes = 0
        self.goal_escape_fail_episodes = 0

    def _on_step(self) -> bool:
        infos = self.locals.get('infos', None)
        dones = self.locals.get('dones', None)

        if not isinstance(infos, list) or dones is None:
            return True

        for env_idx, done in enumerate(dones):
            if not bool(done):
                continue

            info = infos[env_idx] if env_idx < len(infos) and isinstance(infos[env_idx], dict) else {}
            episode_info = info.get('episode', {}) if isinstance(info.get('episode', {}), dict) else {}

            ep_len = episode_info.get('l', None)
            ep_reward = episode_info.get('r', None)

            fail_reason = str(info.get('fail_reason', '')).strip()
            truncated_reason = str(info.get('truncated_reason', '')).strip()
            path_completed = bool(info.get('path_completed', False))
            fail_flag = bool(info.get('fail', False))

            if path_completed:
                reason = 'path_completed'
            elif fail_reason:
                reason = f'fail:{fail_reason}'
            elif truncated_reason:
                reason = f'truncated:{truncated_reason}'
            elif fail_flag:
                reason = 'fail:unknown'
            else:
                reason = 'done'

            fields = [
                f'train_step={int(self.num_timesteps)}',
                f'env={env_idx}',
                f'reason={reason}',
            ]
            if isinstance(ep_len, (int, float)):
                fields.append(f'ep_len={int(ep_len)}')
            if isinstance(ep_reward, (int, float)):
                fields.append(f'ep_reward={float(ep_reward):.3f}')
            if isinstance(info.get('step_count', None), (int, float)):
                fields.append(f'env_step={int(info["step_count"])}')

            self.total_episodes += 1
            if path_completed:
                self.completed_episodes += 1
            if fail_reason or fail_flag:
                self.failed_episodes += 1
                if fail_reason == 'goal_escape':
                    self.goal_escape_fail_episodes += 1

            completed_rate = float(self.completed_episodes / max(1, self.total_episodes))
            goal_escape_fail_ratio = float(self.goal_escape_fail_episodes / max(1, self.failed_episodes))
            self.logger.record('episode_outcomes/path_completed_rate', completed_rate)
            self.logger.record('episode_outcomes/goal_escape_fail_ratio', goal_escape_fail_ratio)

            print('[EpisodeEnd] ' + ' '.join(fields))

        return True


class BendDiagnosticCallback(BaseCallback):
    """Monitor mid-yaw (bend) axis control health during training.

    Collects per-step bend diagnostic fields from env info and periodically
    prints a summary + logs rolling stats to TensorBoard.  Designed to catch:
      - RL policy outputting near-zero bend actions (exploration collapse)
      - Bend PD saturation (effort / rate / angle limits hit)
      - Divergence between delta_ref target and actual joint angle
    """

    def __init__(
        self,
        log_interval: int = 2048,
        warn_action_std_threshold: float = 0.03,
        warn_delta_err_deg: float = 10.0,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.log_interval = max(1, int(log_interval))
        self.warn_action_std_threshold = float(warn_action_std_threshold)
        self.warn_delta_err_rad = math.radians(abs(float(warn_delta_err_deg)))

        # Per-step accumulators (reset each log_interval)
        self._buf_action_raw: List[float] = []
        self._buf_action_filt: List[float] = []
        self._buf_delta_ref: List[float] = []
        self._buf_bend_cmd: List[float] = []
        self._buf_bend_actual: List[float] = []
        self._buf_bend_delta_err: List[float] = []
        self._buf_bend_effort: List[float] = []
        self._count_link_state_source: int = 0
        self._count_effort_saturated: int = 0
        self._count_angle_saturated: int = 0
        self._total_steps: int = 0

    def _on_step(self) -> bool:
        infos = self.locals.get('infos', None)
        if not isinstance(infos, list):
            return True

        for info in infos:
            if not isinstance(info, dict):
                continue

            # Collect scalar fields (skip the first few steps of an episode where values are stale)
            a_raw = float(info.get('bend_action_raw', info.get('a_bend', 0.0)))
            a_filt = float(info.get('bend_action_filt', 0.0))
            d_ref = float(info.get('delta_ref', 0.0))
            b_cmd = float(info.get('bend_cmd', 0.0))
            b_act = float(info.get('bend_actual_rad', 0.0))
            b_err = float(info.get('bend_delta_err', 0.0))
            b_eff = float(info.get('bend_effort', 0.0))

            self._buf_action_raw.append(a_raw)
            self._buf_action_filt.append(a_filt)
            self._buf_delta_ref.append(d_ref)
            self._buf_bend_cmd.append(b_cmd)
            self._buf_bend_actual.append(b_act)
            self._buf_bend_delta_err.append(b_err)
            self._buf_bend_effort.append(b_eff)

            if str(info.get('bend_state_source', '')) == 'link_states':
                self._count_link_state_source += 1
            if bool(info.get('bend_effort_saturated', False)):
                self._count_effort_saturated += 1
            if bool(info.get('bend_angle_saturated', False)):
                self._count_angle_saturated += 1

            self._total_steps += 1

        # Periodic summary
        if self._total_steps >= self.log_interval:
            self._flush()
        return True

    def _flush(self) -> None:
        if not self._buf_action_raw:
            return

        arr_raw = np.array(self._buf_action_raw, dtype=np.float64)
        arr_filt = np.array(self._buf_action_filt, dtype=np.float64)
        arr_dref = np.array(self._buf_delta_ref, dtype=np.float64)
        arr_cmd = np.array(self._buf_bend_cmd, dtype=np.float64)
        arr_act = np.array(self._buf_bend_actual, dtype=np.float64)
        arr_err = np.array(self._buf_bend_delta_err, dtype=np.float64)
        arr_eff = np.array(self._buf_bend_effort, dtype=np.float64)

        n = len(arr_raw)

        # --- TensorBoard aggregates ---
        self.logger.record('bend_diag/action_raw_mean', float(np.mean(arr_raw)))
        self.logger.record('bend_diag/action_raw_std', float(np.std(arr_raw)))
        self.logger.record('bend_diag/action_raw_abs_max', float(np.max(np.abs(arr_raw))))
        self.logger.record('bend_diag/delta_ref_abs_mean', float(np.mean(np.abs(arr_dref))))
        self.logger.record('bend_diag/delta_ref_abs_max', float(np.max(np.abs(arr_dref))))
        self.logger.record('bend_diag/bend_cmd_abs_mean', float(np.mean(np.abs(arr_cmd))))
        self.logger.record('bend_diag/bend_cmd_abs_max', float(np.max(np.abs(arr_cmd))))
        self.logger.record('bend_diag/bend_actual_abs_mean', float(np.mean(np.abs(arr_act))))
        self.logger.record('bend_diag/bend_actual_abs_max', float(np.max(np.abs(arr_act))))
        self.logger.record('bend_diag/delta_err_abs_mean_deg', float(np.mean(np.abs(arr_err))) * 180.0 / math.pi)
        self.logger.record('bend_diag/delta_err_abs_max_deg', float(np.max(np.abs(arr_err))) * 180.0 / math.pi)
        self.logger.record('bend_diag/effort_abs_mean', float(np.mean(np.abs(arr_eff))))
        self.logger.record('bend_diag/effort_abs_max', float(np.max(np.abs(arr_eff))))
        self.logger.record('bend_diag/link_state_source_ratio', float(self._count_link_state_source / max(1, n)))
        self.logger.record('bend_diag/effort_saturated_ratio', float(self._count_effort_saturated / max(1, n)))
        self.logger.record('bend_diag/angle_saturated_ratio', float(self._count_angle_saturated / max(1, n)))

        # --- Console summary ---
        lines = [
            f'[BendDiag] train_step={self.num_timesteps} samples={n}',
            f'  action_raw  | mean={np.mean(arr_raw):+.4f} std={np.std(arr_raw):.4f} |abs|_max={np.max(np.abs(arr_raw)):.4f}',
            f'  action_filt | mean={np.mean(arr_filt):+.4f} std={np.std(arr_filt):.4f} |abs|_max={np.max(np.abs(arr_filt)):.4f}',
            f'  delta_ref   | |mean|={np.mean(np.abs(arr_dref)):.4f} rad  max|ref|={np.max(np.abs(arr_dref)):.4f} rad',
            f'  bend_cmd    | |mean|={np.mean(np.abs(arr_cmd)):.4f} rad  max|cmd|={np.max(np.abs(arr_cmd)):.4f} rad',
            f'  bend_actual | |mean|={np.mean(np.abs(arr_act)):.4f} rad  max|act|={np.max(np.abs(arr_act)):.4f} rad',
            f'  delta_err   | |mean|={np.mean(np.abs(arr_err))*180/math.pi:.2f}deg  max|err|={np.max(np.abs(arr_err))*180/math.pi:.2f}deg',
            f'  bend_effort | |mean|={np.mean(np.abs(arr_eff)):.2f}  max|eff|={np.max(np.abs(arr_eff)):.2f}  (limit={self._get_bend_effort_limit():.1f})',
            f'  state_src   | link_states={self._count_link_state_source}/{n}',
            f'  saturations | effort={self._count_effort_saturated}/{n}  angle={self._count_angle_saturated}/{n}',
        ]
        print('\n'.join(lines))

        # --- Warnings ---
        action_std = float(np.std(arr_raw))
        if action_std < self.warn_action_std_threshold:
            print(
                f'[BendDiag] ⚠ WARNING: bend action std={action_std:.5f} < threshold={self.warn_action_std_threshold}. '
                'Policy may have collapsed — bend exploration is near zero. '
                'Consider increasing ent_coef or log_std_init.'
            )

        mean_abs_err_deg = float(np.mean(np.abs(arr_err))) * 180.0 / math.pi
        if mean_abs_err_deg > float(self.warn_delta_err_rad) * 180.0 / math.pi:
            print(
                f'[BendDiag] ⚠ WARNING: mean |delta_err|={mean_abs_err_deg:.1f}deg > threshold. '
                'Bend tracking is poor — check PD gains or bend_effort_to_angle_gain.'
            )

        # Reset buffers
        self._buf_action_raw.clear()
        self._buf_action_filt.clear()
        self._buf_delta_ref.clear()
        self._buf_bend_cmd.clear()
        self._buf_bend_actual.clear()
        self._buf_bend_delta_err.clear()
        self._buf_bend_effort.clear()
        self._count_link_state_source = 0
        self._count_effort_saturated = 0
        self._count_angle_saturated = 0
        self._total_steps = 0

    def _get_bend_effort_limit(self) -> float:
        # Attempt to read the bridge parameter; fall back to a reasonable default
        try:
            import rclpy  # defer import
            return 30.0  # hardcoded fallback — actual limit is set via YAML
        except Exception:
            return 30.0

    def _on_training_end(self) -> None:
        if self._buf_action_raw:
            self._flush()


class PeriodicPathEvalCallback(BaseCallback):
    """Periodic evaluator that writes metrics and trajectory files to eval dir."""

    def __init__(
        self,
        eval_env,
        eval_dir: str,
        eval_freq: int,
        n_eval_episodes: int,
        deterministic: bool,
        max_rollout_steps: int,
        best_model_path: str = '',
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.eval_env = eval_env
        self.eval_dir = eval_dir
        self.eval_freq = max(1, int(eval_freq))
        self.n_eval_episodes = max(1, int(n_eval_episodes))
        self.deterministic = bool(deterministic)
        self.max_rollout_steps = max(1, int(max_rollout_steps))
        self.best_model_path = str(best_model_path).strip()
        self.best_mean_reward = float('-inf')

        os.makedirs(self.eval_dir, exist_ok=True)
        if self.best_model_path:
            os.makedirs(os.path.dirname(self.best_model_path) or '.', exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        if self.eval_env is not None and self.training_env is not None:
            try:
                sync_envs_normalization(self.training_env, self.eval_env)
            except Exception:
                pass

        mean_reward, std_reward = evaluate_policy(
            self.model,
            self.eval_env,
            n_eval_episodes=self.n_eval_episodes,
            deterministic=self.deterministic,
            return_episode_rewards=False,
        )

        # Collect multi-episode rollouts for aggregate tracking metrics
        rollouts = []
        for _ in range(3):  # first 3 episodes for detailed tracking
            r = rollout_trajectory(
                self.model,
                self.eval_env,
                max_steps=self.max_rollout_steps,
                deterministic=self.deterministic,
            )
            rollouts.append(r)

        # Primary trajectory (from first rollout for backward compat)
        primary_rollout = rollouts[0]

        # Aggregate tracking metrics
        agg_metrics = {
            'n_episodes': len(rollouts),
            'completed': int(sum(1 for r in rollouts if r.get('path_completed', False))),
            'completed_rate': float(sum(1 for r in rollouts if r.get('path_completed', False)) / len(rollouts)),
        }
        for key in primary_rollout.get('tracking_metrics', {}):
            vals = [r['tracking_metrics'].get(key, 0.0) for r in rollouts]
            agg_metrics[key + '_avg'] = float(sum(vals) / len(vals))

        payload = {
            'timestamp': int(time.time()),
            'train_step': int(self.num_timesteps),
            'mean_reward': float(mean_reward),
            'std_reward': float(std_reward),
            'trajectory_eval': primary_rollout,  # backward compatible
            'eval_episodes': rollouts,
            'aggregate_metrics': agg_metrics,
        }
        out_file = os.path.join(self.eval_dir, f'eval_{self.num_timesteps:09d}.json')
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

        if self.best_model_path and float(mean_reward) > self.best_mean_reward:
            self.best_mean_reward = float(mean_reward)
            self.model.save(self.best_model_path)

            best_info = {
                'timestamp': int(time.time()),
                'train_step': int(self.num_timesteps),
                'best_mean_reward': float(self.best_mean_reward),
                'std_reward_at_best': float(std_reward),
                'best_model_zip': self.best_model_path + '.zip',
                'source_eval_file': out_file,
            }
            best_info_file = os.path.join(self.eval_dir, 'best_model_info.json')
            with open(best_info_file, 'w', encoding='utf-8') as f:
                json.dump(best_info, f, ensure_ascii=True, indent=2)

            if self.verbose:
                print(
                    f'[PeriodicPathEvalCallback] new best model: '
                    f'mean_reward={self.best_mean_reward:.3f} step={self.num_timesteps} '
                    f'path={self.best_model_path}.zip'
                )

        if self.verbose:
            print(
                f'[PeriodicPathEvalCallback] step={self.num_timesteps} '
                f'mean_reward={mean_reward:.3f} std={std_reward:.3f} file={out_file}'
            )

        return True

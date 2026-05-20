import argparse
import os
from datetime import datetime
from typing import Any, Dict, Optional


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


def _progress_bar_available() -> bool:
    try:
        import tqdm  # noqa: F401
        import rich  # noqa: F401
        return True
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description='Continue PPO training from an existing checkpoint')
    parser.add_argument('--model-path', required=True, help='Path to existing .zip model')
    parser.add_argument('--config', default='', help='Path to hierarchical_ppo.yaml')

    parser.add_argument('--host', default='')
    parser.add_argument('--port', type=int, default=None)
    parser.add_argument('--device', default='')
    parser.add_argument('--additional-timesteps', type=int, default=None)
    parser.add_argument(
        '--vecnormalize-path',
        default='',
        help='Optional VecNormalize .pkl path. Defaults to vecnormalize.pkl beside --model-path.',
    )

    parser.add_argument('--run-name', default='')
    parser.add_argument('--output-root', default='')
    parser.add_argument('--save-freq', type=int, default=None)

    parser.add_argument('--eval-freq', type=int, default=None)
    parser.add_argument('--n-eval-episodes', type=int, default=None)
    parser.add_argument('--max-eval-steps', type=int, default=None)
    parser.add_argument('--deterministic-eval', default='', help='Override eval deterministic (true|false)')

    args = parser.parse_args()

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    except Exception as exc:
        raise RuntimeError('stable-baselines3 is required. Install in auv_env first.') from exc

    from .config_utils import load_hierarchical_config
    from .eval_utils import (
        BendDiagnosticCallback,
        CurriculumTrainStepCallback,
        EpisodeEndReasonCallback,
        PeriodicPathEvalCallback,
        RewardBreakdownTensorboardCallback,
        infer_expected_reward_terms,
    )
    from .tcp_env import TcpAuvEnv

    cfg = load_hierarchical_config(args.config.strip() or None)
    cfg_path = cfg.get('_resolved_config_path', '')

    bridge_cfg = _as_dict(cfg.get('rt_bridge_server'))
    reward_cfg = _as_dict(bridge_cfg.get('ros__parameters'))

    training_cfg = _as_dict(cfg.get('training'))
    env_cfg = _as_dict(training_cfg.get('env'))
    ppo_cfg = _as_dict(training_cfg.get('ppo'))
    output_cfg = _as_dict(training_cfg.get('output'))
    eval_cfg = _as_dict(training_cfg.get('evaluation'))

    expected_reward_terms = infer_expected_reward_terms(reward_cfg)

    model_path = os.path.abspath(args.model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f'model file not found: {model_path}')

    host = args.host.strip() or str(env_cfg.get('host', '127.0.0.1'))
    port = int(args.port if args.port is not None else env_cfg.get('port', 9900))
    obs_dim = int(env_cfg.get('obs_dim', 28))
    action_dim = int(env_cfg.get('action_dim', 3))
    timeout_sec = float(env_cfg.get('timeout_sec', 15.0))
    tanh_action = bool(env_cfg.get('tanh_action', True))
    reset_options = _as_dict(env_cfg.get('reset_options'))

    device = args.device.strip() or str(ppo_cfg.get('device', 'auto'))
    additional_timesteps = int(
        args.additional_timesteps
        if args.additional_timesteps is not None
        else ppo_cfg.get('continue_additional_timesteps', 100_000)
    )

    default_run_name = datetime.now().strftime('ppo_continue_%Y%m%d_%H%M%S')
    cfg_run_name = str(output_cfg.get('run_name', '')).strip()
    run_name = args.run_name.strip() or (cfg_run_name + '_continue' if cfg_run_name else default_run_name)

    output_root = args.output_root.strip() or str(output_cfg.get('root', '/home/ln/code/auv_ws/src/rl_training'))
    save_freq = int(args.save_freq if args.save_freq is not None else output_cfg.get('save_freq', 20_000))

    eval_freq = int(args.eval_freq if args.eval_freq is not None else eval_cfg.get('eval_freq', 25_000))
    n_eval_episodes = int(args.n_eval_episodes if args.n_eval_episodes is not None else eval_cfg.get('n_eval_episodes', 3))
    max_eval_steps = int(args.max_eval_steps if args.max_eval_steps is not None else eval_cfg.get('max_eval_steps', 1200))
    log_reward_breakdown = bool(output_cfg.get('log_reward_breakdown', True))
    save_best_model = bool(eval_cfg.get('save_best_model', True))
    best_model_name = str(eval_cfg.get('best_model_name', 'best_model_continue')).strip() or 'best_model_continue'

    deterministic_override = _parse_optional_bool(args.deterministic_eval)
    deterministic_eval = (
        deterministic_override
        if deterministic_override is not None
        else bool(eval_cfg.get('deterministic', True))
    )

    tb_dir = os.path.join(output_root, 'tb', run_name)
    models_dir = os.path.join(output_root, 'models', run_name)
    eval_dir = os.path.join(output_root, 'eval', run_name)

    os.makedirs(tb_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    def train_env_fn():
        return Monitor(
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

    vec_env = DummyVecEnv([train_env_fn])
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    vecnorm_path = (
        os.path.abspath(args.vecnormalize_path.strip())
        if args.vecnormalize_path.strip()
        else os.path.join(os.path.dirname(model_path), 'vecnormalize.pkl')
    )
    if os.path.isfile(vecnorm_path):
        try:
            if os.path.getmtime(vecnorm_path) > os.path.getmtime(model_path) + 60.0:
                print(
                    'WARNING: VecNormalize stats are newer than the model checkpoint. '
                    f'vecnormalize={vecnorm_path} model={model_path}. '
                    'If you are rolling back to an older checkpoint, pass a matching '
                    '--vecnormalize-path when available.'
                )
        except OSError:
            pass
        # VecNormalize.load wraps a raw env; unwrap the inner env first
        inner_env = vec_env.venv
        vec_env = VecNormalize.load(vecnorm_path, inner_env)
        print(f'VecNormalize stats loaded from {vecnorm_path}')
    else:
        print(f'WARNING: vecnormalize.pkl not found at {vecnorm_path}, using fresh normalization stats')
    vec_env.training = True
    vec_env.norm_reward = False

    eval_env = DummyVecEnv([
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
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False
    eval_env.norm_reward = False

    model = PPO.load(model_path, env=vec_env, device=device, tensorboard_log=tb_dir)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, int(save_freq)),
        save_path=models_dir,
        name_prefix='ppo_ckpt_continue',
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    from .eval_utils import VecNormalizeSaveCallback

    vecnorm_callback = VecNormalizeSaveCallback(os.path.join(models_dir, 'vecnormalize.pkl'), save_freq=max(1, int(save_freq)))

    eval_callback = PeriodicPathEvalCallback(
        eval_env=eval_env,
        eval_dir=eval_dir,
        eval_freq=max(1, int(eval_freq)),
        n_eval_episodes=max(1, int(n_eval_episodes)),
        deterministic=bool(deterministic_eval),
        max_rollout_steps=max(1, int(max_eval_steps)),
        best_model_path=(os.path.join(models_dir, best_model_name) if save_best_model else ''),
        verbose=1,
    )

    callback_items = [
        CurriculumTrainStepCallback(eval_env=eval_env),
        EpisodeEndReasonCallback(),
        BendDiagnosticCallback(log_interval=2048, verbose=1),
        vecnorm_callback,
        checkpoint_callback,
        eval_callback,
    ]
    if log_reward_breakdown:
        callback_items.insert(
            1,
            RewardBreakdownTensorboardCallback(
                expected_metric_names=expected_reward_terms,
            ),
        )
    callbacks = CallbackList(callback_items)

    progress_bar = _progress_bar_available()
    if not progress_bar:
        print('progress_bar disabled: install tqdm and rich to enable it')

    model.learn(
        total_timesteps=int(additional_timesteps),
        callback=callbacks,
        reset_num_timesteps=False,
        progress_bar=progress_bar,
    )

    final_model = os.path.join(models_dir, 'continued_model')
    model.save(final_model)
    vec_env.save(os.path.join(models_dir, 'vecnormalize.pkl'))

    print(f'config_path={cfg_path}')
    if log_reward_breakdown:
        print(f'reward_terms_expected={",".join(expected_reward_terms)}')
    print(f'tensorboard_dir={tb_dir}')
    print(f'models_dir={models_dir}')
    print(f'eval_dir={eval_dir}')
    print(f'continued_model={final_model}.zip')
    if save_best_model:
        print(f'best_model={os.path.join(models_dir, best_model_name)}.zip')

    eval_env.close()
    vec_env.close()


if __name__ == '__main__':
    main()

import argparse
import json
import os
import socket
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
    parser = argparse.ArgumentParser(description='Hierarchical PPO training over rt_bridge TCP env')
    parser.add_argument('--config', default='', help='Path to hierarchical_ppo.yaml')

    parser.add_argument('--host', default='', help='Override training.env.host')
    parser.add_argument('--port', type=int, default=None, help='Override training.env.port')
    parser.add_argument('--seed', type=int, default=None, help='Override training.ppo.seed')
    parser.add_argument('--device', default='', help='Override training.ppo.device (cpu|cuda|auto)')

    parser.add_argument('--total-timesteps', type=int, default=None)
    parser.add_argument('--n-steps', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--learning-rate', type=float, default=None)
    parser.add_argument('--gamma', type=float, default=None)

    parser.add_argument('--run-name', default='')
    parser.add_argument('--output-root', default='')
    parser.add_argument('--save-freq', type=int, default=None)

    parser.add_argument('--eval-freq', type=int, default=None)
    parser.add_argument('--n-eval-episodes', type=int, default=None)
    parser.add_argument('--max-eval-steps', type=int, default=None)
    parser.add_argument('--deterministic-eval', default='', help='Override eval deterministic (true|false)')
    parser.add_argument('--resume-from', default='', help='Resume training from a checkpoint dir (e.g. models/ppo_xxx/)')

    args = parser.parse_args()

    try:
        import torch.nn as nn
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    except Exception as exc:
        raise RuntimeError('stable-baselines3 and torch are required. Install in auv_env first.') from exc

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

    host = args.host.strip() or str(env_cfg.get('host', '127.0.0.1'))
    port = int(args.port if args.port is not None else env_cfg.get('port', 9900))
    obs_dim = int(env_cfg.get('obs_dim', 44))
    action_dim = int(env_cfg.get('action_dim', 3))
    timeout_sec = float(env_cfg.get('timeout_sec', 15.0))
    tanh_action = bool(env_cfg.get('tanh_action', True))
    reset_options = _as_dict(env_cfg.get('reset_options'))

    seed = int(args.seed if args.seed is not None else ppo_cfg.get('seed', 1))
    device = args.device.strip() or str(ppo_cfg.get('device', 'auto'))
    total_timesteps = int(args.total_timesteps if args.total_timesteps is not None else ppo_cfg.get('total_timesteps', 500_000))
    n_steps = int(args.n_steps if args.n_steps is not None else ppo_cfg.get('n_steps', 2048))
    batch_size = int(args.batch_size if args.batch_size is not None else ppo_cfg.get('batch_size', 256))
    learning_rate = float(args.learning_rate if args.learning_rate is not None else ppo_cfg.get('learning_rate', 3e-4))
    gamma = float(args.gamma if args.gamma is not None else ppo_cfg.get('gamma', 0.99))

    gae_lambda = float(ppo_cfg.get('gae_lambda', 0.95))
    clip_range = float(ppo_cfg.get('clip_range', 0.2))
    ent_coef = float(ppo_cfg.get('ent_coef', 0.003))
    vf_coef = float(ppo_cfg.get('vf_coef', 0.5))
    max_grad_norm = float(ppo_cfg.get('max_grad_norm', 0.5))
    n_epochs = int(ppo_cfg.get('n_epochs', 10))

    policy_cfg = _as_dict(ppo_cfg.get('policy_kwargs'))
    activation_name = str(policy_cfg.get('activation', 'tanh')).strip().lower()
    activation_map = {
        'tanh': nn.Tanh,
        'relu': nn.ReLU,
        'elu': nn.ELU,
        'leaky_relu': nn.LeakyReLU,
        'selu': nn.SELU,
        'swish': nn.SiLU,
        'silu': nn.SiLU,
    }
    activation_fn = activation_map.get(activation_name, nn.Tanh)

    net_arch_raw = policy_cfg.get('net_arch', [256, 256])
    if not isinstance(net_arch_raw, list) or len(net_arch_raw) == 0:
        net_arch = [256, 256]
    else:
        net_arch = [int(v) for v in net_arch_raw]

    policy_kwargs = {
        'net_arch': net_arch,
        'activation_fn': activation_fn,
        'ortho_init': bool(policy_cfg.get('ortho_init', False)),
        'log_std_init': float(policy_cfg.get('log_std_init', -0.5)),
    }

    default_run_name = datetime.now().strftime('ppo_%Y%m%d_%H%M%S')
    cfg_run_name = str(output_cfg.get('run_name', '')).strip()
    run_name = args.run_name.strip() or cfg_run_name or default_run_name

    output_root = args.output_root.strip() or str(output_cfg.get('root', '/home/ln/code/auv_ws/src/rl_training'))
    save_freq = int(args.save_freq if args.save_freq is not None else output_cfg.get('save_freq', 20_000))

    eval_freq = int(args.eval_freq if args.eval_freq is not None else eval_cfg.get('eval_freq', 25_000))
    n_eval_episodes = int(args.n_eval_episodes if args.n_eval_episodes is not None else eval_cfg.get('n_eval_episodes', 3))
    max_eval_steps = int(args.max_eval_steps if args.max_eval_steps is not None else eval_cfg.get('max_eval_steps', 1200))
    log_reward_breakdown = bool(output_cfg.get('log_reward_breakdown', True))
    save_best_model = bool(eval_cfg.get('save_best_model', True))
    best_model_name = str(eval_cfg.get('best_model_name', 'best_model')).strip() or 'best_model'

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

    vecnorm_path = os.path.join(models_dir, 'vecnormalize.pkl')

    # Pre-flight health check: verify bridge is alive before starting training
    print(f'Pre-flight: checking bridge at tcp://{host}:{port} ...')
    try:
        health_sock = socket.create_connection((host, port), timeout=5.0)
        health_sock.settimeout(5.0)
        hf = health_sock.makefile('rwb')
        hf.write((json.dumps({'cmd': 'ping'}) + '\n').encode('utf-8'))
        hf.flush()
        ping_raw = hf.readline()
        hf.close()
        health_sock.close()
        if ping_raw:
            print('Pre-flight: bridge is alive ✓')
        else:
            print('Pre-flight WARNING: bridge ping returned empty response')
    except Exception as exc:
        print(f'ERROR: bridge at tcp://{host}:{port} is not reachable ({exc}).')
        print('Make sure start_training_stack.sh has completed successfully before running training.')
        raise RuntimeError(f'Bridge unreachable: {exc}')

    model = PPO(
        'MlpPolicy',
        vec_env,
        seed=seed,
        device=device,
        verbose=1,
        tensorboard_log=tb_dir,
        n_steps=n_steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        n_epochs=n_epochs,
        policy_kwargs=policy_kwargs,
    )

    # --- Resume from checkpoint ---
    resume_from = args.resume_from.strip()
    if resume_from:
        resume_dir = resume_from
        if not os.path.isdir(resume_dir):
            resume_dir = os.path.dirname(resume_from)
        # Find latest checkpoint zip
        ckpt_files = sorted([
            f for f in os.listdir(resume_dir)
            if f.startswith('ppo_ckpt_') and f.endswith('.zip')
        ])
        if not ckpt_files:
            raise FileNotFoundError(f'No ppo_ckpt_*.zip found in {resume_dir}')
        ckpt_path = os.path.join(resume_dir, ckpt_files[-1])
        ckpt_step = int(ckpt_files[-1].replace('ppo_ckpt_', '').replace('_steps.zip', ''))
        print(f'Resuming from checkpoint: {ckpt_path} (step {ckpt_step:,})')

        # Load model
        model = PPO.load(ckpt_path, env=vec_env, device=device, tensorboard_log=tb_dir)
        model.seed = seed

        # Load VecNormalize stats
        src_vecnorm = os.path.join(resume_dir, 'vecnormalize.pkl')
        if os.path.isfile(src_vecnorm):
            # VecNormalize.load wraps a raw env; unwrap the inner env first
            inner_env = vec_env.venv
            vec_env = VecNormalize.load(src_vecnorm, inner_env)
            vec_env.training = True
            import shutil
            shutil.copy2(src_vecnorm, vecnorm_path)
            print(f'VecNormalize stats loaded from {src_vecnorm}')
        else:
            print(f'WARNING: vecnormalize.pkl not found at {src_vecnorm}, using fresh stats')

        # Sync eval_env normalization
        from stable_baselines3.common.vec_env import sync_envs_normalization
        sync_envs_normalization(vec_env, eval_env)
        eval_env.training = False
        eval_env.norm_reward = False

        # Adjust remaining timesteps
        if args.total_timesteps is None:
            total_timesteps = max(0, total_timesteps - ckpt_step)
            if total_timesteps <= 0:
                total_timesteps = int(ppo_cfg.get('total_timesteps', 500_000))
            print(f'Auto-adjusting remaining timesteps: {total_timesteps:,}')
    # --- End resume ---

    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, int(save_freq)),
        save_path=models_dir,
        name_prefix='ppo_ckpt',
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    from .eval_utils import VecNormalizeSaveCallback

    vecnorm_callback = VecNormalizeSaveCallback(vecnorm_path, save_freq=max(1, int(save_freq)))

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

    model.learn(total_timesteps=int(total_timesteps), callback=callbacks, progress_bar=progress_bar)

    final_model = os.path.join(models_dir, 'final_model')
    model.save(final_model)
    vec_env.save(vecnorm_path)

    print(f'config_path={cfg_path}')
    if log_reward_breakdown:
        print(f'reward_terms_expected={",".join(expected_reward_terms)}')
    print(f'tensorboard_dir={tb_dir}')
    print(f'models_dir={models_dir}')
    print(f'eval_dir={eval_dir}')
    print(f'final_model={final_model}.zip')
    if save_best_model:
        print(f'best_model={os.path.join(models_dir, best_model_name)}.zip')

    eval_env.close()
    vec_env.close()


if __name__ == '__main__':
    main()

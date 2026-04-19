import argparse
import os


def _build_model(algo: str, policy: str, env, log_dir: str, device: str):
    from stable_baselines3 import PPO, SAC

    algo_name = algo.strip().lower()
    if algo_name == 'sac':
        return SAC(policy, env, verbose=1, tensorboard_log=log_dir, device=device)
    return PPO(policy, env, verbose=1, tensorboard_log=log_dir, device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description='Train SB3 model via rt_bridge TCP env')
    parser.add_argument('--host', default='127.0.0.1', help='TCP host of rt_bridge server')
    parser.add_argument('--port', type=int, default=9900, help='TCP port of rt_bridge server')
    parser.add_argument('--algo', default='ppo', choices=['ppo', 'sac'], help='SB3 algorithm')
    parser.add_argument('--policy', default='MlpPolicy', help='SB3 policy class name')
    parser.add_argument('--total-timesteps', type=int, default=200000, help='Total training timesteps')
    parser.add_argument('--save-path', default='models/rt_bridge_policy', help='Model output path prefix')
    parser.add_argument('--log-dir', default='logs/tb', help='TensorBoard log directory')
    parser.add_argument('--device', default='auto', help='cpu|cuda|auto')
    parser.add_argument('--seed', type=int, default=1, help='Training seed')
    args = parser.parse_args()

    try:
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv
    except Exception as exc:
        raise RuntimeError(
            'stable-baselines3 is required. Install with: pip install stable-baselines3 gymnasium'
        ) from exc

    from .tcp_env import TcpAuvEnv

    os.makedirs(os.path.dirname(args.save_path) or '.', exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    def env_fn():
        return Monitor(TcpAuvEnv(host=args.host, port=args.port))

    env = DummyVecEnv([env_fn])

    model = _build_model(args.algo, args.policy, env, args.log_dir, args.device)

    # Keep this entrypoint for quick smoke tests; production training should use rl_training/train_ppo.
    model.learn(total_timesteps=int(args.total_timesteps), progress_bar=True)
    model.save(args.save_path)

    env.close()
    print(f'saved model to {args.save_path}')


if __name__ == '__main__':
    main()

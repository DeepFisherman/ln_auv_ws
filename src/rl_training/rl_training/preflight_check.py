import argparse
import json
import socket
import sys
from typing import Any, Dict, List, Tuple


def _import_check() -> Tuple[bool, List[str], Dict[str, str]]:
    required = [
        'stable_baselines3',
        'gymnasium',
        'torch',
        'numpy',
        'yaml',
    ]
    missing: List[str] = []
    errors: Dict[str, str] = {}
    for name in required:
        try:
            __import__(name)
        except Exception as exc:
            missing.append(name)
            errors[name] = f'{type(exc).__name__}: {exc}'
    return len(missing) == 0, missing, errors


def _send_tcp(host: str, port: int, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
    with socket.create_connection((host, port), timeout=timeout_sec) as sock:
        sock.settimeout(timeout_sec)
        file_obj = sock.makefile('rwb')
        file_obj.write((json.dumps(payload) + '\n').encode('utf-8'))
        file_obj.flush()
        raw = file_obj.readline()
        if not raw:
            raise RuntimeError('no response from rt_bridge TCP server')
        return json.loads(raw.decode('utf-8').strip())


def main() -> None:
    parser = argparse.ArgumentParser(description='Preflight check for hierarchical PPO training pipeline')
    parser.add_argument('--config', default='', help='Path to hierarchical_ppo.yaml')
    parser.add_argument('--host', default='', help='Override training.env.host')
    parser.add_argument('--port', type=int, default=None, help='Override training.env.port')
    parser.add_argument('--timeout-sec', type=float, default=5.0)
    parser.add_argument('--skip-server-check', action='store_true')
    parser.add_argument('--check-step', action='store_true', help='Also perform reset + single step protocol check')
    args = parser.parse_args()

    from .config_utils import load_hierarchical_config

    cfg = load_hierarchical_config(args.config.strip() or None)
    cfg_path = cfg.get('_resolved_config_path', '')
    training_cfg = cfg.get('training', {}) if isinstance(cfg, dict) else {}
    env_cfg = training_cfg.get('env', {}) if isinstance(training_cfg, dict) else {}

    host = args.host.strip() or str(env_cfg.get('host', '127.0.0.1'))
    port = int(args.port if args.port is not None else env_cfg.get('port', 9900))
    obs_dim = int(env_cfg.get('obs_dim', 21))
    action_dim = int(env_cfg.get('action_dim', 3))

    ok_import, missing, import_errors = _import_check()
    if not ok_import:
        print(f'PRECHECK_FAIL: python={sys.executable}')
        print('PRECHECK_FAIL: missing python deps:', ', '.join(missing))
        for name in missing:
            detail = import_errors.get(name, '')
            if detail:
                print(f'  - {name}: {detail}')
        print('hint: install into your training python environment:')
        print('  pip install torch stable-baselines3 gymnasium')
        sys.exit(2)

    if obs_dim <= 0 or action_dim <= 0:
        print(f'PRECHECK_FAIL: invalid env dims obs_dim/action_dim must be > 0, got {obs_dim}/{action_dim}')
        sys.exit(3)

    if not args.skip_server_check:
        try:
            pong = _send_tcp(host, port, {'cmd': 'ping'}, args.timeout_sec)
        except Exception as exc:
            print(f'PRECHECK_FAIL: TCP ping failed host={host} port={port} err={exc}')
            print('hint: start bridge first, e.g. ros2 launch rt_bridge rt_bridge.launch.py')
            sys.exit(4)

        if not pong.get('ok', False):
            print(f'PRECHECK_FAIL: ping response not ok: {pong}')
            sys.exit(5)

        if args.check_step:
            try:
                rst = _send_tcp(host, port, {'cmd': 'reset'}, args.timeout_sec)
                if not rst.get('ok', False):
                    raise RuntimeError(f'reset failed: {rst}')

                step = _send_tcp(host, port, {'cmd': 'step', 'action': [0.0, 0.0, 0.0]}, args.timeout_sec)
                if not step.get('ok', False):
                    raise RuntimeError(f'step failed: {step}')

                obs = step.get('obs', [])
                if not isinstance(obs, list) or len(obs) != obs_dim:
                    raise RuntimeError(
                        f'obs shape mismatch after step, expected len={obs_dim}, '
                        f'got len={len(obs) if isinstance(obs, list) else -1}'
                    )
            except Exception as exc:
                print(f'PRECHECK_FAIL: reset/step protocol check failed err={exc}')
                sys.exit(6)

    print('PRECHECK_OK')
    print(f'config_path={cfg_path}')
    print(f'host={host} port={port}')
    print(f'env_dims={obs_dim}x{action_dim}')


if __name__ == '__main__':
    main()

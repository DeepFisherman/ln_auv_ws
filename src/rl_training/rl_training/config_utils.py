import os
from typing import Any, Dict, Optional

import yaml


def _candidate_config_paths() -> list:
    paths = []

    env_path = os.environ.get('HIERARCHICAL_PPO_CONFIG', '').strip()
    if env_path:
        paths.append(env_path)

    paths.append('/home/ln/code/auv_ws/src/rt_bridge/config/hierarchical_ppo.yaml')

    try:
        from ament_index_python.packages import get_package_share_directory

        share = get_package_share_directory('rt_bridge')
        paths.append(os.path.join(share, 'config', 'hierarchical_ppo.yaml'))
    except Exception:
        pass

    dedup = []
    seen = set()
    for p in paths:
        ap = os.path.abspath(p)
        if ap not in seen:
            dedup.append(ap)
            seen.add(ap)
    return dedup


def resolve_config_path(config_path: Optional[str] = None) -> str:
    if config_path:
        abs_path = os.path.abspath(config_path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f'config file not found: {abs_path}')
        return abs_path

    for candidate in _candidate_config_paths():
        if os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        'Could not find hierarchical config file. '
        'Pass --config or set HIERARCHICAL_PPO_CONFIG.'
    )


def load_hierarchical_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    path = resolve_config_path(config_path)
    with open(path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict):
        raise ValueError(f'config file does not contain a mapping: {path}')

    if 'rt_bridge_server' not in raw:
        raise ValueError(f'missing top-level key "rt_bridge_server" in {path}')
    if 'training' not in raw:
        raise ValueError(f'missing top-level key "training" in {path}')

    raw['_resolved_config_path'] = path
    return raw

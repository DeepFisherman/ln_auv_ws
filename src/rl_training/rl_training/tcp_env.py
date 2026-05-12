import json
import socket
from typing import Any, Dict, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np


class TcpAuvEnv(gym.Env):
    """Gymnasium environment for rt_bridge TCP server."""

    metadata = {'render_modes': []}

    def __init__(
        self,
        host: str = '127.0.0.1',
        port: int = 9900,
        obs_dim: int = 22,
        action_dim: int = 3,
        timeout_sec: float = 15.0,
        tanh_action: bool = True,
        reset_options: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.host = host
        self.port = int(port)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.timeout_sec = float(timeout_sec)
        self.tanh_action = bool(tanh_action)
        self.reset_options = dict(reset_options or {})
        self._train_step = 0

        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.action_dim,),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )

        self._sock: Optional[socket.socket] = None
        self._file = None
        self._connect()

    def _connect(self) -> None:
        self._close_socket()
        self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_sec)
        self._sock.settimeout(self.timeout_sec)
        self._file = self._sock.makefile('rwb')

    def _close_socket(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def _request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._file is None:
            self._connect()
        assert self._file is not None

        for attempt in range(2):
            try:
                self._file.write((json.dumps(payload) + '\n').encode('utf-8'))
                self._file.flush()
                raw = self._file.readline()
            except (socket.timeout, OSError, AttributeError):
                self._connect()
                try:
                    self._file.write((json.dumps(payload) + '\n').encode('utf-8'))
                    self._file.flush()
                    raw = self._file.readline()
                except (socket.timeout, OSError, AttributeError):
                    raw = b''
                break  # after retry, use whatever we got

            if raw:
                break  # success
            # Empty response on first try — reconnect and retry once
            self._connect()

        if not raw:
            raise RuntimeError(
                'No response from rt_bridge TCP server — bridge process may have crashed. '
                'Check bridge and gzserver logs.'
            )

        response = json.loads(raw.decode('utf-8').strip())
        if not response.get('ok', False):
            raise RuntimeError(f'rt_bridge error: {response}')
        return response

    def check_alive(self) -> bool:
        """Quick check if the bridge is still responding. Returns False without raising."""
        try:
            ping_sock = socket.create_connection((self.host, self.port), timeout=2.0)
            ping_sock.settimeout(2.0)
            pf = ping_sock.makefile('rwb')
            pf.write((json.dumps({'cmd': 'ping'}) + '\n').encode('utf-8'))
            pf.flush()
            raw = pf.readline()
            pf.close()
            ping_sock.close()
            return bool(raw)
        except Exception:
            return False

    def _fit_vector(self, values: Sequence[float], dim: int) -> np.ndarray:
        vec = np.asarray(values, dtype=np.float32).reshape(-1)
        if vec.shape[0] == dim:
            return vec
        if vec.shape[0] > dim:
            return vec[:dim].astype(np.float32)

        out = np.zeros((dim,), dtype=np.float32)
        out[: vec.shape[0]] = vec
        return out

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        payload: Dict[str, Any] = {'cmd': 'reset'}
        if seed is not None:
            payload['seed'] = int(seed)

        merged_options = dict(self.reset_options)
        if options:
            merged_options.update(options)
        merged_options.setdefault('train_step', int(self._train_step))
        payload.update(merged_options)

        response = self._request(payload)
        obs = self._fit_vector(response.get('obs', [0.0] * self.obs_dim), self.obs_dim)
        info = dict(response.get('info', {}))
        return obs, info

    def set_train_step(self, train_step: int) -> None:
        try:
            self._train_step = max(0, int(train_step))
        except Exception:
            self._train_step = 0

    def step(self, action: np.ndarray):
        action_vec = self._fit_vector(action, self.action_dim)
        if self.tanh_action:
            action_vec = np.tanh(action_vec)
        action_vec = np.clip(action_vec, -1.0, 1.0).astype(np.float32)

        response = self._request({'cmd': 'step', 'action': action_vec.tolist()})

        obs = self._fit_vector(response.get('obs', [0.0] * self.obs_dim), self.obs_dim)
        reward = float(response.get('reward', 0.0))
        terminated = bool(response.get('terminated', False))
        truncated = bool(response.get('truncated', False))
        info = dict(response.get('info', {}))

        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self._close_socket()
        super().close()

#!/usr/bin/env bash
set -euo pipefail

WS_ROOT="/home/ln/code/auv_ws"
ROS2_WS="/home/ln/ros2_ws"
DEFAULT_CONFIG="$WS_ROOT/src/rt_bridge/config/hierarchical_ppo.yaml"
RUN_DIR="$WS_ROOT/log/stack_isolated"
PID_FILE="$RUN_DIR/stack_isolated.pids"
META_FILE="$RUN_DIR/stack_isolated.meta"
BRIDGE_PARAMS_FILE="$RUN_DIR/bridge_params.yaml"
GAZEBO_LOG="$RUN_DIR/gazebo_spawn.log"
BRIDGE_LOG="$RUN_DIR/bridge.log"

CONFIG_PATH="$DEFAULT_CONFIG"
NAMESPACE="helix_revolute"
TCP_HOST="0.0.0.0"
TCP_PORT="9900"
GUI="false"
PAUSED="false"
SPAWN_TIMEOUT="120.0"
START_TELEOP="false"
WAIT_GAZEBO_SEC="180"
WAIT_BRIDGE_SEC="60"
FOLLOW_LOGS="false"

# CPU affinity defaults for a 4-core WSL setup:
# - Gazebo: core 0-1
# - Bridge: core 2
GAZEBO_CPUS="0-1"
BRIDGE_CPUS="2"

OVERRIDE_NAMESPACE=0
OVERRIDE_TCP_HOST=0
OVERRIDE_TCP_PORT=0

usage() {
  cat <<'EOF'
Usage: start_sim_bridge_isolated.sh [options]

Options:
  --config <path>              Unified config yaml (default: src/rt_bridge/config/hierarchical_ppo.yaml)
  --namespace <name>           Robot namespace override
  --tcp-host <host>            Bridge TCP bind host override
  --tcp-port <port>            Bridge TCP bind port override
  --gui <true|false>           Gazebo GUI (default: false)
  --paused <true|false>        Start Gazebo paused (default: false)
  --spawn-timeout <sec>        Spawn timeout (default: 120.0)
  --start-teleop <true|false>  Start keyboard teleop (default: false)
  --wait-gazebo-sec <sec>      Wait timeout for Gazebo/spawn readiness (default: 180)
  --wait-bridge-sec <sec>      Wait timeout for bridge readiness (default: 60)
  --gazebo-cpus <list>         CPU list for Gazebo launch process, e.g. 0-1 or 1,2 (default: 0-1)
  --bridge-cpus <list>         CPU list for bridge process, e.g. 2 or 2-3 (default: 2)
  --follow-logs <true|false>   Keep terminal attached and print logs (default: false)
  -h, --help                   Show this help

This script starts (with CPU affinity isolation):
  1) Gazebo + ocean world + helix spawn
  2) rt_bridge server
Then exits after readiness check, leaving stack running in background.

Notes:
  - This script writes pid/meta/log files into log/stack_isolated/
  - Existing start_training_stack.sh is untouched
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --namespace)
      NAMESPACE="$2"
      OVERRIDE_NAMESPACE=1
      shift 2
      ;;
    --tcp-host)
      TCP_HOST="$2"
      OVERRIDE_TCP_HOST=1
      shift 2
      ;;
    --tcp-port)
      TCP_PORT="$2"
      OVERRIDE_TCP_PORT=1
      shift 2
      ;;
    --gui)
      GUI="$2"
      shift 2
      ;;
    --paused)
      PAUSED="$2"
      shift 2
      ;;
    --spawn-timeout)
      SPAWN_TIMEOUT="$2"
      shift 2
      ;;
    --start-teleop)
      START_TELEOP="$2"
      shift 2
      ;;
    --wait-gazebo-sec)
      WAIT_GAZEBO_SEC="$2"
      shift 2
      ;;
    --wait-bridge-sec)
      WAIT_BRIDGE_SEC="$2"
      shift 2
      ;;
    --gazebo-cpus)
      GAZEBO_CPUS="$2"
      shift 2
      ;;
    --bridge-cpus)
      BRIDGE_CPUS="$2"
      shift 2
      ;;
    --follow-logs)
      FOLLOW_LOGS="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[start_sim_bridge_isolated] unknown option: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "[start_sim_bridge_isolated] config file not found: $CONFIG_PATH"
  exit 2
fi

if ! command -v taskset >/dev/null 2>&1; then
  echo "[start_sim_bridge_isolated] taskset not found. Install util-linux first."
  exit 2
fi

mkdir -p "$RUN_DIR"

if [[ -f "$PID_FILE" ]]; then
  source "$PID_FILE"
  if [[ -n "${GAZEBO_PID:-}" ]] && kill -0 "$GAZEBO_PID" 2>/dev/null; then
    echo "[start_sim_bridge_isolated] isolated stack is already running (gazebo pid=$GAZEBO_PID)."
    echo "Kill manually or remove stale pid file: $PID_FILE"
    exit 3
  fi
  if [[ -n "${BRIDGE_PID:-}" ]] && kill -0 "$BRIDGE_PID" 2>/dev/null; then
    echo "[start_sim_bridge_isolated] isolated stack is already running (bridge pid=$BRIDGE_PID)."
    echo "Kill manually or remove stale pid file: $PID_FILE"
    exit 3
  fi
fi

if pgrep -f 'ros2 launch helix_revolute ocean_wave_spawn.launch.py' >/dev/null 2>&1; then
  echo "[start_sim_bridge_isolated] another ocean_wave_spawn launch is already running."
  echo "Use /home/ln/code/auv_ws/scripts/stop_sim_bridge_isolated.sh (or stop your existing stack) first."
  exit 3
fi

if ss -ltnp 2>/dev/null | grep -q ":$TCP_PORT\\b"; then
  echo "[start_sim_bridge_isolated] tcp port $TCP_PORT is already in use."
  echo "Use /home/ln/code/auv_ws/scripts/stop_sim_bridge_isolated.sh (or free the port) first."
  ss -ltnp 2>/dev/null | grep ":$TCP_PORT\\b" || true
  exit 3
fi

set +u
source /opt/ros/foxy/setup.bash
if [[ -f "$ROS2_WS/install/setup.bash" ]]; then
  source "$ROS2_WS/install/setup.bash"
fi
source "$WS_ROOT/install/setup.bash"
set -u

if ! command -v ros2 >/dev/null 2>&1; then
  echo "[start_sim_bridge_isolated] ros2 command not found after sourcing ROS environment"
  exit 4
fi

readarray -t CFG_DEFAULTS < <(
  /usr/bin/python3 - "$CONFIG_PATH" "$BRIDGE_PARAMS_FILE" <<'PY'
import sys
import yaml

config_path = sys.argv[1]
out_path = sys.argv[2]

with open(config_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f) or {}

bridge_cfg = cfg.get('rt_bridge_server', {})
if not isinstance(bridge_cfg, dict):
    raise SystemExit('rt_bridge_server key is missing or invalid')

params = bridge_cfg.get('ros__parameters', {})
if not isinstance(params, dict):
    raise SystemExit('rt_bridge_server.ros__parameters is missing or invalid')

namespace = str(params.get('namespace', 'helix_revolute'))
tcp_host = str(params.get('tcp_host', '0.0.0.0'))
tcp_port = str(int(params.get('tcp_port', 9900)))

with open(out_path, 'w', encoding='utf-8') as out:
    yaml.safe_dump({'rt_bridge_server': bridge_cfg}, out, sort_keys=False)

print(namespace)
print(tcp_host)
print(tcp_port)
PY
)

if [[ ${#CFG_DEFAULTS[@]} -ne 3 ]]; then
  echo "[start_sim_bridge_isolated] failed to parse config defaults from $CONFIG_PATH"
  exit 5
fi

if [[ "$OVERRIDE_NAMESPACE" -eq 0 ]]; then
  NAMESPACE="${CFG_DEFAULTS[0]}"
fi
if [[ "$OVERRIDE_TCP_HOST" -eq 0 ]]; then
  TCP_HOST="${CFG_DEFAULTS[1]}"
fi
if [[ "$OVERRIDE_TCP_PORT" -eq 0 ]]; then
  TCP_PORT="${CFG_DEFAULTS[2]}"
fi

PING_HOST="$TCP_HOST"
if [[ "$PING_HOST" == "0.0.0.0" ]]; then
  PING_HOST="127.0.0.1"
fi

GAZEBO_PID=""
BRIDGE_PID=""
STACK_READY=0
CLEANUP_ENABLED=0

cleanup_on_exit() {
  if [[ "$CLEANUP_ENABLED" -eq 0 ]]; then
    return
  fi

  if [[ "$STACK_READY" -eq 1 ]]; then
    return
  fi

  if [[ -n "$BRIDGE_PID" ]] && kill -0 "$BRIDGE_PID" 2>/dev/null; then
    kill -TERM -- "-$BRIDGE_PID" 2>/dev/null || kill "$BRIDGE_PID" 2>/dev/null || true
    wait "$BRIDGE_PID" 2>/dev/null || true
  fi

  if [[ -n "$GAZEBO_PID" ]] && kill -0 "$GAZEBO_PID" 2>/dev/null; then
    kill -TERM -- "-$GAZEBO_PID" 2>/dev/null || kill "$GAZEBO_PID" 2>/dev/null || true
    wait "$GAZEBO_PID" 2>/dev/null || true
  fi

  rm -f "$BRIDGE_PARAMS_FILE" "$PID_FILE" "$META_FILE" 2>/dev/null || true
}
trap cleanup_on_exit EXIT INT TERM

: > "$GAZEBO_LOG"
: > "$BRIDGE_LOG"

echo "[start_sim_bridge_isolated] launching Gazebo+spawn on CPUs [$GAZEBO_CPUS]..."
CLEANUP_ENABLED=1
setsid taskset -c "$GAZEBO_CPUS" ros2 launch helix_revolute ocean_wave_spawn.launch.py \
  namespace:="$NAMESPACE" \
  gui:="$GUI" \
  paused:="$PAUSED" \
  spawn_timeout:="$SPAWN_TIMEOUT" \
  start_teleop:="$START_TELEOP" >"$GAZEBO_LOG" 2>&1 &
GAZEBO_PID=$!

ODOM_TOPIC="/$NAMESPACE/odom"
POSE_GT_TOPIC="/$NAMESPACE/pose_gt"
for ((i=0; i<WAIT_GAZEBO_SEC; i++)); do
  if ! kill -0 "$GAZEBO_PID" 2>/dev/null; then
    echo "[start_sim_bridge_isolated] gazebo/spawn process exited unexpectedly"
    tail -n 120 "$GAZEBO_LOG" || true
    exit 6
  fi

  if grep -Eiq 'gzserver-.*process has died|spawn_entity.*Spawn service failed|spawn_entity.*unavailable.*GazeboRosFactory' "$GAZEBO_LOG"; then
    echo "[start_sim_bridge_isolated] detected Gazebo startup failure from log; aborting early"
    tail -n 120 "$GAZEBO_LOG" || true
    exit 6
  fi

  TOPICS="$(ros2 topic list 2>/dev/null || true)"
  if printf '%s\n' "$TOPICS" | grep -qx "$ODOM_TOPIC" || printf '%s\n' "$TOPICS" | grep -qx "$POSE_GT_TOPIC"; then
    break
  fi

  if (( i == WAIT_GAZEBO_SEC - 1 )); then
    echo "[start_sim_bridge_isolated] timeout waiting for topic $ODOM_TOPIC or $POSE_GT_TOPIC"
    tail -n 120 "$GAZEBO_LOG" || true
    exit 7
  fi
  sleep 1
done

echo "[start_sim_bridge_isolated] launching bridge on CPUs [$BRIDGE_CPUS]..."
PYTHONPATH="$WS_ROOT/src/rt_bridge:${PYTHONPATH:-}" \
setsid taskset -c "$BRIDGE_CPUS" /usr/bin/python3 -m rt_bridge.bridge_server \
  --ros-args \
  --params-file "$BRIDGE_PARAMS_FILE" \
  -p namespace:="$NAMESPACE" \
  -p tcp_host:="$TCP_HOST" \
  -p tcp_port:="$TCP_PORT" >"$BRIDGE_LOG" 2>&1 &
BRIDGE_PID=$!

for ((i=0; i<WAIT_BRIDGE_SEC; i++)); do
  if ! kill -0 "$BRIDGE_PID" 2>/dev/null; then
    echo "[start_sim_bridge_isolated] bridge process exited unexpectedly"
    tail -n 120 "$BRIDGE_LOG" || true
    exit 8
  fi

  set +e
  /usr/bin/python3 - "$PING_HOST" "$TCP_PORT" <<'PY' >/dev/null 2>&1
import json
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])

with socket.create_connection((host, port), timeout=1.5) as sock:
    sock.settimeout(1.5)
    f = sock.makefile('rwb')
    f.write((json.dumps({'cmd': 'ping'}) + '\n').encode('utf-8'))
    f.flush()
    raw = f.readline()
    if not raw:
        raise RuntimeError('empty response')
    resp = json.loads(raw.decode('utf-8').strip())
    if not resp.get('ok', False):
        raise RuntimeError('bridge not ok')
PY
  PING_RC=$?
  set -e

  if [[ "$PING_RC" -eq 0 ]]; then
    break
  fi

  if (( i == WAIT_BRIDGE_SEC - 1 )); then
    echo "[start_sim_bridge_isolated] timeout waiting bridge tcp ping"
    tail -n 120 "$BRIDGE_LOG" || true
    exit 9
  fi
  sleep 1
done

cat > "$PID_FILE" <<EOF
GAZEBO_PID=$GAZEBO_PID
BRIDGE_PID=$BRIDGE_PID
EOF

cat > "$META_FILE" <<EOF
CONFIG_PATH=$CONFIG_PATH
NAMESPACE=$NAMESPACE
TCP_HOST=$TCP_HOST
TCP_PORT=$TCP_PORT
PING_HOST=$PING_HOST
GAZEBO_CPUS=$GAZEBO_CPUS
BRIDGE_CPUS=$BRIDGE_CPUS
GAZEBO_LOG=$GAZEBO_LOG
BRIDGE_LOG=$BRIDGE_LOG
BRIDGE_PARAMS_FILE=$BRIDGE_PARAMS_FILE
START_TIME=$(date +%F_%H:%M:%S)
EOF

STACK_READY=1

echo "[start_sim_bridge_isolated] stack ready"
echo "  namespace=$NAMESPACE"
echo "  bridge=tcp://$PING_HOST:$TCP_PORT"
echo "  gazebo_cpus=$GAZEBO_CPUS"
echo "  bridge_cpus=$BRIDGE_CPUS"
echo "  gazebo_log=$GAZEBO_LOG"
echo "  bridge_log=$BRIDGE_LOG"

if [[ "$FOLLOW_LOGS" == "true" ]]; then
  echo ""
  echo "[start_sim_bridge_isolated] following logs in current terminal (Ctrl+C to stop viewing, stack keeps running)"
  set +e
  tail -n 60 -F "$GAZEBO_LOG" "$BRIDGE_LOG"
  set -e
fi

#!/usr/bin/env bash
set -euo pipefail

WS_ROOT="/home/ln/code/auv_ws"
RUN_DIR="$WS_ROOT/log/stack"
PID_FILE="$RUN_DIR/stack.pids"
META_FILE="$RUN_DIR/stack.meta"
BRIDGE_PARAMS_FILE="$RUN_DIR/bridge_params.yaml"

if [[ -f "$PID_FILE" ]]; then
  source "$PID_FILE"
else
  echo "[stop_training_stack] no pid file found: $PID_FILE"
  BRIDGE_PID=""
  GAZEBO_PID=""
fi

stop_pid() {
  local pid="$1"
  local name="$2"
  if [[ -z "$pid" ]]; then
    return
  fi
  if kill -0 "$pid" 2>/dev/null; then
    echo "[stop_training_stack] stopping $name pid=$pid"
    kill -TERM -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 0.2
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "[stop_training_stack] force killing $name pid=$pid"
      kill -KILL -- "-$pid" 2>/dev/null || kill -9 "$pid" 2>/dev/null || true
    fi
  fi
}

stop_pid "${BRIDGE_PID:-}" "bridge"
stop_pid "${GAZEBO_PID:-}" "gazebo"

# Fallback cleanup for orphaned processes.
pkill -f 'ros2 launch helix_revolute ocean_wave_spawn.launch.py' 2>/dev/null || true
pkill -f 'gzserver worlds/ocean_waves.world' 2>/dev/null || true
pkill -f 'rt_bridge.bridge_server' 2>/dev/null || true

rm -f "$BRIDGE_PARAMS_FILE" 2>/dev/null || true

rm -f "$PID_FILE" "$META_FILE"
echo "[stop_training_stack] stack stopped (pid-file=${PID_FILE})"

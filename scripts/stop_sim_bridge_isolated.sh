#!/usr/bin/env bash
set -euo pipefail

WS_ROOT="/home/ln/code/auv_ws"
RUN_DIR="$WS_ROOT/log/stack_isolated"
PID_FILE="$RUN_DIR/stack_isolated.pids"
META_FILE="$RUN_DIR/stack_isolated.meta"
BRIDGE_PARAMS_FILE="$RUN_DIR/bridge_params.yaml"

if [[ -f "$PID_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$PID_FILE"
else
  echo "[stop_sim_bridge_isolated] no pid file found: $PID_FILE"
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
    echo "[stop_sim_bridge_isolated] stopping $name pid=$pid"
    kill -TERM -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 25); do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 0.2
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "[stop_sim_bridge_isolated] force killing $name pid=$pid"
      kill -KILL -- "-$pid" 2>/dev/null || kill -9 "$pid" 2>/dev/null || true
    fi
  fi
}

stop_pid "${BRIDGE_PID:-}" "bridge"
stop_pid "${GAZEBO_PID:-}" "gazebo"

# Fallback cleanup for stale/orphaned isolated stack processes
pkill -f 'ros2 launch helix_revolute ocean_wave_spawn.launch.py' 2>/dev/null || true
pkill -f 'gzserver worlds/ocean_waves.world' 2>/dev/null || true
pkill -f 'rt_bridge.bridge_server.*tcp_port:=9900' 2>/dev/null || true
pkill -f 'rt_bridge.bridge_server' 2>/dev/null || true
pkill -f 'uuv_assistants/publish_world_models.py' 2>/dev/null || true
pkill -f 'robot_state_publisher' 2>/dev/null || true
pkill -f 'plankton_global_sim_time' 2>/dev/null || true
pkill -f 'static_transform_publisher .*world world_ned' 2>/dev/null || true

rm -f "$BRIDGE_PARAMS_FILE" "$PID_FILE" "$META_FILE" 2>/dev/null || true

echo "[stop_sim_bridge_isolated] isolated stack stopped"

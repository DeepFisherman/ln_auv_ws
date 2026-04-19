#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config_yaml> [train_ppo_args...]"
  exit 1
fi

CONFIG_PATH="$1"
shift || true

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "[run_hierarchical_training] config not found: $CONFIG_PATH"
  exit 2
fi

WS_ROOT="/home/ln/code/auv_ws"
CONDA_ROOT="/home/ln/Anaconda3/anaconda3"
CONDA_SH="$CONDA_ROOT/etc/profile.d/conda.sh"
CONDA_ENV_NAME="auv_env"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "[run_hierarchical_training] conda init script not found: $CONDA_SH"
  exit 2
fi

cd "$WS_ROOT"

# ROS/conda setup scripts may reference unset vars; relax nounset during sourcing.
set +u
source /opt/ros/foxy/setup.bash
source "$WS_ROOT/install/setup.bash"
ROS_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
ROS_PYTHONPATH="${PYTHONPATH:-}"
source "$CONDA_SH"
conda activate "$CONDA_ENV_NAME"
set -u

# Ensure conda C/C++ runtime libraries are picked before system libraries.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$WS_ROOT/src/rl_training:$WS_ROOT/src/rt_bridge:${PYTHONPATH:-}"

readarray -t HOST_PORT < <(
  python - "$CONFIG_PATH" <<'PY'
import sys
import yaml

cfg_path = sys.argv[1]
with open(cfg_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f) or {}

env_cfg = ((cfg.get('training') or {}).get('env') or {})
print(str(env_cfg.get('host', '127.0.0.1')))
print(str(int(env_cfg.get('port', 9900))))
PY
)

HOST="${HOST_PORT[0]}"
PORT="${HOST_PORT[1]}"

TRAIN_LOG_DIR="$WS_ROOT/log"
mkdir -p "$TRAIN_LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
BRIDGE_LOG="$TRAIN_LOG_DIR/bridge_${STAMP}.log"
PREFLIGHT_LOG="$TRAIN_LOG_DIR/preflight_${STAMP}.log"
ROS_PARAMS_FILE="$TRAIN_LOG_DIR/bridge_params_${STAMP}.yaml"

python - "$CONFIG_PATH" "$ROS_PARAMS_FILE" <<'PY'
import sys
import yaml

src = sys.argv[1]
dst = sys.argv[2]

with open(src, 'r', encoding='utf-8') as f:
  cfg = yaml.safe_load(f) or {}

bridge_cfg = cfg.get('rt_bridge_server', None)
if not isinstance(bridge_cfg, dict):
  raise SystemExit('missing top-level key: rt_bridge_server')

with open(dst, 'w', encoding='utf-8') as f:
  yaml.safe_dump({'rt_bridge_server': bridge_cfg}, f, sort_keys=False)
PY

BRIDGE_PID=""

cleanup() {
  if [[ -n "$BRIDGE_PID" ]] && kill -0 "$BRIDGE_PID" 2>/dev/null; then
    kill "$BRIDGE_PID" 2>/dev/null || true
    wait "$BRIDGE_PID" 2>/dev/null || true
  fi
  rm -f "$ROS_PARAMS_FILE" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

set +e
python -m rl_training.preflight_check \
  --config "$CONFIG_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --timeout-sec 3.0 >"$PREFLIGHT_LOG" 2>&1
PRECHECK_RC=$?
set -e

if [[ $PRECHECK_RC -ne 0 ]]; then
  echo "[run_hierarchical_training] preflight failed before bridge launch (rc=$PRECHECK_RC), try start bridge..."

  PYTHONPATH="$WS_ROOT/src/rt_bridge:${ROS_PYTHONPATH:-}" \
  LD_LIBRARY_PATH="$ROS_LD_LIBRARY_PATH" \
  /usr/bin/python3 -m rt_bridge.bridge_server \
    --ros-args \
    --params-file "$ROS_PARAMS_FILE" \
    -p namespace:=helix_revolute \
    -p tcp_host:=0.0.0.0 \
    -p tcp_port:="$PORT" >"$BRIDGE_LOG" 2>&1 &
  BRIDGE_PID=$!

  READY=0
  for _ in $(seq 1 35); do
    set +e
    python -m rl_training.preflight_check \
      --config "$CONFIG_PATH" \
      --host "$HOST" \
      --port "$PORT" \
      --timeout-sec 3.0 >"$PREFLIGHT_LOG" 2>&1
    PRECHECK_RC=$?
    set -e

    if [[ $PRECHECK_RC -eq 0 ]]; then
      READY=1
      break
    fi

    if [[ -n "$BRIDGE_PID" ]] && ! kill -0 "$BRIDGE_PID" 2>/dev/null; then
      echo "[run_hierarchical_training] bridge exited unexpectedly; log=$BRIDGE_LOG"
      tail -n 120 "$BRIDGE_LOG" || true
      exit 4
    fi

    sleep 1
  done

  if [[ $READY -ne 1 ]]; then
    echo "[run_hierarchical_training] bridge preflight timeout/failure; preflight_log=$PREFLIGHT_LOG bridge_log=$BRIDGE_LOG"
    tail -n 120 "$PREFLIGHT_LOG" || true
    tail -n 120 "$BRIDGE_LOG" || true
    exit 4
  fi
fi

echo "[run_hierarchical_training] preflight passed (host=$HOST port=$PORT)"

python -m rl_training.train_ppo \
  --config "$CONFIG_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  "$@"

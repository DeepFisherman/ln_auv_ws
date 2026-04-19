#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <model_zip_path> [eval_model_args...]"
  echo "Example:"
  echo "  $0 /home/ln/code/auv_ws/src/rl_training/models/ppo_xxx/best_model.zip --n-eval-episodes 5"
  exit 1
fi

MODEL_PATH="$1"
shift || true

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "[eval_model] model file not found: $MODEL_PATH"
  exit 2
fi

WS_ROOT="/home/ln/code/auv_ws"
CONDA_ROOT="/home/ln/Anaconda3/anaconda3"
CONDA_SH="$CONDA_ROOT/etc/profile.d/conda.sh"
CONDA_ENV_NAME="auv_env"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "[eval_model] conda init script not found: $CONDA_SH"
  exit 2
fi

cd "$WS_ROOT"

set +u
source /opt/ros/foxy/setup.bash
source /home/ln/ros2_ws/install/setup.bash
source "$WS_ROOT/install/setup.bash"
source "$CONDA_SH"
conda activate "$CONDA_ENV_NAME"
set -u

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$WS_ROOT/src/rl_training:$WS_ROOT/src/rt_bridge:${PYTHONPATH:-}"

DEFAULT_CONFIG="${HIERARCHICAL_PPO_CONFIG:-$WS_ROOT/hierarchical_ppo.yaml}"
HAS_CONFIG_ARG=0
for arg in "$@"; do
  if [[ "$arg" == "--config" ]] || [[ "$arg" == --config=* ]]; then
    HAS_CONFIG_ARG=1
    break
  fi
done

CMD=(python -m rl_training.eval_model --model-path "$MODEL_PATH")
if [[ $HAS_CONFIG_ARG -eq 0 ]] && [[ -f "$DEFAULT_CONFIG" ]]; then
  CMD+=(--config "$DEFAULT_CONFIG")
fi
CMD+=("$@")

"${CMD[@]}"

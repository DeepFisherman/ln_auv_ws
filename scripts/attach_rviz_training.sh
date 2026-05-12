#!/usr/bin/env bash
set -euo pipefail

WS_ROOT="/home/ln/code/auv_ws"
ROS2_WS="/home/ln/ros2_ws"
NAMESPACE="helix_revolute"
RVIZ_CONFIG="$WS_ROOT/src/helix_revolute/config/helix_display.rviz"

usage() {
  cat <<'EOF'
Usage: attach_rviz_training.sh [options]

Options:
  --namespace <name>      Robot namespace (default: helix_revolute)
  --rviz-config <path>    RViz config file path
  -h, --help              Show this help

This command does not touch training/simulation processes.
It only launches an RViz2 client attached to the running ROS graph.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --namespace)
      NAMESPACE="$2"
      shift 2
      ;;
    --rviz-config)
      RVIZ_CONFIG="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[attach_rviz_training] unknown option: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ ! -f "$RVIZ_CONFIG" ]]; then
  echo "[attach_rviz_training] rviz config not found: $RVIZ_CONFIG"
  exit 2
fi

set +u
source /opt/ros/foxy/setup.bash
if [[ -f "$ROS2_WS/install/setup.bash" ]]; then
  source "$ROS2_WS/install/setup.bash"
fi
if [[ -f "$WS_ROOT/install/setup.bash" ]]; then
  source "$WS_ROOT/install/setup.bash"
fi
set -u

RUNTIME_CONFIG="$RVIZ_CONFIG"
TMP_CONFIG=""
if [[ "$NAMESPACE" != "helix_revolute" ]]; then
  TMP_CONFIG="$(mktemp /tmp/helix_display_${NAMESPACE}_XXXX.rviz)"
  sed "s#/helix_revolute/#/${NAMESPACE}/#g" "$RVIZ_CONFIG" > "$TMP_CONFIG"
  RUNTIME_CONFIG="$TMP_CONFIG"
  trap 'rm -f "$TMP_CONFIG"' EXIT
fi

echo "[attach_rviz_training] launching rviz2 with use_sim_time=true"
echo "[attach_rviz_training] namespace=$NAMESPACE"
echo "[attach_rviz_training] config=$RUNTIME_CONFIG"

exec ros2 run rviz2 rviz2 -d "$RUNTIME_CONFIG" --ros-args -p use_sim_time:=true

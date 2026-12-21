#!/usr/bin/env bash
# 在连接相机的 Mac 终端手动运行，然后将本机 TCP 端口转发到推理服务器。
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export CAMERA_STATE_DIR="${CAMERA_STATE_DIR:-$PROJECT_DIR/data/mac_camera}"
mkdir -p "$CAMERA_STATE_DIR"
exec "${CAMERA_PYTHON:-python3}" -u "$PROJECT_DIR/src/affordance_jev/realtime/mac_host/mac_camera.py" "$@"

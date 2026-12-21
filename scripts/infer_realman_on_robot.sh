#!/usr/bin/env bash
# 在 Orin 上手动运行。推理使用两个项目 Conda 环境，ROS 2 订阅单独使用系统 Python。
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/realman_env.sh"
exec bash scripts/infer_realtime_remote_sam3_evidence.sh --realman-local --profile orin --web-host 127.0.0.1 "$@"

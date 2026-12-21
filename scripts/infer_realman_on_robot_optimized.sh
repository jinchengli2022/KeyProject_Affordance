#!/usr/bin/env bash
# 机器人本机推理，使用 Orin 优化配置。
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../src/launch/realman_env.sh"
start_realman_inference orin "$@"

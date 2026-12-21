#!/usr/bin/env bash
# 机器人本机推理，使用优化前的原始配置。
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../src/launch/realman_env.sh"
start_realman_inference standard "$@"

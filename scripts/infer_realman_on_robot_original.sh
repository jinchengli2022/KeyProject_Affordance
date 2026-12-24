#!/usr/bin/env bash
# 机器人本机推理，使用优化前的原始配置。
set -euo pipefail
exec /usr/bin/python3 "$(dirname -- "${BASH_SOURCE[0]}")/../src/launch/realman_service.py" standard "$@"

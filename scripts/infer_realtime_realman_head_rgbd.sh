#!/usr/bin/env bash
# 手动启动 RealMan 头部 RGB-D、功能识别与 3D 点云网页。
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$script_dir" == /home/realman/ssd/ljc/* || -d "$script_dir/../.runtime/envs" ]]; then
  exec bash "$script_dir/infer_realman_on_robot_optimized.sh" "$@"
fi
exec bash "$script_dir/../src/launch/realtime.sh" --realman-head "$@"

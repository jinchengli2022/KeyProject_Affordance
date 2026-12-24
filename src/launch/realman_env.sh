#!/usr/bin/env bash
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then set -euo pipefail; fi
# 在机器人入口的子 shell 中加载，所有环境和缓存均与登录环境隔离。
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$project"
root="$project/.runtime"
if [[ -d "$root/envs" ]]; then
  # Triton records absolute paths. A staged checkout can link the formal runtime.
  root="$(cd -- "$root" && pwd -P)"
  export CUDA_HOME="$root/cuda-12.6"
elif [[ "$project" == /home/realman/ssd/ljc/* ]]; then
  root=/home/realman/ssd/ljc
  export CUDA_HOME=/usr/local/cuda
else
  echo "缺少机器人推理环境 $root/envs，请按部署说明准备。" >&2
  exit 1
fi
export AFFORDANCE_RUNTIME="$root" HOME="$root/home" TMPDIR="$root/tmp" CONDA_ROOT="$root"
export XDG_CACHE_HOME="$HOME/.cache" CUDA_CACHE_PATH="$HOME/.nv/ComputeCache"
export HF_HOME="$XDG_CACHE_HOME/huggingface" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:/usr/local/cuda/lib64" PATH="$CUDA_HOME/bin:/usr/bin:/bin"
export CPATH="$root/cuda-include"
mkdir -p "$HOME" "$TMPDIR"
export PYTHONPATH="$project/src" PYTHONUTF8=1

start_realman_inference() {
  export AFFORDANCE_ROBOT_PROFILE="$1"
  shift
  exec "${PARTGLEE_PYTHON:-$CONDA_ROOT/envs/partglee/bin/python}" -m affordance_jev.realtime.robot "$@"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  start_realman_inference "$@"
fi

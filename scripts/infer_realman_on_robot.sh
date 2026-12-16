#!/usr/bin/env bash
# 在 Orin 上手动运行。推理使用两个项目 Conda 环境，ROS 2 订阅单独使用系统 Python。
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
root=/home/realman/ssd/ljc
[[ "$project" == "$root/"* ]] || { echo "请从 $root 下的机器人项目运行本脚本。" >&2; exit 1; }
cd "$project"
export HOME="$root/home" TMPDIR="$root/tmp" CONDA_ROOT="$root"
export XDG_CACHE_HOME="$HOME/.cache" CUDA_CACHE_PATH="$HOME/.nv/ComputeCache"
export HF_HOME="$XDG_CACHE_HOME/huggingface" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64" PATH="$CUDA_HOME/bin:/usr/bin:/bin"
export CPATH="$root/cuda-include"
mkdir -p "$HOME" "$TMPDIR"
exec bash scripts/infer_realtime_remote_sam3_evidence.sh --realman-local --web-host 127.0.0.1 "$@"

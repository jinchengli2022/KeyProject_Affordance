# 由机器人入口在子 shell 中加载。环境变量只作用于当前进程及其子进程。
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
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
export PYTHONPATH="$project/src" PYTHONUTF8=1

start_realman_inference() {
  export AFFORDANCE_ROBOT_PROFILE="$1"
  shift
  exec bash "$project/src/launch/realtime.sh" --realman-local --web-host 127.0.0.1 "$@"
}

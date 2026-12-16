#!/usr/bin/env bash
# 手动启动。连接配置可通过下列环境变量或命令行参数覆盖。
# RealMan 冰箱门直出：--realman-head --direct-object --object "refrigerator door"
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
PARTGLEE_PYTHON="${PARTGLEE_PYTHON:-$CONDA_ROOT/envs/partglee/bin/python}"
VALEN_PYTHON="${VALEN_PYTHON:-$CONDA_ROOT/envs/valen-4b-sft/bin/python}"
export PYTHONPATH="$PROJECT_DIR/src" PYTHONUTF8=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
exec "$PARTGLEE_PYTHON" -m affordance_jev.realtime \
  --partglee-python "$PARTGLEE_PYTHON" --valen-python "$VALEN_PYTHON" \
  --sam3-python "${SAM3_PYTHON:-$VALEN_PYTHON}" --sam3-model "${SAM3_MODEL:-$PROJECT_DIR/model/sam3}" \
  --serial "${CAMERA_SERIAL-230322270869}" "$@"

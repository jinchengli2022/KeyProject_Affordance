# 可供性识别 Python API

使用本地模型处理单帧 RGB 或已对齐的 RGB-D。默认按 SAM 3、PartGLEE、Valen-4B 的顺序定位物体、分割部件、判断操作区域。调用时无需连接相机、ROS 2 或 8804 网页。

## 单次调用

从项目根目录运行，或将项目根目录加入外部程序的 `PYTHONPATH`。调用方需安装 NumPy 和 Pillow。推理使用项目既有的两个 Conda 环境和本地模型权重，安装方法见[部署说明](../doc/setup.md)。

```bash
export PYTHONPATH="/home/ljc/code/KeyProjcet_Affordance${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=3
```

将 `rgb.jpg` 换成输入图片的路径。若用 OpenCV 读图，先将 BGR 转为 RGB。

```python
from API import infer

result = infer("rgb.jpg", "bottle", "grasp")
result["overlay"].save("bottle.png")
print(result["mask"].sum(), result["timing"])
```

`infer()` 每次加载模型，在返回结果或异常退出时释放模型进程。首次启动需要加载权重和预热。若网页已占用同一张显卡，请选择另一张空闲卡或错开运行，两者各自加载模型。

## 选择前景模型

默认使用 SAM 3。在机器人上对瓶子、杯子等已验证场景可以试用 YOLOE-11L。两种模式复用相同的部件和功能判断流程。模型文件与复测条件见[部署说明](../doc/setup.md#yoloe-前景与冰箱门直出)。

```python
from API import Affordance

with Affordance(profile="orin", foreground="yoloe") as model:
    result = model.predict("rgb.jpg", "bottle", "grasp")
    doors = model.predict("rgb.jpg", "refrigerator door", direct_object=True)
    print(result["timing"], len(doors["instance_masks"]))
```

单次调用也可以传 `infer("rgb.jpg", "bottle", "grasp", profile="orin", foreground="yoloe")`。YOLOE 直出 `refrigerator door` 时先定位冰箱，再在裁剪区域内查询门面，不保证实例数量。

## 在机器人上复用 Orin 加速配置

在机器人项目根目录启动 Python，使用 `Affordance(profile="orin")` 保持模型常驻。间歇调用可额外传入 `keep_warm=True`，代价是增加待机功耗。Python API 默认使用 `standard`。两种配置的输入分辨率、提示词和部件分配有差异，详见[部署说明](../doc/setup.md#orin-推理速度与配置切换)。

```bash
(
  source src/launch/realman_env.sh
  "$CONDA_ROOT/envs/partglee/bin/python" - <<'PY'
from pathlib import Path
from API import Affordance

frames = Path("data/runs/20261217_orin_speed/frames")
with Affordance(profile="orin") as model:
    for path in sorted(frames.glob("*.jpg")):
        result = model.predict(path, "bottle", "grasp")
        print(path.name, result["seconds"], result["mask"].sum())
PY
)
```

## 连续调用与三维坐标

使用 `with Affordance() as model` 复用模型，按顺序调用 `predict()`。两个入口的推理参数和返回值相同。下面的示例读取这次汇报在服务器上保留的 RealMan 帧，其他机器可替换为自己的 RGB、深度图和内参。

```python
import json
from pathlib import Path

import numpy as np
from API import Affordance

frame = Path("data/runs/20261216_realman_4090/2145")
meta = json.loads((frame / "result.json").read_text())["camera"]
k = meta["camera"]["color_info"]["k"]

with Affordance() as model:
    for name, action in [("fridge", "open"), ("bottle", "grasp"), ("cup", "grasp")]:
        result = model.predict(
            frame / "rgb.jpg", name, action,
            depth=frame / "depth.png", intrinsics=k,
            depth_scale=meta["depth_unit_m"],
        )
        result["overlay"].save(f"{name}.png")
        np.save(f"{name}_xyz.npy", result["xyz"])
```

| 参数 | 约定 |
| --- | --- |
| `rgb` | 文件路径、PIL 图像或 H×W×3 的 RGB uint8 数组 |
| `object_name`、`action` | 物体名和操作名，例如 `cup`、`grasp` |
| `depth`、`intrinsics` | 可选，须成对传入。深度为对齐至 RGB 的同帧单通道图像路径、PIL 图像或 H×W 数组。内参为校正后针孔相机的 3×3 矩阵 K 或按行展开的 9 个数 |
| `depth_scale` | 每个深度单位对应的米数。毫米图用默认值 0.001，米制数组用 1.0 |
| `direct_object` | 默认 `False`。传 `True` 时仅运行所选前景模型的目标分割，可省略操作名 |

返回字典中的 `mask` 是与 RGB 对齐的 H×W 布尔数组，未检出时全为 False。`overlay` 是标出区域的 RGB PIL 图像。`xyz` 是 N×3 的 float32 数组，单位为米，坐标轴向右、向下、向前。只投影掩膜内有限且大于零的实测深度，不做网页预览的去噪或插值。无有效深度时形状为 (0, 3)，未提供深度时返回 None。

`seconds` 是单帧推理时间，单位为秒，不含启动、读图、叠加绘图和点云投影。`timing` 中的 `foreground`、`parts`、`functions` 分别是前景模型、PartGLEE、Valen-4B 的耗时，跳过的阶段为 0。`result_mode` 区分 `functional`、`sam3_direct` 和 `yoloe_direct`。例如 `infer("rgb.jpg", "refrigerator door", direct_object=True)` 在 `instance_masks` 中返回各门面实例，在 `mask` 中返回它们的并集。功能模式的 `instance_masks` 为空。

## 运行环境

GPU 由调用方的 `CUDA_VISIBLE_DEVICES` 选择。默认使用 Conda 下的 `partglee` 和 `valen-4b-sft`，也可按原启动脚本设置 `CONDA_ROOT`、`PARTGLEE_PYTHON`、`VALEN_PYTHON`、`SAM3_PYTHON`、`SAM3_MODEL` 和 `YOLOE_MODEL`。模型日志写入 `data/runs/api-*/logs/`。项目的 `data/` 与 `model/` 默认不随 Git 分发。

# 可供性识别 HTTP 与 Python API

## 机器人 HTTP 接口

在机器人 Ubuntu 本机运行。网页控制台使用 `127.0.0.1:8804`，程序调用使用 `127.0.0.1:8805`，两个端口由同一个常驻进程管理，共用模型、推理队列及查询历史。HTTP 按物体指定腕部相机，网页单次推理独立选相机。启动方式见[机器人实时调用](#机器人实时调用)。

```bash
curl -sS http://127.0.0.1:8805/api/v1/health
curl -fsS http://127.0.0.1:8805/api/v1/affordance \
  -H 'Content-Type: application/json' -d '{"object":"cup"}' -o result.json
```

每次向 `POST /api/v1/affordance` 发送一个仅含 `object` 的 JSON 对象，服务自动选相机和提示词。收到请求后锁定对应相机的同步 RGB-D，等待推理完成后一次返回 JSON。可使用中英文名称。

| 请求示例 | 英文名称 | 实际相机 | 模型提示词 | 识别方式 |
| --- | --- | --- | --- | --- |
| `{"object":"冰箱"}` | `fridge` | 左腕 | `dark vertical gap on white surface` | 冰箱门缝直出 |
| `{"object":"牛奶瓶"}` | `bottle` | 左腕 | `bottle`、`bottle cap` | `grasp` 瓶身区域 |
| `{"object":"水杯"}` | `cup` | 右腕 | `cup` | `grasp` 抓取区域 |

旧名称 `杯子`、`milk bottle`、`refrigerator` 仍可用。请将白色冰箱门与箱体间的竖缝对准左腕夹爪上方。8804 选择“左腕 → 冰箱门缝 → 单次推理”与 HTTP 冰箱请求使用同一规则。“冰箱门直出”仍用于整扇门。

原版和优化版的 SAM 3 仅对左腕门缝直出使用 0.45 的候选分数阈值。模型在整帧检索，服务按当前夹爪的固定成像位置筛选，只保留范围内得分最高的一条。叠加图、掩膜和点云均来自该实例。没有合格候选时返回 HTTP 200、`detected=false` 和形状为 `[0, 6]` 的空点云。查询历史区分无候选与位置不符，详情的 `foreground_decisions` 记录分数、位置和选择结果。左腕相机安装位置或画面裁切变化后需复核筛选范围。头部、右腕、离线单图和 YOLOE 不使用该规则。

默认 SAM 3 的 `bottle / grasp` 使用同一帧的视觉特征分割整瓶和瓶盖，从选中的瓶子中扣除匹配的瓶盖。瓶盖过半像素须落在目标瓶内，且与它的重叠量须唯一最大。没有匹配瓶盖时返回 HTTP 200、`detected=false` 和空点云，8804 的历史记录显示原因。结果保留 `object=bottle`、`action=grasp`、`result_mode=functional`。瓶身区域可以包含瓶颈和瓶底，不代表已求得夹爪位姿。网页手动查询和离线 Python 的相同任务遵循此规则。物体直出仍可查看含盖的整瓶，YOLOE 保留原部件判断流程。

`GET /api/v1/health` 的 `api_cameras` 给出三类任务的相机映射。`camera` 与 `camera_state` 表示网页手动选择及其状态，实际 HTTP 查询的相机以本次响应的 `camera` 为准。`ready` 表示模型已加载且订阅进程没有报告异常。`busy` 表示正在采集、排队或推理。健康检查不触发相机采集，不能保证下次取帧成功。

调用方无需安装项目，以下示例只依赖 NumPy 和 Pillow。

```python
import base64
import io
import json
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

request = Request("http://127.0.0.1:8805/api/v1/affordance",
                  data=json.dumps({"object": "水杯"}).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=120) as response:
    result = json.load(response)

rgb = np.array(Image.open(io.BytesIO(base64.b64decode(result["rgb"]["data"]))).convert("RGB"))
cloud = result["point_cloud"]
points = np.frombuffer(base64.b64decode(cloud["data"]), dtype="<f4").reshape(cloud["shape"])
print(result["history_key"], result["camera"], cloud["frame_id"], result["detected"], rgb.shape, points.shape)
```

| 字段 | 含义 |
| --- | --- |
| `success`、`detected` | 成功处理为 true。detected 表示有目标区域掩膜，区域内可能没有有效深度。 |
| `requested_object`、`history_key` | 调用方提供的名称及 8804 历史记录编号。历史写入失败时编号为 null。 |
| `object`、`action`、`result_mode` | 实际提示词、操作与模式。冰箱门缝直出时 action 为 null。 |
| `camera`、`sequence` | 实际相机和本次服务中的帧号。 |
| `requested_ns`、`color_stamp_ns`、`depth_stamp_ns` | 请求、彩色图和深度图的机器人时间戳，单位为纳秒。 |
| `inference_time` | 模型推理秒数，不含取帧、排队和数据传输。 |
| `rgb` | `encoding=jpeg`，包含 width、height 和 Base64 编码的 data。解码后为与网页一致的叠加图。 |
| `point_cloud` | `encoding=float32_le`，data 为 Base64 编码的连续小端 float32 数组。shape 为 `[N,6]`，fields 为 `[x,y,z,r,g,b]`。相机光学坐标以米计，原色 RGB 为 0–255。空点云形状为 `[0,6]`。 |

在 8804 打开“查询历史 → 最近查询 → API”，可按物体、相机或响应中的 `history_key` 搜索。选中记录后可查看同帧叠加图、原图和掩膜，点击“下载 API 结果（含点云）”用该帧保存的数据重建 JSON，无需重新取帧或推理。此功能适用于更新后完成的 API 查询，空掩膜也可查到。网页的手动相机、表单和当前图像不受 API 请求影响。

调用方应根据响应的 `camera` 和 `point_cloud.frame_id` 选择坐标变换。

| camera | 来源 | 本机实测点云坐标系 |
| --- | --- | --- |
| `left_wrist` | 左腕 | `left_arm_wide_cam_depth_optical_frame` |
| `right_wrist` | 右腕 | `right_arm_wide_cam_depth_optical_frame` |

失败时按 HTTP 状态码处理，JSON 的 `error` 给出原因。参数无效为 400，缺少 JSON 类型为 415，模型未就绪为 503，10 秒内没取得同步帧为 504。无目标仍返回 HTTP 200、叠加图和空点云。8805 不提供网页、历史、日志或控制接口。自定义程序端口可在启动时传 `--api-port`，Python 封装通过 `AFFORDANCE_API_PORT` 指定相同端口。

## 机器人实时调用

在机器人项目根目录执行一次 `start`。原版和优化版共用一个用户级 systemd 服务。退出 SSH 或 Python 后模型继续驻留，机器重启后需手动启动。无需 sudo。

```bash
cd ~/ke2/affordance
bash scripts/infer_realman_on_robot_optimized.sh start
bash scripts/infer_realman_on_robot_optimized.sh status
```

等 `status` 显示模型就绪、相机按需待命或已收到图像后，在机器人上运行以下 Python 代码。调用方只需 NumPy、Pillow，在其他目录可将 `~/ke2/affordance` 加入 `PYTHONPATH`。

```python
from API import get_affordance

rgb, point_cloud = get_affordance(object="杯子")
print(rgb.shape, point_cloud.shape)
```

唯一输入 `object` 是物体名称字符串。每次调用只发一次请求，返回两个同帧的 NumPy 数组。

| 返回顺序 | 类型与形状 | 内容 |
| --- | --- | --- |
| 1. `rgb` | `uint8`，`(H, W, 3)` | 对应本次查询的网页结果图。原始画面上叠加区域染色，通道顺序为 RGB。冰箱门缝保留实例分色和编号。 |
| 2. `point_cloud` | `float32`，`(N, 6)` | 对应网页勾选“仅显示可供性区域”或“仅显示物体实例”后下载的实测点。每行是 `[X, Y, Z, R, G, B]`。 |

前三列为相机光学坐标，单位米，X 向右、Y 向下、Z 向前。后三列为采集图像的原色，数值 0–255。点云按像素行序排列，逐实例剔除无效深度、离群点和孤立点，不包含“稠密预览”估算的点。多扇门合并成一个点云。未识别到目标时仍返回结果图，点云形状为 `(0, 6)`。区域内没有可用深度时也会得到空点云。

以下代码直接使用上一次调用的结果。

```python
import numpy as np
from PIL import Image

Image.fromarray(rgb).save("result.png")
np.save("point_cloud.npy", point_cloud)
xyz = point_cloud[:, :3]                       # 米
colors = point_cloud[:, 3:].astype(np.uint8)  # RGB
```

两种 Python 封装遵循[相同的物体与相机映射](#机器人-http-接口)。

机器人本机的模型与 ROS 2 进程常驻。相机显示“按需待命”时，可直接点击“单次推理”或调用 API。查看状态、历史或同帧结果不会取新图。每次点击“单次推理”或调用 API 取一对同步 RGB-D。同一相机的并发请求可共享满足各自时间条件的同一帧，不同相机分开采集。连续 3 秒没有取帧请求时会解除本项目的图像和内参订阅，下次取帧可能需要等待 ROS 2 重新连接。待命状态不表示相机硬件已经过检查。

服务在接到请求后，取首对 RGB 和深度采集时间均不早于请求的同步帧，先固定帧再排队推理。相机传输和采样间隔会带来等待，10 秒内无符合条件的配对帧会抛出 `TimeoutError`。网页和 Python 共用模型和查询队列。网页填好物体与操作，直接点击“单次推理”即可按当前表单识别。API 仍只传 `object`，不改变网页设置、当前输入和结果。

在“查询历史 → 最近查询”按“网页手动”或“API”筛选，各保留最近 100 条。API 新结果会加入打开的列表，当前回看的图像保持不变。

### 从旧版字典迁移

`get_affordance(object)` 改为直接解包两个数组。旧代码若使用 `result["mask"]`、`result["xyz"]` 等字段，请改用 `get_affordance_details(object)`。两个入口各自发起一次新查询。要保留同一帧，只选其中一个调用。

```python
from API import get_affordance_details

result = get_affordance_details(object="牛奶瓶")
print(result["sequence"], result["mask"].sum(), result["xyz"].shape)
```

详细字典的 `rgb` 是原图，`overlay` 是网页叠加图（PIL），`xyz` 是未做网页去噪的有效区域坐标（N×3，米）。另有 `depth`、`intrinsics`、`depth_scale`、`mask`、`instance_masks`、`object`、`action`、`result_mode`、`frame_id` 和时序信息。时间戳 `requested_ns`、`color_stamp_ns`、`depth_stamp_ns` 取自机器人时钟，`seconds` 仅为推理耗时。

两个 Python 函数的参数与返回类型保留。底层已从 `8804/api/affordance` 迁至 `8805/api/v1/affordance`。直接调用旧 URL 的程序需更新地址。详细字典客户端在同一新端点发送 `Accept: application/zip` 获取原始数据包。已导入旧模块的进程需重启以加载新客户端。

### 停止服务

```bash
bash scripts/infer_realman_on_robot_optimized.sh stop
```

服务仅在网页点击“单次推理”或收到 API 请求时识别。重复 `start` 沿用已有配置。切换到原版时先停止优化版，再把脚本名换为 `infer_realman_on_robot_original.sh`。模型就绪且相机待命或近期已收到图像时，`status` 返回 0。模型加载、等待取帧或采集异常时返回 1，服务已停止时返回 3。可用 `journalctl --user-unit=realman-affordance.service -n 40` 查看启动日志。

## 离线图片调用

离线入口 `infer()` 和 `Affordance.predict()` 仍返回字典。使用本地模型处理单帧 RGB 或已对齐的 RGB-D。默认 SAM 3 的 `bottle / grasp` 只执行整瓶减瓶盖，其余常规功能任务按 SAM 3、PartGLEE、Valen-4B 的顺序定位物体、分割部件、判断操作区域。调用时无需连接相机、ROS 2 或 8804 网页。

### 单次调用

从项目根目录运行，或将项目根目录加入外部程序的 `PYTHONPATH`。调用方需安装 NumPy 和 Pillow。推理使用项目既有的两个 Conda 环境和本地模型权重，安装方法见[部署说明](https://github.com/jinchengli2022/KeyProject_Affordance/blob/server/doc/setup.md)。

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

默认使用 SAM 3。在机器人上对瓶子、杯子等已验证场景可以试用 YOLOE-11L。两种模式复用相同的部件和功能判断流程。模型文件与复测条件见[部署说明](https://github.com/jinchengli2022/KeyProject_Affordance/blob/server/doc/setup.md#yoloe-前景与冰箱门直出)。

```python
from API import Affordance

with Affordance(profile="orin", foreground="yoloe") as model:
    result = model.predict("rgb.jpg", "bottle", "grasp")
    doors = model.predict("rgb.jpg", "refrigerator door", direct_object=True)
    print(result["timing"], len(doors["instance_masks"]))
```

单次调用也可以传 `infer("rgb.jpg", "bottle", "grasp", profile="orin", foreground="yoloe")`。YOLOE 直出 `refrigerator door` 时先定位冰箱，再在裁剪区域内查询门面，不保证实例数量。

## 在机器人上复用 Orin 加速配置

在机器人项目根目录启动 Python，使用 `Affordance(profile="orin")` 保持模型常驻。间歇调用可额外传入 `keep_warm=True`，代价是增加待机功耗。Python API 默认使用 `standard`。两种配置的输入分辨率、提示词和部件分配有差异，详见[部署说明](https://github.com/jinchengli2022/KeyProject_Affordance/blob/server/doc/setup.md#orin-推理速度与配置切换)。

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

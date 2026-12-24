# RealMan Orin 本机推理

## 常驻服务与单参数 Python 接口

在机器人项目根目录执行一次 `start`。原版和优化版共用一个用户级 systemd 服务。退出 SSH 或 Python 后模型继续驻留，机器重启后需手动启动。无需 sudo。

```bash
cd ~/ke2/affordance
bash scripts/infer_realman_on_robot_optimized.sh start
bash scripts/infer_realman_on_robot_optimized.sh status
```

等 `status` 显示模型就绪、相机按需待命或已收到图像后，在机器人上运行以下 Python 代码。调用方只需 NumPy、Pillow，在其他目录可将 `~/ke2/affordance` 加入 `PYTHONPATH`。

```python
from API import get_affordance

result = get_affordance(object="牛奶瓶")
print(result["sequence"], result["mask"].sum(), result["xyz"].shape)
```

| object | 物体提示词 | 输出 |
| --- | --- | --- |
| 冰箱、冰箱门、fridge、refrigerator | `refrigerator door` | 门面实例直出，`action=None` |
| 杯子、cup | `cup` | `grasp` 抓握区域 |
| 牛奶瓶、bottle、milk bottle | `bottle` | `grasp` 抓握区域 |

机器人本机的模型与 ROS 2 进程常驻。相机显示“按需待命”时，可直接点击“单次推理”或调用 API。查看状态、历史或同帧结果不会取新图。普通实时预览只请求 JPEG，实时点云及识别才请求同步 RGB-D。自动推理在准备好处理下一帧时取图。并发请求可共享满足各自时间条件的同一帧。连续 3 秒没有取帧请求时会解除本项目的图像和内参订阅，下次取帧可能需要等待 ROS 2 重新连接。待命状态不表示相机硬件已经过检查。

服务在接到请求后，取首对 RGB 和深度采集时间均不早于请求的同步帧，先固定帧再排队推理。相机传输和采样间隔会带来等待，10 秒内无符合条件的配对帧会抛出 `TimeoutError`。未检出目标时正常返回空掩膜。网页和 Python 共用相机、模型和查询队列。网页填好物体与操作，直接点击“单次推理”即可按当前表单识别。API 仍只传 `object`，可在自动推理期间调用，不改变网页设置。

在“查询历史 → 最近查询”按“网页手动”或“API”筛选，各保留最近 100 条。API 新结果会加入打开的列表，当前回看的图像保持不变。自动推理只实时显示，不进入历史，也不写入查询归档。

返回字典包含 `rgb`（H×W×3 uint8）、`depth`（H×W uint16）、`intrinsics`（3×3）、`depth_scale`（米）、`mask`（布尔数组）、`instance_masks`、`overlay`（PIL 图像）和 `xyz`（掩膜内有效深度投影的相机系 N×3 米制点）。`requested_ns`、`color_stamp_ns`、`depth_stamp_ns` 为机器人端请求和采集时间，`seconds` 仅为推理耗时。默认连接 `127.0.0.1:8804`，自定义 `--web-port` 时给调用端设置同值的 `AFFORDANCE_WEB_PORT`。

```bash
bash scripts/infer_realman_on_robot_optimized.sh stop
```

默认按需推理。需要连续识别时在网页开启自动推理或使用 `start --auto`。重复 `start` 沿用已有配置。切换到原版时先停止优化版，再把脚本名换为 `infer_realman_on_robot_original.sh`。模型就绪且相机待命或近期已收到图像时，`status` 返回 0。模型加载、等待取帧或采集异常时返回 1，服务已停止时返回 3。可用 `journalctl --user-unit=realman-affordance.service -n 40` 查看启动日志。

| 版本 | 命令 | 适用场景 |
| --- | --- | --- |
| 原版 | `bash scripts/infer_realman_on_robot_original.sh start` | 保留原始分辨率和提示词 |
| 优化版 | `bash scripts/infer_realman_on_robot_optimized.sh start` | 优先降低等待时间，分割结果可能有变化 |

本机 ROS 2 订阅头部 RGB-D，Orin GPU 0 执行推理。两个版本默认用 SAM 3 获取前景、PartGLEE 分割部件、Valen 判断功能区域。可追加 `--foreground yoloe`、`--paused`、`--record` 或 `--direct-object --object "refrigerator door"`。用 `--dry-run` 只检查路径和配置。

网页默认在机器人 `127.0.0.1:8804`。远程查看时在客户端运行 `ssh -NT -L 127.0.0.1:18804:127.0.0.1:8804 realman@100.112.198.97`，打开 [实时网页](http://127.0.0.1:18804)。日志和手动结果在 `data/runs/`，查询归档在 `data/realman_head_rgbd/`。点云坐标系为相机光学坐标系。

## 同帧对比与推理时长

网页默认同时显示同一帧的 RGB、分割结果与点云。点击“实时预览”可单独观察最新 RGB，点云选择“实时点云”时和左图同步。切回“同帧对比”后点云跟随结果。带宽有限时可折叠点云窗口。

图像下方的**平均推理时长**统计本次服务启动以来成功完成的网页手动、API 和自动推理，**最新推理时长**标明最近一次的来源和帧号。单位为秒，包含首次推理中的预热，空掩膜计入，失败不计入。取帧、排队、编码和网页传输耗时另计。刷新页面不会重置统计，重启服务后清零。

## 查询历史和运行日志

原版与优化版在加载模型前检查项目私有的 Triton 缓存。发现空文件或损坏的 JSON 时，按缓存目录移到 `.runtime/home/.cache/triton_backup_时间戳/`，下次用到相应算子时自动重新编译。首次推理可能变慢。打开“运行日志”搜索 `Triton` 可查看检查和备份位置。 `--dry-run` 不会移动文件。

在网页顶部打开“查询历史”，按来源、物体、操作或日期查找，选择一条记录查看原图、叠加图、掩膜和判断详情。“运行日志”可搜索和复制当前显示的内容。

`data/runs/history.sqlite3` 保留最近查询、配对深度和最近 500 条日志，重启后仍可查看。“旧版历史”保留更新前的自动和单次记录，旧版单次无法区分来源。勾选“另存查询文件”或用 `start --record` 将网页手动及 API 查询长期保存到“查询归档”，原逐帧文件也在这里。要单独保留画面上的一帧，可点击“保存本次结果”，在“手动保存”中查看。

## 离线图片接口

以下接口单独加载模型，请先停止常驻服务。从项目根目录调用。输入为 RGB 图片路径、PIL 图片或 NumPy 数组。以下示例需把 `rgb.jpg` 替换为现有图片。

```bash
(
  source src/launch/realman_env.sh
  "$CONDA_ROOT/envs/partglee/bin/python" - <<'PY'
from API import Affordance
with Affordance(profile="orin") as model:
    result = model.predict("rgb.jpg", "bottle", "grasp")
    print(result["mask"].sum(), result["seconds"])
PY
)
```

## 部署依赖

使用机器人已有 ROS 2 环境、`~/ke2/affordance/.runtime/envs/{partglee,valen-4b-sft}`、`model/` 权重和本机编译的 Detectron2、MultiScaleDeformableAttention 扩展。它们均独立于 Git 管理。版本可用 `git status -sb` 和 `git rev-parse HEAD` 核对。部署与回退步骤见 [server 分支部署说明](https://github.com/jinchengli2022/KeyProject_Affordance/blob/server/doc/robot-release.md)。

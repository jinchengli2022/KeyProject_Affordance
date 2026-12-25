# RealMan Orin 本机推理

## 常驻服务与 HTTP 接口

在机器人项目根目录执行一次 `start`。原版和优化版共用一个用户级 systemd 服务。退出 SSH 或 Python 后模型继续驻留，机器重启后需手动启动。无需 sudo。

```bash
cd ~/ke2/affordance
bash scripts/infer_realman_on_robot_optimized.sh start
bash scripts/infer_realman_on_robot_optimized.sh status
```

打开 [8804 网页](http://127.0.0.1:8804) 可切换头部、左腕和右腕。网页手动选择与 API 分开，重启后网页恢复头部。其他程序从 8805 获取 JSON，包含 Base64 编码的 JPEG 叠加图与小端 float32 区域点云。详见 [HTTP 接口与解码示例](API/README.md#机器人-http-接口)。

```bash
curl -sS http://127.0.0.1:8805/api/v1/health
curl -fsS http://127.0.0.1:8805/api/v1/affordance -H 'Content-Type: application/json' -d '{"object":"cup"}' -o result.json
```

### Python 封装

等 `status` 显示模型就绪、相机按需待命或已收到图像后，在机器人上运行以下 Python 代码。调用方只需 NumPy、Pillow，在其他目录可将 `~/ke2/affordance` 加入 `PYTHONPATH`。

```python
from API import get_affordance

rgb, point_cloud = get_affordance(object="杯子")
print(rgb.shape, point_cloud.shape)
```

传入物体名字符串即可。冰箱用左腕 `dark vertical gap on white surface` 直出门缝，牛奶瓶用左腕 `bottle / grasp`，水杯用右腕 `cup / grasp`。同一对 RGB-D 返回两个 NumPy 数组。

使用 SAM 3 时，8804 选择“左腕 → 冰箱门缝 → 单次推理”，与 8805 的 `{"object":"冰箱"}` 相同。将目标竖缝对准夹爪上方，服务只返回该范围内最高分的一条。未找到时返回空掩膜和空点云，可在查询历史查看原因。“冰箱门直出”保留整扇门的识别功能。

原版和优化版的 SAM 3 在 `bottle / grasp` 时只分割整瓶和瓶盖，输出扣除匹配瓶盖后的可见瓶身。瓶盖缺失、被遮挡或无法匹配时可能返回空区域和空点云。8804 的查询历史显示扣盖状态。手动查询时关闭“物体直出”，物体填 `bottle`，操作填 `grasp`。打开直出可查看含盖整瓶。

- `rgb` 是网页显示的叠加结果，形状为 `(H, W, 3)`，类型为 `uint8`，颜色顺序为 RGB。
- `point_cloud` 对应网页的识别区域实测点云。形状为 `(N, 6)`，类型为 `float32`，每行是相机光学坐标 `X, Y, Z`（米）和原色 `R, G, B`（0–255）。无可用点时返回 `(0, 6)`。

查看状态或历史不会取图。空闲 3 秒后本项目自动解除相机订阅，下次请求可能需要等待 ROS 2 重新连接。原字典调用改用 `get_affordance_details(object)`。支持的物体名称、点云规则、保存示例和迁移方法见 [Python API 说明](API/README.md#机器人实时调用)。

```bash
bash scripts/infer_realman_on_robot_optimized.sh stop
```

服务仅在网页点击“单次推理”或收到 API 请求时识别。重复 `start` 沿用已有配置。切换到原版时先停止优化版，再把脚本名换为 `infer_realman_on_robot_original.sh`。模型就绪且相机待命或近期已收到图像时，`status` 返回 0。模型加载、等待取帧或采集异常时返回 1，服务已停止时返回 3。可用 `journalctl --user-unit=realman-affordance.service -n 40` 查看启动日志。

| 版本 | 命令 | 适用场景 |
| --- | --- | --- |
| 原版 | `bash scripts/infer_realman_on_robot_original.sh start` | 保留原始分辨率和提示词 |
| 优化版 | `bash scripts/infer_realman_on_robot_optimized.sh start` | 优先降低等待时间，分割结果可能有变化 |

本机 ROS 2 按需订阅所选相机 RGB-D，Orin GPU 0 执行推理。两个版本默认用 SAM 3 获取前景、PartGLEE 分割部件、Valen 判断功能区域。可追加 `--foreground yoloe`、`--record` 或 `--direct-object --object "refrigerator door"`。用 `--dry-run` 只检查路径和配置。

网页默认在机器人 `127.0.0.1:8804`。远程查看时在客户端运行 `ssh -NT -L 127.0.0.1:18804:127.0.0.1:8804 realman@100.112.198.97`，打开 [实时网页](http://127.0.0.1:18804)。日志和手动结果在 `data/runs/`，查询归档在 `data/realman_head_rgbd/`。点云坐标系为相机光学坐标系。

## 单次推理与耗时

点击“单次推理”后，服务固定本次图像。左侧“推理输入 RGB”先显示这张图，右侧清除旧结果，推理完成后展示同一帧的分割结果和本次耗时。点云单独加载，不阻塞左右图像。刷新页面复用当前网页查询，API 不替换这两张图。

图像下方的**平均推理时长**统计本次服务启动以来成功完成的网页手动和 API 查询，**最新推理时长**标明最近一次的来源和帧号。单位为秒，包含首次推理中的预热，空掩膜计入，失败不计入。取帧、排队、编码和网页传输耗时另计。刷新页面不会重置统计，重启服务后清零。

## 查询历史和运行日志

原版与优化版在加载模型前检查项目私有的 Triton 缓存。发现空文件或损坏的 JSON 时，按缓存目录移到 `.runtime/home/.cache/triton_backup_时间戳/`，下次用到相应算子时自动重新编译。首次推理可能变慢。打开“运行日志”搜索 `Triton` 可查看检查和备份位置。 `--dry-run` 不会移动文件。

在网页顶部打开“查询历史”，筛选“API”，按物体、相机、操作、日期或 `history_key` 查找，选择一条记录查看原图、叠加图、掩膜和判断详情。“运行日志”可搜索和复制当前显示的内容。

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

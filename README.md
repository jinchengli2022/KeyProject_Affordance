# RealMan Orin 本机推理

在机器人上进入 `~/ke2/affordance`，选择一个入口手动运行。按 Ctrl+C 退出后再切换。

| 版本 | 命令 | 适用场景 |
| --- | --- | --- |
| 原版 | `bash scripts/infer_realman_on_robot_original.sh` | 保留原始分辨率和提示词 |
| 优化版 | `bash scripts/infer_realman_on_robot_optimized.sh` | 优先降低等待时间，分割结果可能有变化 |

本机 ROS 2 订阅头部 RGB-D，Orin GPU 0 执行推理。两个版本默认用 SAM 3 获取前景、PartGLEE 分割部件、Valen 判断功能区域。可追加 `--foreground yoloe`、`--paused`、`--record` 或 `--direct-object --object "refrigerator door"`。用 `--dry-run` 只检查路径和配置。

网页默认在机器人 `127.0.0.1:8804`。远程查看时在客户端运行 `ssh -NT -L 127.0.0.1:18804:127.0.0.1:8804 realman@100.112.198.97`，打开 [实时网页](http://127.0.0.1:18804)。日志和手动结果在 `data/runs/`，逐帧记录在 `data/realman_head_rgbd/`。点云坐标系为相机光学坐标系。

## 同帧对比与画面时间轴

网页默认同时显示同一帧的 RGB、分割结果与点云。点击“实时预览”可单独观察最新 RGB，点云选择“实时点云”时和左图同步。切回“同帧对比”后点云跟随结果。带宽有限时可折叠点云窗口。

图像下方的时间轴标出最新采集帧、推理输入、开始推理、结果就绪和网页显示时刻。最右边是浏览器当前时刻，帧龄与首显延迟均为估算值。“定格时间轴”只冻结图表，识别继续运行。

## 查询历史和运行日志

原版与优化版在加载模型前检查项目私有的 Triton 缓存。发现空文件或损坏的 JSON 时，按缓存目录移到 `.runtime/home/.cache/triton_backup_时间戳/`，下次用到相应算子时自动重新编译。首次推理可能变慢。打开“运行日志”搜索 `Triton` 可查看检查和备份位置。 `--dry-run` 不会移动文件。

在网页顶部打开“查询历史”，按物体、操作或日期搜索，再选择一条记录查看原图、叠加图、掩膜和判断详情。自动推理不会切换正在查看的历史帧，点击“刷新”可读取新结果。“运行日志”可搜索和复制当前显示的内容。

`data/runs/history.sqlite3` 自动保留最近 100 条单次查询、100 条自动推理和 500 条日志。重启后可继续查看。单次查询保留配对深度，自动推理的滚动历史仅保存二维图像和详情。如需长期保留完整 RGB-D，使用“保存本次结果”或“开启逐帧记录”。在历史窗口切换至“手动保存”或“逐帧记录”可查看已有文件，这些文件不随滚动历史清理。

## Python 接口

从项目根目录调用。输入为 RGB 图片路径、PIL 图片或 NumPy 数组。以下示例需把 `rgb.jpg` 替换为现有图片。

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

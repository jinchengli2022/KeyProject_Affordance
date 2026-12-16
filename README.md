# 实时物体功能区域分割

给定一帧 RGB、物体名称和操作名称，输出与输入同尺寸的二值功能 mask。例如，对瓶子查询 `bottle / grasp`，网页会在该帧上标出模型判断可抓握的部位。

SAM 3 按物体名称定位前景。PartGLEE 在前景裁剪内生成部件候选，Valen-4B 根据物体、操作和每个部件的三张图判断其功能。程序把通过阈值的部件映射回原图并取并集。未检测到目标时返回空 mask。

## 快速开始

在推理服务器的项目根目录手动运行。当前机器已备好模型和两个 Conda 环境。新机器的依赖、CUDA 扩展和权重目录见 [部署说明](doc/setup.md)。

```bash
# 检查模型路径和配置
bash scripts/infer_realtime_remote_sam3_evidence.sh --dry-run

# 本机示例。打开网页，点击「单次推理」
bash scripts/infer_realtime_remote_sam3_evidence.sh --source-image data/example/bottle.png --paused

# 或从远端 RealSense 读取 RGB，自动推理并记录每次结果
bash scripts/infer_realtime_remote_sam3_evidence.sh --record
```

打开 [实时网页](http://127.0.0.1:8804)。可以编辑物体、操作和功能提示词，切换自动或单次推理，查看原图、前景、功能 mask 与叠加图。「运行日志」支持一键复制，「结果详情」包含实际模型请求、部件概率和耗时。

“物体与操作”中的“按物体名称直出（SAM 3）”默认关闭。打开后，只按目标物体名称分割实例；例如输入 `refrigerator door` 可分别查看冰箱各扇门。启动时可用 `--direct-object --object "refrigerator door"` 选中此模式。

## RealMan 彩色点云

在推理服务器上手动运行 `bash scripts/infer_realtime_realman_head_rgbd.sh --object fridge --action open`。打开网页的「3D 点云」，可查看同帧识别叠加、单独查看识别区域、切换实时点云或下载彩色 PLY。支持拖动旋转、滚轮缩放、右键平移。

在机器人本机运行请使用 `bash scripts/infer_realman_on_robot.sh`。机器人使用独立的 Conda 环境和本机 ROS 2 订阅，默认网页仅监听回环地址。[机器人启动和网页访问](doc/setup.md#机器人本机运行) · [真机功能点云](doc/figures/realman_cloud_function.png) · [双门实例点云](doc/figures/realman_cloud_direct.png)

## 配置与结果

- [推理配置](config/realtime_remote_sam3_evidence.json) 控制 SAM 3 实例选择、部件裁剪和筛选、功能判断批量大小与阈值。默认选 SAM 3 得分最高的有效实例，最多保留 6 个部件，Valen 每批 4 个，概率严格大于 0.5 时选中。
- [提示词配置](config/realtime_prompts.json) 提供初始查询、操作参考项和三个可编辑的提示词。网页修改在当前会话生效。
- GPU 默认编号为 3，可用 `CUDA_VISIBLE_DEVICES=0 bash scripts/infer_realtime_remote_sam3_evidence.sh` 切换。相机默认通过 SSH 连接 `127.0.0.1:2222`。其他参数见脚本的 `--help`，Mac 采集和隧道用法见 [部署说明](doc/setup.md)。
- `data/runs/<会话>/` 保存模型日志及手动保存的结果。开启记录后，`data/realsense_sam3/<会话>/frame_<序号>/` 存放原始 JPEG、解码 RGB、前景与功能 mask、叠加图和 `result.json`。两种目录分别用 `--output` 和 `--record-dir` 覆盖。

## 目录

| 目录 | 用途 |
|---|---|
| `scripts/` | 手动启动推理服务器或 Mac RGB 采集 |
| `src/affordance_jev/realtime/` | 相机传输、网页、三模型调度、SAM 3 和 Valen 推理 |
| `src/affordance_jev/segmentation/` | PartGLEE 推理、部件筛选和原图坐标映射 |
| `src/third_party/PartGLEE/` | 推理所用的 PartGLEE、Detectron2、配置与扩展源码 |
| `config/` | 推理参数、提示词和 Python 依赖清单 |
| `model/` | SAM 3、PartGLEE、CLIP 和 Valen-4B 本地模型 |
| `data/` | 本机示例、记录和推理结果 |
| `doc/` | 部署和使用说明 |

Git 默认忽略 `model/` 和 `data/` 下的运行资产。在其他机器使用本地示例时，需一并复制 `data/example/bottle.png`，也可通过 `--source-image` 指定自己的图片。

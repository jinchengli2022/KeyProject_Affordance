# 实时物体功能区域分割

给定一帧 RGB、物体名称和操作名称，输出与输入同尺寸的二值功能 mask。例如，对瓶子查询 `bottle / grasp`，网页会在该帧上标出模型判断可抓握的部位。

SAM 3 对 `bottle / grasp` 共享一次图像编码，分别分割整瓶和瓶盖，返回扣除瓶盖后的瓶身。未匹配到瓶盖时返回空掩膜。其他常规任务由 SAM 3 定位前景，PartGLEE 在前景裁剪内生成部件候选，Valen-4B 判断其功能。程序把通过阈值的部件映射回原图并取并集。未检测到目标时返回空 mask。

## 分支和部署

当前 `server` 分支保留研发工具、三种入口、实验和测试。[`robot` 分支](https://github.com/jinchengli2022/KeyProject_Affordance/tree/robot)面向 RealMan Orin 设备，只有两个本机入口。更新经真机验证后单独发布，详见[真机发布与回退](doc/robot-release.md)。

## 快速开始

在项目根目录选择一个入口运行。机器人上直接选用原版或优化版脚本。三个入口都提供实时网页和 3D 点云。

| 推理设备 | 手动启动命令 | 相机接入 | 默认配置 |
| --- | --- | --- | --- |
| 机器人，优化前 | `bash scripts/infer_realman_on_robot_original.sh start` | 本机 ROS 2 订阅 | `standard` |
| 机器人，优化后 | `bash scripts/infer_realman_on_robot_optimized.sh start` | 本机 ROS 2 订阅 | `orin` |
| 推理服务器 | `bash scripts/infer_realtime_realman_head_rgbd.sh` | 通过 SSH 读取机器人头部 RGB-D | `standard` |

机器人两个版本默认都使用 SAM 3。原版保留原有分辨率和提示词，优化版缩小输入并使用 CUDA Graph，分割结果可能变化。[查看配置对比](doc/setup.md#orin-推理速度与配置切换)。两个脚本共用一个后台服务。8804 控制网页可选择头部、左腕、右腕，8805 供机器人本机程序调用 [HTTP 推理接口](API/README.md#机器人-http-接口)。用同一脚本的 `status` 查看模型和相机，切换前执行 `stop`。在机器人上用 [`rgb, point_cloud = get_affordance(object="杯子")`](API/README.md#机器人实时调用) 获取网页叠加图和实测区域点云。原字典接口为 `get_affordance_details(object)`。

例如，在推理服务器上识别冰箱开门区域，启动后在网页点击“单次推理”。

```bash
bash scripts/infer_realtime_realman_head_rgbd.sh --object fridge --action open
```

三个入口均可追加 `--dry-run` 检查路径和配置，追加 `--record` 另存网页手动与 API 查询。前景模型默认使用 SAM 3，已部署 YOLOE 权重时可追加 `--foreground yoloe`。更多参数见 `--help`。

在运行推理的机器上打开[实时网页](http://127.0.0.1:8804)。机器人默认只监听回环地址，远程访问请按[机器人启动和端口转发说明](doc/setup.md#机器人本机运行)操作。填写查询后点击[单次推理](doc/setup.md#单次推理与耗时)，左侧先显示输入 RGB，右侧随后显示同一帧的结果和推理耗时。在顶部打开[查询历史和运行日志](doc/setup.md#查询历史和运行日志)，可查看往次图像、检索和复制日志。

打开“按物体名称直出”可只用前景模型识别各个实例。例如启动时追加 `--direct-object --object "refrigerator door"` 可分别识别冰箱的各扇门。

## RealMan 彩色点云

在网页的「3D 点云」中可查看同帧识别叠加、单独查看识别区域或下载彩色 PLY。支持拖动旋转、滚轮缩放、右键平移。[真机功能点云](doc/figures/realman_cloud_function.png) · [双门实例点云](doc/figures/realman_cloud_direct.png)

## 配置与结果

- [推理配置](config/realtime_remote_sam3_evidence.json) 控制 SAM 3 实例选择、部件裁剪和筛选、功能判断批量大小与阈值。默认选 SAM 3 得分最高的有效实例，最多保留 6 个部件。Valen 在原版中每批最多判断 4 个部件，在优化版中一次判断全部候选，概率严格大于 0.5 时选中。
- [提示词配置](config/realtime_prompts.json) 提供初始查询、操作参考项和三个可编辑的提示词。网页修改在当前会话生效。
- 推理服务器默认使用 GPU 3，可用 `CUDA_VISIBLE_DEVICES=0 bash scripts/infer_realtime_realman_head_rgbd.sh` 切换。机器人默认使用 GPU 0。
- `data/runs/history.sqlite3` 保留网页手动和 API 查询各 100 条及 500 条运行日志，可按来源筛选。
- `data/runs/<会话>/` 保存模型日志和手动保存的结果。勾选“另存查询文件”后，网页手动与 API 查询的输入和结果保存在 `data/realman_head_rgbd/<会话>/frame_<序号>/`。两个目录分别用 `--output` 和 `--record-dir` 覆盖。
- [部署说明](doc/setup.md)包含依赖、模型权重、[本地图片](doc/setup.md#本地图片)、远端 RealSense 和 Mac 相机的用法。

## 目录

| 目录 | 用途 |
|---|---|
| `scripts/` | 机器人原版、机器人优化版和推理服务器三个手动启动入口 |
| `src/deploy/` | 构建机器人部署版本的文件清单和说明 |
| `src/launch/` | 共用推理启动逻辑、机器人环境和 Mac 采集辅助脚本 |
| `src/affordance_jev/realtime/` | 相机传输、网页、三模型调度、SAM 3、YOLOE 和 Valen 推理 |
| `src/affordance_jev/segmentation/` | PartGLEE 推理、部件筛选和原图坐标映射 |
| `src/third_party/PartGLEE/` | 推理所用的 PartGLEE、Detectron2、配置与扩展源码 |
| `config/` | 推理参数、提示词和 Python 依赖清单 |
| `model/` | SAM 3、PartGLEE、CLIP 和 Valen-4B 本地模型 |
| `data/` | 本机示例、记录和推理结果 |
| `doc/` | 部署和使用说明 |

Git 默认忽略 `model/` 和 `data/` 下的运行资产。在其他机器使用本地示例时，需一并复制 `data/example/bottle.png`，也可通过 `--source-image` 指定自己的图片。

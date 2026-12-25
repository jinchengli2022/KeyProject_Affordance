# 部署与相机接入

## 推理服务器

本机使用 Linux x86_64、NVIDIA GPU 和两个独立 Conda 环境。PartGLEE 使用 Python 3.10、PyTorch 2.2.2 cu121，Valen 和 SAM 3 共用 Python 3.11、PyTorch 2.7.1 cu126 及 Transformers 5.4.0。启动脚本从 `$HOME/miniconda3/envs` 查找解释器，可用 `CONDA_ROOT`、`PARTGLEE_PYTHON`、`VALEN_PYTHON` 和 `SAM3_PYTHON` 覆盖。

在新机器上安装兼容驱动、CUDA 12.x Toolkit（含 nvcc）和 GCC/G++，然后在项目根目录执行。两个扩展应使用目标机器的 Python、PyTorch 和 CUDA 编译。

```bash
conda create -n partglee -c conda-forge python=3.10.22 pip
conda activate partglee
python -m pip install -r config/requirements-partglee.txt
vendor="$PWD/src/third_party/PartGLEE"
(cd "$vendor" && FORCE_CUDA=1 python setup.py build_ext --inplace)
(cd "$vendor/projects/PartGLEE/partglee/models/pixel_decoder/ops" && FORCE_CUDA=1 python setup.py build_ext --inplace)

conda create -n valen-4b-sft -c conda-forge python=3.11.16 pip
conda activate valen-4b-sft
python -m pip install torch==2.7.1+cu126 torchvision==0.22.1+cu126 --extra-index-url https://download.pytorch.org/whl/cu126
python -m pip install -r config/requirements-valen.txt
```

## 模型文件

本机的模型均在项目的 `model/` 内，可将整个目录复制到新机器。SAM 3 和 Valen 的目录须包括模型配置、处理器、分词器和权重。Valen 还使用目录内的官方 Python 代码。加载过程使用本地文件。

| 目录 | 内容和来源 |
|---|---|
| `model/sam3/` | [facebook/sam3](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7) 完整 Transformers 快照 |
| `model/partglee/` | [PartGLEE_SwinL.pth](https://drive.google.com/file/d/1D4my_0SA1f0YR7JOpC-Op92rsiaPtgST/view)，配套 [PartGLEE 源码版本](https://github.com/ProvenceStar/PartGLEE/tree/8c6b83e0be076e8fe640943096059ee5c180de0e) |
| `model/clip_vit_base_patch32/` | [PartGLEE 文本编码器目录](https://huggingface.co/spaces/Junfeng5/GLEE_demo/tree/main/GLEE/clip_vit_base_patch32)，包括 pytorch_model.bin、配置和词表 |
| `model/valen/` | [Valen-4B 固定版本](https://huggingface.co/Valen-Team/Valen-4B/tree/22366059194719ad8c4270567569e1d559491fa3)，包括三片 safetensors 及索引 |

## 本地图片

在推理服务器的项目根目录执行以下命令，打开网页后点击“单次推理”。本地图片、远端 RealSense 和 Mac RGB 流使用 `src/launch/realtime.sh` 选择输入源。三个 RealMan 入口已指定头部相机，无需另外启动这个脚本。

```bash
bash src/launch/realtime.sh --source-image data/example/bottle.png
```

## 远端 Linux RealSense

在相机主机准备支持设备的 librealsense、`pyrealsense2`、OpenCV 和 NumPy。推理服务通过 SSH 启动该主机上的采集程序。指定地址、账户、相机环境和序列号，例如：

```bash
bash src/launch/realtime.sh \
  --ssh-host camera-host --ssh-port 22 --ssh-user camera-user \
  --remote-python /path/to/camera-env/bin/python --serial '' --record
```

默认采集 640×480、15 FPS、JPEG 质量 85，预热 30 帧。`--serial ''` 使用默认设备。停止推理服务时按 Ctrl+C。

## RealMan 头部 ROS 2 RGB-D

在项目根目录运行以下命令，可按物体名称直接识别冰箱的每扇门。

```bash
bash scripts/infer_realtime_realman_head_rgbd.sh \
  --direct-object --object "refrigerator door" --record
```

在网页“目标物体名称”旁点击“冰箱门直出”，会自动填入 `refrigerator door` 并应用 SAM 3 直出设置。再点“单次推理”获取图像并识别。

手动切换“按物体名称直出（SAM 3）”时立即应用表单里的目标名称。单独编辑名称后点击“应用设置”。

- **开关打开**，SAM 3 用“目标物体名称”在整帧中检索各个实例。`overlay.jpg` 是带编号的实例叠加图，`mask.png` 是全部实例的并集，`instance_01.png` 等文件保存各实例。每帧按中心从上到下编号，单台冰箱的两扇门均检出时，#1 是上门，#2 是下门。
- **左腕冰箱门缝**，选择“左腕 → 冰箱门缝 → 单次推理”。该按钮仅在左腕使用 SAM 3 时显示，使用 `dark vertical gap on white surface` 直出。候选分数阈值为 0.45，像素掩膜阈值仍为 0.5。在当前 1280×720 对齐图中，[筛选程序](../src/affordance_jev/realtime/foreground.py)取候选掩膜在 y=324 行上的横坐标中位数，保留落在夹爪中心 x=683 左右 70 像素内的最高分实例。其他分辨率按整帧宽高同比换算。未经过该行或位置不符的候选不参与图像及点云输出。更换相机安装位置或裁切画面后需要重新核对这些参数。
- **开关关闭（默认）**，填写物体和操作，例如 `fridge / open`。SAM 3 定位冰箱，PartGLEE 分割部件，Valen 判断哪些部件适合该操作。`mask.png` 保存功能区域。
- **牛奶瓶抓取**，关闭“物体直出”，物体填 `bottle`，操作填 `grasp`，点击“单次推理”。SAM 3 共享一次图像编码，用 `bottle` 和 `bottle cap` 分别解码。前景显示整瓶，叠加图、功能掩膜和区域点云使用扣除匹配瓶盖后的瓶身。未匹配到瓶盖时返回空区域。此任务不调用 PartGLEE 或 Valen，其他任务仍可使用常驻模型。查询历史的详情中可查看 `bottle_body` 和两个提示词。详见[匹配与返回规则](../API/README.md#机器人-http-接口)。

`result.json` 的 `result_mode` 分别为 `sam3_direct` 和 `functional`。旧启动参数 `--instance-prompt "名称"` 会以该名称启用物体直出。

在本机手动运行，按终端提示完成机器人 SSH 认证，然后打开 [实时网页](http://127.0.0.1:8804)。

```bash
bash scripts/infer_realtime_realman_head_rgbd.sh --record
```

当前机器人为 `realman@100.112.198.97`。在服务器运行时通过 SSH 启动机器人系统 Python 订阅。机器人本机推理直接启动订阅，无需 SSH。新机加载 `/opt/ros/humble/setup.bash` 和 `/rm_app/rm_robot_ws/install/setup.bash`，使用本机 ROS 2 通信。相机进程的临时目录、用户目录和 ROS 日志位于 `~/ke2/affordance/.runtime/camera/`。按 Ctrl+C 结束本次订阅。

新机读取 `/head_wide_cam/color/image_raw/compressed` 和 `/head_wide_cam/depth/image_raw`，根据 ROS 消息时间戳配对。两路 `camera_info` 均为 1280×720，坐标系均为 `head_wide_cam_color_optical_frame`。彩色图为 JPEG，深度图为 16UC1。默认每秒最多传 5 对，可用 `--fps` 调整。旧机的 `rm_robot_bringup` 环境保留 `/head_cam` 订阅。

机器人本机的模型与 ROS 2 进程常驻。相机显示“按需待命”时，可直接点击“单次推理”或调用 API。查看状态、历史或同帧结果不会取新图。每次点击“单次推理”或调用 API 取一对同步 RGB-D。并发请求可共享满足各自时间条件的同一帧。连续 3 秒没有取帧请求时会解除本项目的图像和内参订阅，下次取帧可能需要等待 ROS 2 重新连接。待命状态不表示相机硬件已经过检查。

两种模式都使用 RGB 进行推理。网页的“下载深度 PNG”对应当前显示的结果帧。勾选“另存查询文件”或启动时加 `--record` 后，网页手动和 API 查询的 RGB、16 位无损 `depth.png`、掩膜及 `result.json` 存入 `data/realman_head_rgbd/<会话>/frame_<序号>/`。`result.json` 的 `camera` 字段包含两路时间戳、时间差、深度单位和相机标定。手动点击“保存本次结果”也会保存同帧深度。

### 单次推理与耗时

点击“单次推理”后，服务固定本次图像。左侧“推理输入 RGB”先显示这张图，右侧清除旧结果，推理完成后展示同一帧的分割结果和本次耗时。点云单独加载，不阻塞左右图像。刷新页面复用当前网页查询，API 不替换这两张图。

图像下方的**平均推理时长**统计本次服务启动以来成功完成的网页手动和 API 查询，**最新推理时长**标明最近一次的来源和帧号。单位为秒，包含首次推理中的预热，空掩膜计入，失败不计入。取帧、排队、编码和网页传输耗时另计。刷新页面不会重置统计，重启服务后清零。

- 采集耗时取同一相机主机上的 ROS 彩色帧时间戳到 RGB-D 配对打包的差值，受传感器时间戳精度与时钟偏差影响。没有采集时间戳时，从推理服务收到图像起算。相机最新帧指最近已被服务接收的帧。
- 推理、结果编码由后端计时。网络往返用结果图请求耗时减去后端处理时间估算。浏览器显示包含收到数据后的解码及两次动画帧回调间的绘制等待。
- 首显延迟从图像采集估算到本页首次绘制，还包含轮询等待等间隔。通信单程按扣除服务处理时间后的首包往返时间的一半估算，无法直接测量物理屏幕亮起的时刻。切换结果视图保留首显时间。

### 3D 点云

RGB-D 模式的网页在两张预览图下方提供 WebGL 点云窗口。折叠窗口即停止请求点云。

| 网页操作 | 效果 |
| --- | --- |
| 结果点云 | 默认开启“仅显示可供性区域”，点云会自动去除离群点，围绕目标居中并按窗口大小缩放。SAM 3 直出时，开关为“仅显示物体实例”。 |
| 稠密预览 | 区域视图默认开启。浏览器在同一实例的连通区域内估算缺失深度，按约 12,000 个点的目标密度显示，实测点更密时保留原密度。关闭可查看过滤后的实测点。 |
| 关闭区域开关 | 恢复同一帧的全部有效深度点，可选“识别叠加”或“RGB 原色”。切换时保留旋转角度，重新取景。 |
| 拖动、右键拖动、滚轮或双指 | 分别旋转、平移、缩放。点击“复位视角”恢复初始视角。 |
| 下载实测 PLY | 区域视图导出过滤后的实测点，保留 RGB 原色和相机坐标。全景视图导出整帧有效深度点和当前着色。 |

“有效深度”显示识别区域内有深度的像素数与区域总像素数。浏览器按实例统计深度中位数和绝对偏差中位数（MAD），去掉深度异常点，并检查同一实例内的相邻像素，滤除孤立点。窗口左下角显示最终点数与剔除数量。点数很少时可对照同帧 RGB 和深度图检查目标是否完整入镜。[瓶子实测画面](./figures/realman_bottle_cloud.png)

实测点只来自非零深度。稠密预览用过滤后的深度作为固定参考，在掩膜内部填补空洞并对深度与 RGB 做双线性插值。估算点仅用于查看画面内的轮廓，缺少实测参考的独立区域保持空白。目标被画面边缘裁切时，需要让目标完整入镜才能看到完整轮廓。[瓶身预览](./figures/realman_bottle_dense.png) · [双门预览](./figures/realman_doors_dense.png)

真机的两路相机内参相同，畸变系数为 0。由 16UC1 毫米深度生成光学坐标系下的点，`Z = depth × 0.001`，`X = (u - cx) × Z / fx`，`Y = (v - cy) × Z / fy`。PLY 单位为米，X 向右、Y 向下、Z 向前，视角变化不改变导出坐标。点云仅代表这一帧可见的表面。未进行机器人基座坐标变换或多帧融合。

### 机器人本机运行

设备正式目录使用 [robot 部署分支](./robot-release.md)，仅提供两个本机入口。本文的基准测试、导出、回放和服务器命令在独立的 `server` 研发目录执行，避免将开发工具复制到正式目录。

在机器人项目根目录 `~/ke2/affordance` 下选择一个脚本。两版均使用本机 ROS 2 相机和 GPU 0，默认使用 SAM 3，控制网页监听 `127.0.0.1:8804`，本机 [HTTP 推理接口](../API/README.md#机器人-http-接口) 监听 `127.0.0.1:8805`。脚本通过用户级 systemd 在后台运行，切换配置前用当前脚本执行 `stop`。

| 版本 | 手动启动命令 | 网页日志中的配置 |
| --- | --- | --- |
| 优化前 | `bash scripts/infer_realman_on_robot_original.sh start` | `standard` |
| 优化后 | `bash scripts/infer_realman_on_robot_optimized.sh start` | `orin` |

启动后用同一脚本的 `status` 查看模型与相机是否就绪。Python 调用 `rgb, point_cloud = get_affordance(object="杯子")` 返回本次网页叠加图和区域实测点云（XYZ 米制坐标及原色 RGB）。原字典改用 `get_affordance_details(object)`。详见[机器人实时调用](../API/README.md#机器人实时调用)。退出 SSH 不会关闭服务。远程查看[网页](http://127.0.0.1:18804/)时在客户端单独建立端口转发。

```bash
ssh -NT -L 127.0.0.1:18804:127.0.0.1:8804 realman@100.112.198.97
```

两个机器人入口均可用 `start --direct-object --object "refrigerator door"` 直出门面实例。在 `server` 研发分支中，为兼容已有操作，服务器入口 `infer_realtime_realman_head_rgbd.sh` 在机器人部署目录下运行时仍会转入本机优化版。

在网页左侧“图像来源”选择头部、左腕、右腕。手动选择只影响网页查询，服务重启恢复头部。8805 自动用左腕识别冰箱门缝（`dark vertical gap on white surface` 直出）和牛奶瓶抓取区域，用右腕识别水杯抓取区域。可在“查询历史 → 最近查询 → API”按返回的 `history_key` 查询并下载结果。取帧和推理期间不能切换。切换会清空当前输入和结果，查询历史标注相机来源。

头部继续使用驱动已对齐的 RGB-D。两台腕部相机对应 `/left_arm_wide_cam` 与 `/right_arm_wide_cam`。本机 D405G 的深度到彩色外参为单位变换，彩色流有畸变，深度图已校正。按每台相机的两路 CameraInfo 将彩色图去畸变并映射至深度像素网格，保留原始深度。腕部点云使用相应深度光学坐标系。更换为不同外参的硬件需重新适配。调用方按响应中的 `point_cloud.frame_id` 区分相机。

打开网页后可在日志中确认当前配置。模型就绪后，填好物体和操作，点“单次推理”直接应用表单并识别。网页手动查询与 HTTP API 共用取帧逻辑和推理队列，均锁定请求后的首对同步帧。API 不改变网页的设置、输入和识别结果。

### 查询历史和运行日志

点击网页顶部的 **查询历史**，选择一条记录，切换分割叠加、原始 RGB、前景或掩膜。展开详情可以核对当时的提示词、判断和耗时。查询历史独立于实时画面，打开时不会暂停推理或改变当前任务。新的 API 结果自动加入已打开的最近查询列表。可搜索物体、操作或日期，按网页手动、API、有结果、空掩膜或失败筛选。物体直出时还可下载各实例的掩膜。

| 来源 | 保留内容 |
| --- | --- |
| 最近查询 | 网页手动与 API 各保留最近 100 条，含配对深度 PNG、RGB、叠加图、掩膜和查询详情。 |
| 旧版历史 | 更新前保存在数据库中的自动和单次记录。旧单次记录未标明网页或 API 来源。 |
| 手动保存 | 读取“保存本次结果”写入的 `<output>/<会话>/result_*/`。 |
| 查询归档 | 读取“另存查询文件”写入的 `<record-dir>/<会话>/frame_*/`，保留网页手动和 API 查询，也能查看旧的逐帧记录。 |

后两项每次加载 50 条，只筛选已加载的记录。它们独立存放，滚动历史到达上限时不会清理这些文件。需要长期保存完整 RGB-D 时请使用手动保存或另存查询文件，并留意磁盘空间。旧服务未保存且已移出内存缓存的图像无法补回。

**运行日志** 显示最近 500 条带日期和时间的服务事件。窗口打开期间自动更新，输入关键词筛选，点击“复制日志”复制当前显示的文本。历史和日志保存在推理主机的 `<output>/history.sqlite3`，默认目录为 `data/runs`。重启后使用同一 `--output` 即可继续查看。能访问该服务的用户也能查看历史图像，请保留默认回环监听和 SSH 转发。

### Orin 推理速度与配置切换

```bash
cd ~/ke2/affordance
bash scripts/infer_realman_on_robot_optimized.sh start --object bottle --action grasp --keep-warm
```

首次推理包含 CUDA 预热。切换到不同长宽比的目标时，首次使用新尺寸也可能稍慢。在同一进程中继续推理即可复用模型和 CUDA Graph。

- 间歇点击时可加 `--keep-warm`。前景进程空闲时每 250 毫秒将一个 GPU 标量置零，避免 GPU 掉电后重新唤醒。此选项增加待机功耗，默认关闭。退出进程后停止。
- 原版和优化版共用推理代码，各自固定使用下表中的对应配置。推理服务器默认使用 `standard`。

| 设置 | `standard` | `orin` |
| --- | --- | --- |
| SAM 3 输入 | 1008 × 1008，FP32 | 672 × 672，BF16 |
| PartGLEE | 原版长短边设置 | 按比例缩放并补齐到 768 × 384、384 × 768 或 544 × 544 |
| 重叠部件分配 | 面积权重指数 0.5 | 降至 0.25，减少小块切分完整部件 |
| Valen | 原版提示词，每批最多 4 个候选 | 精简上下文和红点说明，单图预算约 128² 像素，全部候选同批判断 |

两种配置都保留最多 6 个候选，按原来的 0.5 概率阈值判断功能区域。每帧重新计算三模型结果，输出恢复到原始图像尺寸。输入尺寸和提示词变化可能影响小部件和掩膜边缘。双门直出只运行所选的前景模型，计时与功能识别分开。[推理配置](../src/affordance_jev/realtime/profiles.py) · [提示词](../config/realtime_prompts.json) · [实测记录](./进展记录.md)

要在机器人上复测保存帧，先退出网页推理服务，在独立的 `server` 研发目录下执行以下命令。括号把环境变量限制在本次运行中。输入目录为 12 月 16 日的 12 帧和 12 月 17 日的 9 帧，保存在机器人和推理服务器的 `data/` 下，未纳入 Git。也可换成包含一组 JPEG 的目录。

```bash
(
  source src/launch/realman_env.sh
  run="data/runs/benchmark_$(date +%Y%m%d_%H%M%S)"
  frames=data/runs/20261217_orin_speed/frames
  py="$CONDA_ROOT/envs/partglee/bin/python"
  "$py" test/benchmark_orin.py "$frames" "$run/standard" --profile standard &&
  "$py" test/benchmark_orin.py "$frames" "$run/orin" --profile orin --reference "$run/standard"
)
```

每组先预热一次，再逐帧记录 `results.csv` 和功能掩膜。总耗时包含进程间通信，不含模型加载、相机采集、JPEG 解码和网页显示。掩膜 IoU 以同图原版结果为参照，没有人工标注。[同帧耗时和掩膜对比](./figures/orin_speed_20261217.csv)

### YOLOE 前景与冰箱门直出

机器人已部署两个前景模型。默认使用 SAM 3，适合目标种类不固定的任务。下列命令在机器人项目根目录执行，使用 YOLOE-11L、PartGLEE 和 Valen-4B。仅加载选定的前景模型。网页模型栏会显示名称。停止服务后去掉 `--foreground yoloe` 即可切回 SAM 3。

```bash
bash scripts/infer_realman_on_robot_optimized.sh start --foreground yoloe --object bottle --action grasp --keep-warm
```

[YOLOE](https://docs.ultralytics.com/models/yoloe/) 的文本提示在本项目由 MobileCLIP 离线编码。每帧按比例缩放并补边到 640 × 640，以 FP16 运行分割网络，再把实例映射回原图。默认分数下限为 0.25。功能识别选得分最高的非空前景，继续运行部件分割和逐候选判断。没有前景时直接返回空掩膜，不应把这类帧当作完整推理测速。

网页“冰箱门直出”对应 `--direct-object --object "refrigerator door"`。YOLOE 在整幅图上直接使用该提示时漏检。为此在[配置](../config/realtime_remote_sam3_evidence.json)的 `yoloe.direct_crops` 中给这个预设增加了两步查询。先查 `refrigerator`，将每个框向四周分别扩展其宽高的 20%，再在裁剪图里用 `freezer door` 查门面。程序将各实例映射回原图，按质心从上到下排列。不预设门数。这个提示是在本项目上下双门冰箱画面中挑选的，其他门型效果待验证。可在自定义配置中删除该预设以使用原始文本。直出不调用 PartGLEE、Valen。结果 JSON 中 `requests.foreground` 记录裁剪框和实际提示，`forward_calls.foreground` 记录实际分割次数。

#### 离线权重与导出

已部署的机器人无需安装 Ultralytics。导出机使用 PyTorch 2.7.1 和 Ultralytics 8.4.244，机器人使用原有 Valen 环境。导出脚本保留动态文本输入。运行时还需项目现有的 `model/clip_vit_base_patch32/tokenizer.json`。权重目录不纳入 Git。

在装有 PyTorch、torchvision 和上述版本 Ultralytics 的导出环境中，从项目根目录运行以下命令。下载来源为 [Ultralytics 官方发布](https://github.com/ultralytics/assets/releases/tag/v8.3.0)。

```bash
mkdir -p model/yoloe
url=https://github.com/ultralytics/assets/releases/download/v8.3.0
for file in yoloe-11l-seg.pt mobileclip_blt.ts; do
  curl -fL "$url/$file" -o "model/yoloe/$file"
done
python src/affordance_jev/realtime/export_yoloe.py model/yoloe/yoloe-11l-seg.pt model/yoloe/yoloe-11l-seg.ts
```

将这两个 `.ts` 文件放入机器人 `model/yoloe/`。可用 `--yoloe-model` 或 `YOLOE_MODEL` 指定导出的分割模型，文本编码器位于其同一目录。仅使用 SAM 3 时无需这两个文件。

#### 同帧对照与网页回放

在机器人上独立的 `server` 研发目录执行。输入保存在 `data/runs/20261217_foreground/eval_input`，含 21 张机器人图、50 张转台图及对应的 v2 标注。原始测试运行于独立的临时目录。以下命令为新一轮测试创建独立输出。

```bash
(
  source src/launch/realman_env.sh
  run=data/runs/foreground_$(date +%Y%m%d_%H%M%S)
  frames=data/runs/20261217_foreground/eval_input
  py="$CONDA_ROOT/envs/partglee/bin/python"
  "$py" test/compare_foregrounds.py "$run/sam" --data "$frames" --foreground sam3 &&
  "$py" test/compare_foregrounds.py "$run/yolo" --data "$frames" --foreground yoloe --raw-doors &&
  "$CONDA_ROOT/envs/valen-4b-sft/bin/python" test/probe_yoloe.py "$run/probe" --data "$frames"
)
```

`--raw-doors` 用于复现单次整图门面查询。最后一项单独比较两步门面查询、整图查询和置信度变化。转台测试只统计 `grasp`。将全部 50 张图预测与对应标注的交集像素相加，再除以并集像素之和，空预测也计入。前景参考为标注部件并集，未标出的连接件可能也属于物体。转台 v2 标注由 AI 复标，不能代替真机抓取验证。

下面的网页测试在本机环回端口 18814 以每秒 5 张循环输入 12 张已保存的机器人图像，仅在有同帧深度文件时显示点云。不会订阅真实相机。切换 `--foreground sam3` 可复测 SAM 3。按 Ctrl+C 结束。

```bash
(
  source src/launch/realman_env.sh
  "$CONDA_ROOT/envs/partglee/bin/python" test/replay_rgbd.py data/runs/20261216_realman_4090 --foreground yoloe --keep-warm
)
```

### 机器人环境

新机使用 Jetson AGX Orin、L4T R36.4.4、CUDA 12.6、Python 3.10.22、Jetson 版 PyTorch 2.8.0 和 torchvision 0.23.0。项目目录为 `~/ke2/affordance`，位于 NVMe 分区。启动脚本按项目物理路径定位 `.runtime`，无需修改登录配置。

| 路径 | 内容 |
| --- | --- |
| `scripts/`、`src/`、`config/`、`API/` | 由 `robot` 分支管理的推理代码和配置 |
| `model/`、`data/` | 模型、推理日志与保存结果 |
| `.runtime/envs/partglee/`、`.runtime/envs/valen-4b-sft/` | 两个独立的 Conda 前缀环境 |
| `.runtime/cuda-12.6/` | 项目私有的 nvcc 和 CUDA 开发文件，结合设备已有的驱动和 CUDA 运行库使用 |
| `.runtime/home/`、`.runtime/tmp/`、`.runtime/logs/` | 进程私有 HOME、临时文件和部署日志 |

两个机器人入口在加载模型前检查 `.runtime/home/.cache/triton/`。遇到空的编译文件、无法解析的 JSON 或缺少关键字段的调优和编译记录时，将对应的整个缓存目录移至同级的 `triton_backup_时间戳/`。保留其余缓存，下次使用相关算子时自动重新编译，首次推理可能变慢。网页打开“运行日志”搜索 `Triton`，可查看异常数量、备份位置及后续启动检查结果。使用项目环境的 Python API 也会执行检查。`--dry-run` 只核对路径和配置。

两个环境的包版本见 [PartGLEE](../config/requirements-orin-partglee.txt) 和 [Valen 与前景模型](../config/requirements-orin-valen-4b-sft.txt)。先准备 Jetson CUDA 版 torch，再安装匹配清单中的依赖。清单固定了带 CUDA NMS 的 torchvision wheel。新机使用独立的本地副本。系统 Python 只用于相机进程。重建步骤和真机验收见[真机发布](robot-release.md)。

核对权重、重编译两个扩展时在机器人执行以下命令。

```bash
cd ~/ke2/affordance
sha256sum -c .runtime/models.sha256
(
  set -e
  source src/launch/realman_env.sh
  export PATH="$CONDA_ROOT/envs/partglee/bin:$PATH" TORCH_CUDA_ARCH_LIST=8.7
  export FORCE_CUDA=1 MAX_JOBS=3 CFLAGS="-O2 -g0" CXXFLAGS="-O2 -g0"
  cd src/third_party/PartGLEE
  python setup.py build_ext --inplace
  cd projects/PartGLEE/partglee/models/pixel_decoder/ops
  python setup.py build_ext --inplace
)
```

## Mac RGB 采集与 TCP 模式

在 Mac 上准备带 OpenCV、PyObjC AVFoundation 的 Python 环境，并允许终端使用相机。在 Mac 的项目根目录启动采集：

```bash
CAMERA_PYTHON=/path/to/camera-env/bin/python bash src/launch/capture_mac_rgb.sh --device realsense
```

采集端绑定本机 18814 端口，状态、PID 和检查图写入 `data/mac_camera/`。在 Mac 的另一个终端建立 SSH 转发，将 `user@inference-server` 替换为推理服务器的登录地址：

```bash
ssh -NT -o ExitOnForwardFailure=yes \
  -R 127.0.0.1:2224:127.0.0.1:18814 \
  -L 127.0.0.1:18804:127.0.0.1:8804 user@inference-server
```

在服务器的项目根目录运行：

```bash
bash src/launch/realtime.sh --camera-tcp-port 2224 --web-host 127.0.0.1 --record
```

在 Mac 浏览器打开 [实时网页](http://127.0.0.1:18804)。推理服务器、SSH 和采集进程均由各自终端的 Ctrl+C 停止。

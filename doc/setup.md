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

## 远端 Linux RealSense

在相机主机准备支持设备的 librealsense、`pyrealsense2`、OpenCV 和 NumPy。推理服务通过 SSH 启动该主机上的采集程序。指定地址、账户、相机环境和序列号，例如：

```bash
bash scripts/infer_realtime_remote_sam3_evidence.sh \
  --ssh-host camera-host --ssh-port 22 --ssh-user camera-user \
  --remote-python /path/to/camera-env/bin/python --serial '' --record
```

默认采集 640×480、15 FPS、JPEG 质量 85，预热 30 帧。`--serial ''` 使用默认设备。停止推理服务时按 Ctrl+C。

## RealMan 头部 ROS 2 RGB-D

在项目根目录运行以下命令，可按物体名称直接识别冰箱的每扇门。

```bash
bash scripts/infer_realtime_remote_sam3_evidence.sh \
  --realman-head --direct-object --object "refrigerator door" --record
```

在网页“目标物体名称”旁点击“冰箱门直出”，会自动填入 `refrigerator door` 并立即开启 SAM 3 直出。暂停推理时，再点“单次推理”查看结果。

手动切换“按物体名称直出（SAM 3）”时立即应用表单里的目标名称。单独编辑名称后点击“应用设置”。

- **开关打开**，SAM 3 用“目标物体名称”在整帧中检索各个实例。`overlay.jpg` 是带编号的实例叠加图，`mask.png` 是全部实例的并集，`instance_01.png` 等文件保存各实例。每帧按中心从上到下编号，单台冰箱的两扇门均检出时，#1 是上门，#2 是下门。
- **开关关闭（默认）**，填写物体和操作，例如 `fridge / open`。SAM 3 定位冰箱，PartGLEE 分割部件，Valen 判断哪些部件适合该操作。`mask.png` 保存功能区域。

`result.json` 的 `result_mode` 分别为 `sam3_direct` 和 `functional`。旧启动参数 `--instance-prompt "名称"` 会以该名称启用物体直出。

在本机手动运行，按终端提示完成机器人 SSH 认证，然后打开 [实时网页](http://127.0.0.1:8804)。

```bash
bash scripts/infer_realtime_realman_head_rgbd.sh --record
```

默认通过 SSH 连接 `realman@100.101.162.10:22`。订阅代码直接传给机器人的系统 Python，读取已有的 ROS 2 环境。两种启动方式均在 `/home/realman/ssd/ljc/camera/` 下管理相机进程的临时目录、用户目录、DDS 回环通信配置和 ROS 日志。按 Ctrl+C 会结束本次订阅。

程序读取 `/head_cam/color/image_raw/compressed` 和 `/head_cam/depth/image_raw`，根据 ROS 消息时间戳配对，使用两路 `camera_info` 记录标定。真机发布 640×480 的 JPEG 和 16UC1 深度图，两路均位于 `head_cam_color_optical_frame`。默认每秒最多回传 5 对，可用 `--fps` 调整传输上限。分辨率和相机曝光由机器人已有的发布节点决定。

两种模式都使用 RGB 进行推理。网页的“下载深度 PNG”对应当前显示的结果帧。勾选“开启记录”或启动时加 `--record` 后，每次推理的 RGB、16 位无损 `depth.png`、掩膜及 `result.json` 存入 `data/realman_head_rgbd/<会话>/frame_<序号>/`。`result.json` 的 `camera` 字段包含两路时间戳、时间差、深度单位和相机标定。手动点击“保存本次结果”也会保存同帧深度。

### 3D 点云

RGB-D 模式的网页在两张预览图下方提供 WebGL 点云窗口。折叠窗口即停止请求点云。

| 网页操作 | 效果 |
| --- | --- |
| 跟随结果 | 默认开启“仅显示可供性区域”，点云会自动去除离群点，围绕目标居中并按窗口大小缩放。SAM 3 直出时，开关为“仅显示物体实例”。 |
| 稠密预览 | 区域视图默认开启。浏览器在同一实例的连通区域内估算缺失深度，按约 12,000 个点的目标密度显示，实测点更密时保留原密度。关闭可查看过滤后的实测点。 |
| 关闭区域开关 | 恢复同一帧的全部有效深度点，可选“识别叠加”或“RGB 原色”。切换时保留旋转角度，重新取景。 |
| 实时点云 | 用最新一对 RGB-D 生成原色点云。模型加载中、暂停自动推理时也可使用。 |
| 拖动、右键拖动、滚轮或双指 | 分别旋转、平移、缩放。点击“复位视角”恢复初始视角。 |
| 下载实测 PLY | 区域视图导出过滤后的实测点，保留 RGB 原色和相机坐标。全景视图导出整帧有效深度点和当前着色。 |

“有效深度”显示识别区域内有深度的像素数与区域总像素数。浏览器按实例统计深度中位数和绝对偏差中位数（MAD），去掉深度异常点，并检查同一实例内的相邻像素，滤除孤立点。窗口左下角显示最终点数与剔除数量。点数很少时可对照同帧 RGB 和深度图检查目标是否完整入镜。[瓶子实测画面](./figures/realman_bottle_cloud.png)

实测点只来自非零深度。稠密预览用过滤后的深度作为固定参考，在掩膜内部填补空洞并对深度与 RGB 做双线性插值。估算点仅用于查看画面内的轮廓，缺少实测参考的独立区域保持空白。目标被画面边缘裁切时，需要让目标完整入镜才能看到完整轮廓。[瓶身预览](./figures/realman_bottle_dense.png) · [双门预览](./figures/realman_doors_dense.png)

真机的两路相机内参相同，畸变系数为 0。由 16UC1 毫米深度生成光学坐标系下的点，`Z = depth × 0.001`，`X = (u - cx) × Z / fx`，`Y = (v - cy) × Z / fy`。PLY 单位为米，X 向右、Y 向下、Z 向前，视角变化不改变导出坐标。点云仅代表这一帧可见的表面。未进行机器人基座坐标变换或多帧融合。

### 机器人本机运行

在客户端终端执行以下命令，保持 SSH 会话打开。命令在机器人运行推理并将网页转发到客户端的 [18804 端口](http://127.0.0.1:18804/)。按 Ctrl+C 结束。

```bash
ssh -t -L 127.0.0.1:18804:127.0.0.1:8804 realman@100.101.162.10 \
  'cd ~/ssd/ljc/KeyProjcet_Affordance && bash scripts/infer_realman_on_robot.sh --object fridge --action open'
```

已登录机器人时，在 `~/ssd/ljc/KeyProjcet_Affordance` 手动运行 `bash scripts/infer_realman_on_robot.sh`。原入口 `bash scripts/infer_realtime_realman_head_rgbd.sh` 在该目录下也会自动使用本机订阅。可追加 `--paused` 等待单次推理，或用 `--direct-object --object "refrigerator door"` 直出门面实例。默认监听机器人 `127.0.0.1:8804`。推理服务器和机器人各自使用自己的端口与结果目录。

2026-12-12 在 Orin 真机上实测，模型加载完成后首次 `fridge / open` 推理含内核预热，用时 81.43 秒，第二次用时 4.45 秒。SAM 3 直出 `refrigerator door` 单次用时 2.63 秒。相机采集与推理独立，等待模型时可切换到实时点云。[机器人端实测记录](./进展记录.md)

### 机器人环境

Orin 使用 ARM64、CUDA 12.6，推理环境使用 Python 3.10、Jetson 版 PyTorch 2.8.0 和 torchvision 0.23.0。机器人端的文件以 `~/ssd/ljc` 为根目录。

| 路径 | 内容 |
| --- | --- |
| `KeyProjcet_Affordance/` | 项目、模型、推理日志与保存结果 |
| `conda/`、`envs/partglee/`、`envs/valen-4b-sft/` | Miniconda、PartGLEE 和 Valen/SAM 3 的独立前缀环境 |
| `home/`、`tmp/`、`pkgs/`、`logs/` | 进程私有 HOME、临时文件、Conda 包和部署日志 |
| `cuda-include/`、`downloads/verified/` | 补充的 CUDA 12.6 开发头文件与 ARM64 版 PyTorch、torchvision、Triton 安装包 |

两个环境的实际包版本分别保存在 `logs/partglee-packages.txt` 和 `logs/valen-packages.txt`。权重哈希清单为 `models.sha256`，在机器人项目根目录运行 `sha256sum -c ../models.sha256` 即可核对。

启动脚本直接使用环境的 Python，无需修改登录配置。ROS 2 订阅在独立进程中使用系统 Python 及产品自带环境，只读取现有相机话题。重编译扩展时在机器人执行以下命令。

```bash
cd ~/ssd/ljc
root="$PWD"
export HOME="$root/home" TMPDIR="$root/tmp" CPATH="$root/cuda-include"
export CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.7
export PATH="$root/envs/partglee/bin:$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export FORCE_CUDA=1 MAX_JOBS=3 CFLAGS="-O2 -g0" CXXFLAGS="-O2 -g0"
cd KeyProjcet_Affordance/src/third_party/PartGLEE
python setup.py build_ext --inplace
cd projects/PartGLEE/partglee/models/pixel_decoder/ops
python setup.py build_ext --inplace
```

## Mac RGB 采集与 TCP 模式

在 Mac 上准备带 OpenCV、PyObjC AVFoundation 的 Python 环境，并允许终端使用相机。在 Mac 的项目根目录启动采集：

```bash
CAMERA_PYTHON=/path/to/camera-env/bin/python bash scripts/capture_mac_rgb.sh --device realsense
```

采集端绑定本机 18814 端口，状态、PID 和检查图写入 `data/mac_camera/`。在 Mac 的另一个终端建立 SSH 转发，将 `user@inference-server` 替换为推理服务器的登录地址：

```bash
ssh -NT -o ExitOnForwardFailure=yes \
  -R 127.0.0.1:2224:127.0.0.1:18814 \
  -L 127.0.0.1:18804:127.0.0.1:8804 user@inference-server
```

在服务器的项目根目录运行：

```bash
bash scripts/infer_realtime_remote_sam3_evidence.sh --camera-tcp-port 2224 --web-host 127.0.0.1 --record
```

在 Mac 浏览器打开 [实时网页](http://127.0.0.1:18804)。推理服务器、SSH 和采集进程均由各自终端的 Ctrl+C 停止。

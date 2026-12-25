# RealMan 真机发布与回退

`server` 是研发分支，`robot` 对应设备上已验证的推理版本。两个分支分别推进。开发、导出、基准测试和实验记录都在 `server`。机器人只需原版、优化版两个手动入口，使用方法见[部署说明](setup.md#机器人本机运行)。

## 生成候选版本

在推理服务器的 `server` 工作区先提交拟发布的修改。以下命令从该提交生成独立的 Git 文件树，基于上一个 `robot` 提交创建本地候选。使用已更新的远程跟踪分支。

```bash
git fetch keyproject robot
source_commit=$(git rev-parse HEAD)
tree=$(python src/deploy/robot_tree.py "$source_commit")
previous=$(git rev-parse keyproject/robot)
candidate=$(git commit-tree "$tree" -p "$previous" -m "RealMan 部署，来源 $source_commit")
git diff --stat "$previous" "$candidate"
git ls-tree -r --name-only "$candidate" scripts
```

[部署清单](../src/deploy/robot_tree.py)使用临时 Git 索引，只读取已提交的文件，不会改动当前工作区。新增运行时依赖时同步更新清单。真机专用 README 和协作规范来自 `src/deploy/robot-*.md`。PartGLEE 只注册推理用的 Swin 主干，保留类别常量、配置和重编译扩展所需的源文件。

## 新机准备

当前设备为 `realman@100.112.198.97`，正式目录为 `~/ke2/affordance`。该路径经 `~/ke2` 指向 NVMe。首次部署先在空目录准备候选，复测完成后再登记 Git 分支。后续更新在同一 NVMe 分区的独立目录验证。不要让候选与在用的推理进程争用设备内存和相机。

- 将[模型目录](setup.md#模型文件)和 [YOLOE 离线文件](setup.md#离线权重与导出)放入 `model/`。本机已有校验清单，在项目根目录执行 `sha256sum -c .runtime/models.sha256`。
- 为 `.runtime/envs/partglee` 和 `.runtime/envs/valen-4b-sft` 各准备独立 Python 3.10.22 环境和 Jetson CUDA 版 PyTorch 2.8.0、torchvision 0.23.0。PyTorch 来自设备上已验证支持 SM 8.7 的安装副本。torchvision 使用清单指定的 Jetson CUDA wheel，已核对 SHA-256。同版本的 CPU wheel 无法运行 YOLOE 的 CUDA NMS。两个环境依赖清单分别见 `config/requirements-orin-partglee.txt` 和 `config/requirements-orin-valen-4b-sft.txt`。优化版的 Valen 语言模型使用 CUDA Graph。该环境需包含清单中的 flash-linear-attention、fla-core 和 Triton，否则 Qwen3.5 可能在图捕获时触发 CPU 到 GPU 的张量复制。用各环境的 `python -m pip check` 验证依赖。
- 将 CUDA 12.6 编译器和开发文件放在 `.runtime/cuda-12.6/`。保留设备驱动、系统 CUDA 运行库及设备已配置的 `/rm_nvme/recordings/cuda-runtime-12.6`。按[机器人环境](setup.md#机器人环境)编译两个 ARM64 扩展。仅代码更新、依赖兼容时，候选目录可链接已有的 `.runtime` 与 `model`，复制同版本的两个扩展。变更 CUDA、PyTorch 或扩展源码后在独立环境重编译。
- 系统 Python 在独立进程中加载 ROS 2 Humble 和机器人工作区。订阅 `/head_wide_cam` 的 JPEG、16UC1 深度与相机内参。推理程序仅读取话题，退出后关闭订阅。无需修改系统服务或设置开机自启。

## 真机验证

将候选代码传到设备上的新目录，准备好上面的环境和模型。下例在推理服务器项目根目录执行。验证用的瓶子图单独放入候选目录的 `.runtime/0021.jpg`，原图对应 `data/runs/20261217_orin_speed/frames/0021.jpg`，不进入 Git。

```bash
device=realman@100.112.198.97
stage="ke2/affordance-check-${candidate:0:12}"
git archive "$candidate" | gzip | ssh "$device" "mkdir '$stage' && tar -xzf - -C '$stage'"
```

环境与权重准备好后，将服务器上的验证程序通过标准输入传入，程序不写入部署代码。

```bash
ssh "$device" "cd '$stage' && source src/launch/realman_env.sh && \"\$CONDA_ROOT/envs/partglee/bin/python\" -u - .runtime/0021.jpg" < test/verify_robot_release.py
```

[验收程序](../test/verify_robot_release.py)检查两个入口、三种模型配置的保存帧推理，以及真机优化版的网页、单次推理、掩膜和点云。保存帧检查 SAM 3 瓶身分割仅调用前景模型，YOLOE 仍执行三阶段，两者输出均非空。真机当前画面可能没有瓶子或可匹配的瓶盖，空掩膜应与推理报错分开记录。验收结束自动关闭本次启动的服务。

## 发布和回退

验证通过后才推送候选提交。先保存当前设备的提交号及兼容的二进制扩展。以下命令在研发服务器执行。

```bash
git push keyproject "$candidate:refs/heads/robot"
git ls-remote --heads "$(git remote get-url --push keyproject)" refs/heads/robot
```

设备端只跟踪 `robot`。已有仓库可在确认工作区干净、推理服务退出后执行 `git pull --ff-only origin robot`。设备不具备 GitHub 认证时，可由服务器生成 Git bundle 并通过 SSH 传输。不要把服务器私钥或访问令牌复制到机器人。

核对真机 `git status -sb`、`git rev-parse HEAD` 和远程 `robot` 提交，执行两个入口的 `--dry-run`。更新失败时保留上一版代码和环境，发布回退采用恢复上一版文件树的新提交，保持历史可追溯。首次部署前若目标目录为空，保留新建目录和部署日志即可，无旧版本可切回。部署结果记录在 `server` 的[进展记录](进展记录.md)。

# RealMan 机器人部署规范

- `robot` 是 RealMan Orin 真机的部署分支。只保留本机 ROS 2 采集、推理、网页、点云、Python API、运行配置和所需依赖。模型、日志、数据、缓存、编译产物和凭据不得提交。
- `scripts/` 仅保留手动启动的 `infer_realman_on_robot_original.sh` 和 `infer_realman_on_robot_optimized.sh`，分别固定使用 `standard` 和 `orin`。共用实现放入 `src/`。网页保留日志窗口和复制按钮。
- 所有开发、修复、测试、导出、研究和进展记录在 `server` 完成。使用该分支的 `src/deploy/robot_tree.py` 构建候选版本，不将整条 `server` 分支合并到这里，不在真机直接开发。
- 候选版本在独立目录通过真机验证后才能发布。保留旧版本和设备资源，确认真机当前分支为 `robot`、提交与远程相同、工作区干净。在 `server` 的 `doc/进展记录.md` 记录版本、验证条件和回退位置。
- 界面简洁实用，避免不必要的防御性逻辑。未要求时不做额外回测。相机只读，手动启动，不改变机器人已有服务。

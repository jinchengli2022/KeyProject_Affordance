"""Remote RGB → text-guided foreground → PartGLEE parts → Valen-4B mask."""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
from pathlib import Path

from ..paths import PROJECT, realtime_paths
from .profiles import load_pipeline
from .prompts import load_defaults
from .server import Runtime, make_server
from .transport import LocalRealManHeadCamera, RealManHeadCamera, SSHCamera, TCPCamera


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in realtime_paths().items():
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=default)
    parser.add_argument("--record-dir", type=Path)
    if robot_profile := os.environ.get("AFFORDANCE_ROBOT_PROFILE"):
        parser.set_defaults(profile=robot_profile)
        parser.description = f"RealMan 本机推理，当前脚本使用 {robot_profile} 配置。"
    else:
        parser.add_argument("--profile", choices=("standard", "orin"), default="standard",
                            help="推理配置，默认使用 standard")
    parser.add_argument("--foreground", choices=("sam3", "yoloe"), default="sam3")
    parser.add_argument("--keep-warm", action="store_true",
                        help="暂停期间保持 GPU 活跃，减少间歇单次推理等待，增加待机功耗")
    parser.add_argument("--ssh-host")
    parser.add_argument("--ssh-port", type=int)
    parser.add_argument("--ssh-user")
    parser.add_argument("--remote-python")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera-tcp-port", type=int, help="通过 SSH 反向隧道接入桌面 RGB 流，仅连接 127.0.0.1")
    source.add_argument("--realman-head", action="store_true", help="通过 SSH 读取 RealMan 头部 ROS 2 RGB-D")
    source.add_argument("--realman-local", action="store_true", help="在 RealMan 上直接订阅头部 ROS 2 RGB-D")
    parser.add_argument("--serial", default="")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--web-host", default="0.0.0.0")
    parser.add_argument("--web-port", type=int, default=8804)
    parser.add_argument("--object", default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--direct-object", action="store_true", help="仅用前景模型按 --object 输出所有目标实例")
    mode.add_argument("--instance-prompt", help="兼容旧命令，相当于 --direct-object --object 名称")
    parser.add_argument("--action", default=None)
    parser.add_argument("--infer-interval", type=float, default=0)
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--record", action="store_true", help="启动时开启逐次输入/结果记录；也可在网页切换")
    source.add_argument("--source-image", type=Path, help="本地 RGB 检查模式；不连接 SSH/相机")
    parser.add_argument("--dry-run", action="store_true", help="检查本地路径和配置，不加载 GPU、连接 SSH 或写结果")
    args = parser.parse_args(argv)
    args.realman_head = args.realman_head or args.realman_local
    camera_defaults = {
        "ssh_host": ("127.0.0.1", "100.101.162.10"), "ssh_port": (2222, 22),
        "ssh_user": (os.environ.get("USER", "ljc"), "realman"),
        "remote_python": ("/home/ljc/miniconda3/envs/realsense-capture/bin/python", "/usr/bin/python3"),
        "fps": (15, 5), "record_dir": (PROJECT / "data/realsense_sam3", PROJECT / "data/realman_head_rgbd"),
    }
    for key, (default, robot_default) in camera_defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, robot_default if args.realman_head else default)
    try:
        for key, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, key, value.expanduser().resolve())
        if args.realman_local:
            for path in (args.output, args.record_dir):
                if not path.is_relative_to("/home/realman/ssd/ljc"):
                    raise ValueError("机器人上的结果与记录目录必须位于 /home/realman/ssd/ljc 下")
        config = load_pipeline(args.pipeline_config, args.profile, args.foreground, args.keep_warm)
        defaults = load_defaults(args.prompt_config, args.profile)
        args.object = args.object or defaults["object"]
        if args.instance_prompt:
            args.object, args.direct_object = args.instance_prompt, True
        args.action = args.action or defaults["action"]
        for path in [args.partglee_python, args.valen_python, args.partglee_weights,
                     args.partglee_root / "projects/PartGLEE/partglee/PartGLEE.py",
                     args.clip_model / "config.json", args.valen_model / "config.json"]:
            if not path.is_file():
                raise ValueError(f"文件不存在：{path}")
        for name in ("partglee_python", "valen_python"):
            if not os.access(getattr(args, name), os.X_OK):
                raise ValueError(f"Python 不可执行：{getattr(args, name)}")
        for folder in (args.clip_model, args.valen_model):
            if not list(folder.glob("*.safetensors")) and not list(folder.glob("*.bin")):
                raise ValueError(f"缺少模型权重：{folder}")
        if args.output.exists() and not args.output.is_dir():
            raise ValueError("output 必须是目录")
        if args.record_dir.exists() and not args.record_dir.is_dir():
            raise ValueError("record-dir 必须是目录")
        if not 1 <= args.web_port <= 65535 or not 1 <= args.ssh_port <= 65535:
            raise ValueError("端口必须为 1–65535")
        if args.camera_tcp_port is not None and not 1 <= args.camera_tcp_port <= 65535:
            raise ValueError("camera-tcp-port 必须为 1–65535")
        if min(args.width, args.height, args.fps) <= 0 or not 1 <= args.jpeg_quality <= 100:
            raise ValueError("采集宽高/FPS 必须为正数，JPEG quality 必须为 1–100")
        if args.warmup < 0 or not 0 <= args.infer_interval <= 3600:
            raise ValueError("warmup 必须 >= 0；infer-interval 必须为 0–3600 秒")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.ssh_user) or args.ssh_user.startswith("-"):
            raise ValueError("SSH 用户名称无效")
        if not re.fullmatch(r"[A-Za-z0-9_.:%\[\]-]+", args.ssh_host) or args.ssh_host.startswith("-"):
            raise ValueError("SSH 主机名称无效")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        if not os.environ["CUDA_VISIBLE_DEVICES"].strip() or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
            raise ValueError("本入口使用单卡，请只设置一个 CUDA_VISIBLE_DEVICES 编号")
        if config["vocabulary"] != {"objects": ["object"], "parts": ["part"]}:
            raise ValueError("实时加速入口的 PartGLEE 使用 object / part 通用词表")
        if config.get("functional_method") != "direct_role":
            raise ValueError("实时入口使用 direct_role 功能判断")
        if args.foreground == "yoloe":
            for path in (args.yoloe_model, args.yoloe_model.with_name("mobileclip_blt.ts"),
                         args.clip_model / "tokenizer.json"):
                if not path.is_file():
                    raise ValueError(f"缺少 YOLOE 文件：{path}")
        else:
            from .sam3_worker import validate_config
            validate_config(config["sam3"])
            if not args.sam3_python.is_file() or not os.access(args.sam3_python, os.X_OK):
                raise ValueError(f"SAM3 Python 不可执行：{args.sam3_python}")
            for name in ("config.json", "processor_config.json", "tokenizer_config.json"):
                if not (args.sam3_model / name).is_file():
                    raise ValueError(f"缺少 SAM3 模型文件：{args.sam3_model / name}")
            if not list(args.sam3_model.glob("*.safetensors")):
                raise ValueError(f"缺少 SAM3 模型权重：{args.sam3_model}")
        if config.get("function_batch_size") != "all" and (
                type(config.get("function_batch_size")) is not int or config["function_batch_size"] < 1):
            raise ValueError("function_batch_size 必须为正整数或 all")
        if isinstance(config["function_threshold"], bool) or not 0 <= config["function_threshold"] <= 1:
            raise ValueError("function_threshold 必须为 0–1")
        if config["partition"]["max_regions"] < 1:
            raise ValueError("max_regions 必须为正数")
        if args.source_image:
            from PIL import Image
            with Image.open(args.source_image) as image:
                image.verify()
        elif not args.camera_tcp_port and not args.realman_local and not shutil.which("ssh"):
            raise ValueError("未找到 SSH 客户端")
        runtime = Runtime(args, config, defaults)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return args, runtime


def main():
    args, runtime = parse_args()
    if args.dry_run:
        print(json.dumps({
            "paths_and_config": "ok", "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "profile": args.profile, "pipeline_config": str(args.pipeline_config), "prompt_config": str(args.prompt_config),
            "initial_query": runtime.settings, "acceleration": runtime.config["acceleration"],
            "foreground_selector": runtime.config["foreground_selector"],
            args.foreground: {
                **runtime.config[args.foreground], "model": str(getattr(args, f"{args.foreground}_model")),
                "python": str(args.valen_python if args.foreground == "yoloe" else args.sam3_python),
            },
            "functional_method": runtime.function_method,
            "recording": {"enabled": runtime.recording, "directory": str(runtime.record_dir)},
            "url": f"http://127.0.0.1:{args.web_port}", "source": runtime.source,
        }, ensure_ascii=False, indent=2))
        return
    try:
        server = make_server(runtime)
    except OSError as exc:
        raise SystemExit(f"无法监听 {args.web_host}:{args.web_port}：{exc}。可修改 WEB_PORT 或传 --web-port。")

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        if not args.source_image:
            if args.realman_head:
                runtime.camera = LocalRealManHeadCamera(args) if args.realman_local else RealManHeadCamera(args)
            else:
                runtime.camera = TCPCamera(args) if args.camera_tcp_port else SSHCamera(args)
            runtime.camera.connect()
        runtime.log(f"推理配置 · {args.profile}")
        if args.keep_warm:
            runtime.log("GPU 保温已开启，暂停推理时仍会消耗额外电量。")
        runtime.start()
        print(f"网页：http://127.0.0.1:{args.web_port}（监听 {args.web_host}）", flush=True)
        print("可在网页编辑查询与 Valen prompt。Ctrl+C 释放相机及所有模型进程。", flush=True)
        server.serve_forever(poll_interval=0.25)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"SSH 连接失败（{exc.returncode}）：{args.ssh_user}@{args.ssh_host}:{args.ssh_port}。"
                         "请检查相机主机、反向 SSH 转发及认证。") from None
    except KeyboardInterrupt:
        print("\n正在关闭相机订阅并释放 GPU…", flush=True)
    finally:
        runtime.close()
        server.server_close()


if __name__ == "__main__":
    main()

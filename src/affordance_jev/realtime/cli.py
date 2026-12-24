"""Shared inference settings and web service for the robot and the development server."""
import argparse
import json
import os
import signal
import threading
from pathlib import Path

from ..paths import PROJECT, realtime_paths
from .profiles import load_pipeline
from .prompts import load_defaults
from .server import Runtime, make_server


def inference_parser(description):
    parser = argparse.ArgumentParser(description=description)
    for name, default in realtime_paths().items():
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=default)
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--foreground", choices=("sam3", "yoloe"), default="sam3")
    parser.add_argument("--keep-warm", action="store_true",
                        help="暂停期间保持 GPU 活跃，减少间歇单次推理等待，增加待机功耗")
    parser.add_argument("--web-port", type=int, default=8804)
    parser.add_argument("--object", default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--direct-object", action="store_true", help="仅用前景模型按 --object 输出所有目标实例")
    mode.add_argument("--instance-prompt", help="兼容旧命令，相当于 --direct-object --object 名称")
    parser.add_argument("--action", default=None)
    parser.add_argument("--record", action="store_true", help="另存网页手动与 API 查询的完整输入和结果")
    parser.add_argument("--dry-run", action="store_true", help="检查本地路径和配置，不加载 GPU、接入相机或写入结果")
    return parser


def create_runtime(parser, args):
    try:
        for key, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, key, value.expanduser().resolve())
        if args.realman_local:
            for path in (args.output, args.record_dir):
                if not path.is_relative_to(PROJECT):
                    raise ValueError(f"机器人上的结果与记录目录必须位于 {PROJECT} 下")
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
        if not 1 <= args.web_port <= 65535:
            raise ValueError("网页端口必须为 1–65535")
        if args.realman_local and (not 1 <= args.api_port <= 65535 or args.api_port == args.web_port):
            raise ValueError("API 端口必须为 1–65535，且不能与网页端口相同")
        if args.fps <= 0:
            raise ValueError("FPS 必须为正数")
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
        runtime = Runtime(args, config, defaults)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return args, runtime


def serve(args, runtime, camera_class):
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
            "api_port": args.api_port if args.realman_local else None,
        }, ensure_ascii=False, indent=2))
        return
    try:
        server = make_server(runtime)
    except OSError as exc:
        raise SystemExit(f"无法监听 {args.web_host}:{args.web_port}：{exc}。可传 --web-port 修改端口。")

    api = None
    if args.realman_local:
        try:
            api = make_server(runtime, api=True)
        except OSError as exc:
            server.server_close()
            raise SystemExit(f"无法监听 127.0.0.1:{args.api_port}：{exc}。可传 --api-port 修改端口。")

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        if api:
            threading.Thread(target=api.serve_forever, args=(0.25,), daemon=True).start()
            print(f"HTTP 推理：http://127.0.0.1:{args.api_port}/api/v1/affordance", flush=True)
        if not args.source_image:
            runtime.camera = camera_class(args)
            runtime.camera.connect()
        runtime.log(f"推理配置 · {args.profile}")
        if args.keep_warm:
            runtime.log("GPU 保温已开启，暂停推理时仍会消耗额外电量。")
        runtime.start()
        print(f"网页：http://127.0.0.1:{args.web_port}（监听 {args.web_host}）", flush=True)
        shutdown = "用启动脚本的 stop 停止后台服务" if args.realman_local else "按 Ctrl+C 停止推理"
        print(f"可在网页编辑查询与 Valen prompt。{shutdown}并释放相机及所有模型进程。", flush=True)
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n正在关闭相机订阅并释放 GPU…", flush=True)
    finally:
        if api:
            api.shutdown()
            api.server_close()
        runtime.close()
        server.server_close()

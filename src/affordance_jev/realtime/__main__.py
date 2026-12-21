"""Development server with SSH, desktop TCP and local input options."""
import os
from pathlib import Path
import re
import shutil
import subprocess

from ..paths import PROJECT
from .cli import create_runtime, inference_parser, serve
from .remote_transport import RealManHeadCamera, SSHCamera, TCPCamera
from .transport import LocalRealManHeadCamera


def parse_args(argv=None):
    parser = inference_parser(__doc__)
    parser.add_argument("--profile", choices=("standard", "orin"), default="standard",
                        help="推理配置，默认使用 standard")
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
    source.add_argument("--source-image", type=Path, help="本地 RGB 检查模式；不连接 SSH/相机")
    args = parser.parse_args(argv)
    args.realman_head = args.realman_head or args.realman_local
    camera_defaults = {
        "ssh_host": ("127.0.0.1", "100.112.198.97"), "ssh_port": (2222, 22),
        "ssh_user": (os.environ.get("USER", "ljc"), "realman"),
        "remote_python": ("/home/ljc/miniconda3/envs/realsense-capture/bin/python", "/usr/bin/python3"),
        "fps": (15, 5), "record_dir": (PROJECT / "data/realsense_sam3", PROJECT / "data/realman_head_rgbd"),
    }
    for key, (default, robot_default) in camera_defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, robot_default if args.realman_head else default)
    args.camera_source = "tcp-over-ssh" if args.camera_tcp_port else "ssh"
    if args.realman_head:
        args.camera_source = "realman-head-rgbd"
    if not 1 <= args.ssh_port <= 65535:
        parser.error("SSH 端口必须为 1–65535")
    if args.camera_tcp_port is not None and not 1 <= args.camera_tcp_port <= 65535:
        parser.error("camera-tcp-port 必须为 1–65535")
    if min(args.width, args.height) <= 0 or not 1 <= args.jpeg_quality <= 100 or args.warmup < 0:
        parser.error("采集宽高必须为正数，JPEG quality 必须为 1–100，warmup 必须 >= 0")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.ssh_user) or args.ssh_user.startswith("-"):
        parser.error("SSH 用户名称无效")
    if not re.fullmatch(r"[A-Za-z0-9_.:%\[\]-]+", args.ssh_host) or args.ssh_host.startswith("-"):
        parser.error("SSH 主机名称无效")
    if not (args.source_image or args.camera_tcp_port or args.realman_local or shutil.which("ssh")):
        parser.error("未找到 SSH 客户端")
    return create_runtime(parser, args)


def main():
    args, runtime = parse_args()
    if args.realman_head:
        camera = LocalRealManHeadCamera if args.realman_local else RealManHeadCamera
    else:
        camera = TCPCamera if args.camera_tcp_port else SSHCamera
    try:
        serve(args, runtime, camera)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"SSH 连接失败（{exc.returncode}）：{args.ssh_user}@{args.ssh_host}:{args.ssh_port}。"
                         "请检查相机主机、反向 SSH 转发及认证。") from None


if __name__ == "__main__":
    main()

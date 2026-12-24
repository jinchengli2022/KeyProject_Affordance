"""On-device inference with the RealMan ROS 2 head camera."""
import os

from ..paths import PROJECT
from .cli import create_runtime, inference_parser, serve
from .transport import LocalRealManHeadCamera


def main():
    profile = os.environ["AFFORDANCE_ROBOT_PROFILE"]
    parser = inference_parser(f"RealMan 本机推理，当前脚本使用 {profile} 配置。")
    parser.set_defaults(profile=profile, realman_local=True, camera_source="realman-head-rgbd",
                        source_image=None, record_dir=PROJECT / "data/realman_head_rgbd")
    parser.add_argument("--fps", type=int, default=5, help="每秒最多读取的 RGB-D 帧数")
    parser.add_argument("--web-host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int, default=8805, help="本机 HTTP 推理端口")
    args = parser.parse_args()
    args, runtime = create_runtime(parser, args)
    serve(args, runtime, LocalRealManHeadCamera)


if __name__ == "__main__":
    main()

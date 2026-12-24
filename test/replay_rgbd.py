"""Serve recorded RGB-D frames through the normal Orin workers and loopback viewer."""
import argparse
import json
import signal
from itertools import cycle
from pathlib import Path

from affordance_jev.realtime.__main__ import parse_args
from affordance_jev.realtime.server import make_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    opts, extra = parser.parse_known_args()
    args, runtime = parse_args(["--profile", "orin", "--realman-local",
                                "--web-host", "127.0.0.1", "--web-port", "18814", *extra])
    frames = []
    for path in sorted(opts.recording.glob("*/rgb.jpg")):
        meta = json.loads(path.with_name("result.json").read_text())["camera"]
        meta["camera"]["name"] = "RGB-D 保存帧回放 · " + meta["camera"]["name"]
        meta["replay"] = path.parent.name
        jpeg = path.read_bytes()
        png = path.with_name("depth.png")
        depth = png.read_bytes() if png.exists() else None
        frames.append((meta, jpeg, len(jpeg) + len(depth or b""), depth))
    if not frames:
        parser.error("未找到 */rgb.jpg")

    def replay():
        for frame in cycle(frames):
            runtime.receive(*frame)
            if runtime.stop.wait(1 / args.fps):
                break

    def stop(*_):
        raise KeyboardInterrupt

    args.realman_local = False  # Saved ROS stamps predate the click. Pin the current replay frame.
    runtime.capture_loop = replay
    server = make_server(runtime)
    signal.signal(signal.SIGTERM, stop)
    try:
        runtime.log(f"RGB-D 回放 · {len(frames)} 帧 · {args.foreground}")
        runtime.start()
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        runtime.close()
        server.server_close()


if __name__ == "__main__":
    main()

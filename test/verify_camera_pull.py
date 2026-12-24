"""Check local pull scheduling with the HTTP handlers, synthetic RGB-D and no GPU."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np
from PIL import Image

from API import get_affordance, get_affordance_details
from affordance_jev.realtime.server import encode_image, make_server
from verify_object_api import Backend
from verify_web_history import runtime


class Camera:
    def __init__(self):
        self.requests = []
        self.errors = []
        self.gate = threading.Event()
        self.gate.set()

    def start(self):
        return self

    def take(self, stream, rgbd, since, deadline):
        self.requests.append((rgbd, since))
        if not self.gate.wait(max(0, deadline - time.monotonic())):
            return None
        time.sleep(.02)
        now = time.time_ns()
        info = dict(width=48, height=32, frame_id="test", k=[20, 0, 0, 0, 20, 0, 0, 0, 1])
        meta = dict(color_stamp_ns=now, color_frame_id="test", remote_time=time.time(),
                    camera=dict(width=48, height=32, name="test", color_info=info))
        jpeg = encode_image(Image.new("RGB", (48, 32), "steelblue"))
        if not rgbd:
            return meta, jpeg, len(jpeg)
        meta["camera"]["depth_info"] = info
        meta.update(depth_stamp_ns=now, depth_frame_id="test", depth_unit_m=0.001)
        depth = encode_image(Image.fromarray(np.full((32, 48), 1260, np.uint16)), "PNG")
        return meta, jpeg, len(jpeg) + len(depth), depth

    def close(self):
        self.gate.set()


def verify(folder):
    app = runtime(folder)
    app.args.source_image = None
    app.args.realman_local = True
    app.source = "realman-head-rgbd"
    app.camera = Camera()
    server = make_server(app)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["AFFORDANCE_WEB_PORT"] = str(server.server_port)
    url = f"http://127.0.0.1:{server.server_port}"

    def read(path):
        with urlopen(url + path, timeout=6) as response:
            return response.read()

    def camera():
        return json.loads(read("/api/status"))["camera"]

    def wait_for(test):
        with app.condition:
            assert app.condition.wait_for(test, timeout=4)

    with patch("affordance_jev.realtime.backend.Backend", Backend):
        app.start()
        try:
            calls = app.camera.requests
            for _ in range(4):
                assert camera()["state"] == "standby"
            assert not calls
            rgb, points = get_affordance(object="牛奶瓶")
            assert len(calls) == 1 and calls[0][0] and camera()["sequence"] == 1
            assert rgb.shape == (32, 48, 3) and rgb.dtype == np.uint8
            assert points.shape == (1, 6) and points.dtype == np.float32
            np.testing.assert_allclose(points[0, :3], [0, 0, 1.26])
            entry = app.history.entries("recent", 0)["items"][0]

            def pixels(name):
                return np.asarray(Image.open(io.BytesIO(app.history.read(entry["key"], name))))

            np.testing.assert_array_equal(rgb, pixels("overlay.jpg"))
            np.testing.assert_array_equal(points[0, 3:], pixels("input.jpg")[0, 0])
            assert read("/api/live.jpg").startswith(b"\xff\xd8") and not camera()["has_depth"]
            assert len(gzip.decompress(read("/api/live/cloud.bin"))) > 48 * 32 * 2
            assert camera()["has_depth"] and [v[0] for v in calls] == [True, False, True]
            app.control({"mode": "once"})
            wait_for(lambda: app.latest_id and not app.busy)
            assert len(calls) == 4 and app.result(app.latest_id)["frame"].sequence == 4
            app.camera.gate.clear()
            with ThreadPoolExecutor(3) as pool:
                api = pool.submit(get_affordance_details, "杯子")
                wait_for(lambda: app.awaiting_frame)
                previews = [pool.submit(read, "/api/live.jpg") for _ in range(2)]
                wait_for(lambda: len(app.live_waiters) == 2)
                app.camera.gate.set()
                assert api.result()["sequence"] == 5 and all(p.result() for p in previews)
                assert len(calls) == 5
            for mode in ("run", "pause"):
                try:
                    app.control({"mode": mode})
                except ValueError:
                    pass
                else:
                    raise AssertionError("Unexpected automatic control")
            n = len(calls)
            assert len(app.history.entries("recent", 0)["items"]) == 3
            time.sleep(.3)
            assert len(calls) == n
            app.camera.gate.clear()
            with patch("affordance_jev.realtime.server.STALE_SECONDS", 0.15):
                assert not read("/api/live.jpg")
                wait_for(lambda: not app.capture_kind)
                assert camera()["state"] == "timeout"
            app.camera.gate.set()
            assert read("/api/live.jpg") and camera()["state"] == "online"
            print("状态轮询零取帧、单次新帧、预览免深度、并发共享、拒绝自动控制及超时恢复通过")
        finally:
            server.shutdown()
            server.server_close()
            app.close()


if __name__ == "__main__":
    with TemporaryDirectory() as path:
        verify(Path(path))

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
from urllib.error import HTTPError
from urllib.request import Request, urlopen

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

    def take(self, stream, rgbd, since, deadline, camera_id):
        self.requests.append((rgbd, since, camera_id))
        if not self.gate.wait(max(0, deadline - time.monotonic())):
            return None
        time.sleep(.02)
        now = time.time_ns()
        info = dict(width=48, height=32, frame_id="test", k=[20, 0, 0, 0, 20, 0, 0, 0, 1])
        meta = dict(color_stamp_ns=now, color_frame_id="test", remote_time=time.time(),
                    camera=dict(id=camera_id, width=48, height=32, name="test", color_info=info))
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
    app.args.api_port = 0
    server = make_server(app, api=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["AFFORDANCE_API_PORT"] = str(server.server_port)
    web = make_server(app)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{web.server_port}"
    api_url = f"http://127.0.0.1:{server.server_port}"

    def query(root, path, body=None, code=200):
        request = Request(root + path, data=None if body is None else json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            assert response.status == code, (path, response.status)
            return json.load(response)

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
            assert query(api_url, "/api/v1/health")["camera"] == "head"
            for path in ["/", "/api/status", "/api/logs", "/api/history", "/api/live.jpg"]:
                query(api_url, path, code=404)
            query(api_url, "/api/control", {"camera": "left_wrist"}, 404)
            query(url, "/api/v1/affordance", {"object": "cup"}, 404)
            query(url, "/api/affordance", {"object": "cup"}, 404)
            query(api_url, "/api/v1/affordance", {"object": "cup", "camera": "right_wrist"}, 400)
            query(url, "/api/control", {"camera": "unknown"}, 400)
            query(url, "/api/control", {"camera": "left_wrist"})
            assert query(api_url, "/api/v1/health")["camera"] == "left_wrist"
            for _ in range(4):
                assert camera()["state"] == "standby"
            assert not calls
            rgb, points = get_affordance(object="牛奶瓶")
            assert len(calls) == 1 and calls[0][0] and camera()["sequence"] == 1
            assert calls[0][2] == "left_wrist"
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
                query(url, "/api/control", {"camera": "right_wrist"}, 409)
                previews = [pool.submit(read, "/api/live.jpg") for _ in range(2)]
                wait_for(lambda: len(app.live_waiters) == 2)
                app.camera.gate.set()
                result = api.result()
                assert result["sequence"] == 5 and result["camera"] == "right_wrist" and all(p.result() for p in previews)
                assert [r[2] for r in calls[4:]] == ["right_wrist", "left_wrist"]
                assert camera()["sequence"] == 6 and app.web_frame.sequence == 4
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
            # Three simultaneous requests use two captures, even with the browser on the head.
            query(url, "/api/control", {"camera": "head"})
            before = len(calls)
            app.camera.gate.clear()
            with ThreadPoolExecutor(3) as pool:
                names = ("冰箱", "牛奶瓶", "水杯")
                futures = [pool.submit(query, api_url, "/api/v1/affordance", {"object": name}) for name in names]
                wait_for(lambda: len(app.awaiting_frame) == 3)
                app.camera.gate.set()
                gap, milk, cup = [f.result() for f in futures]
            assert gap["camera"] == milk["camera"] == "left_wrist" and cup["camera"] == "right_wrist"
            assert gap["sequence"] == milk["sequence"] != cup["sequence"]
            assert gap["object"] == "dark vertical gap on white surface" and gap["action"] is None
            assert (milk["object"], cup["object"]) == ("bottle", "cup") and milk["action"] == cup["action"] == "grasp"
            assert camera()["id"] == "head" and camera()["device"] is None
            assert len({r["history_key"] for r in (gap, milk, cup)}) == 3
            for name, result in zip(names, (gap, milk, cup)):
                assert result["requested_object"] == name
                saved = query(url, f'/api/history/{result["history_key"]}/affordance.json')
                assert saved == result
            assert len(calls) == before + 2
            print("冰箱门缝、牛奶瓶和水杯并发取帧、相机隔离和历史响应一致")
            print("状态轮询零取帧、单次新帧、预览免深度、并发共享、拒绝自动控制及超时恢复通过")
        finally:
            web.shutdown()
            web.server_close()
            server.shutdown()
            server.server_close()
            app.close()


if __name__ == "__main__":
    with TemporaryDirectory() as path:
        verify(Path(path))

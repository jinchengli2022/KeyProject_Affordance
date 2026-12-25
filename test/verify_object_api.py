"""Exercise the loopback Python client and the resident inference queue with synthetic RGB-D."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import threading
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

from API import get_affordance_details
from affordance_jev.realtime.server import make_server, encode_image
from verify_web_history import runtime


class Backend:
    def __init__(self, *args):
        self.events = []

    def load(self, progress):
        self.events.append("load")

    def predict(self, rgb, settings, *, camera_id=None):
        if settings["object"] == "dark vertical gap on white surface":
            assert camera_id == "left_wrist"
        self.events.append(settings["object"])
        time.sleep(0.09)  # New frames arrive while this one is being processed.
        mask = np.zeros((rgb.height, rgb.width), bool)
        mask[0, 0] = True
        result = dict(settings=settings, mask=mask, foreground=mask, seconds=0.09, timing={},
                      regions=[], candidates=[], function_decisions=[], forward_calls={}, error=None,
                      result_mode="functional")
        if settings["direct_object"]:
            result.update(result_mode="sam3_direct", instances=[{"file": "instance_1.png"}],
                          instance_masks=[mask])
        return result

    def close(self):
        pass


def stream(app):
    info = {"width": 48, "height": 32, "k": [20, 0, 0, 0, 20, 0, 0, 0, 1]}
    while not app.stop.wait(0.03):
        # Deliver a stale pair followed by two new ones before the HTTP thread can wake.
        with app.condition:
            camera = app.awaiting_frame[0].camera_id if app.awaiting_frame else app.camera_id
            for offset in (10**9, 0, 0):
                seq = app.sequence + 1
                ts = time.time_ns()
                meta = dict(color_stamp_ns=ts, depth_stamp_ns=ts - offset, color_frame_id="color",
                            depth_frame_id="color", depth_unit_m=0.001,
                            camera=dict(id=camera, color_info=info, depth_info=info))
                image = Image.new("RGB", (48, 32), (seq % 256,) * 3)
                depth = Image.fromarray(np.full((32, 48), 1000 + seq, np.uint16))
                app.receive(meta, encode_image(image), 0, encode_image(depth, "PNG"))


def verify(folder):
    app = runtime(folder)
    app.args.realman_local = True
    app.capture_loop = lambda: stream(app)
    app.args.api_port = 0
    server = make_server(app, api=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    original = app.settings.copy()
    os.environ["AFFORDANCE_API_PORT"] = str(server.server_port)
    with patch("affordance_jev.realtime.backend.Backend", Backend):
        app.start()
        try:
            with ThreadPoolExecutor(3) as pool:
                results = list(pool.map(get_affordance_details, ("冰箱", "杯子", "牛奶瓶")))
            assert app.backend.events.count("load") == 1
            assert app.settings == original and not app.latest_id
            assert len(app.history.entries("recent", 1)["items"]) == 3
            stats = app.status()["inference_timing"]
            assert stats["count"] == 3 and stats["latest"]["trigger"] == "api"
            assert abs(stats["average_seconds"] - 0.09) < 1e-9
            for r, target in zip(results, ("dark vertical gap on white surface", "cup", "bottle")):
                seq = r["sequence"]
                assert seq % 3 == 2 and min(r["color_stamp_ns"], r["depth_stamp_ns"]) >= r["requested_ns"]
                assert r["object"] == target
                assert r["action"] == (None if target == "dark vertical gap on white surface" else "grasp")
                assert r["camera"] == ("right_wrist" if target == "cup" else "left_wrist")
                assert r["rgb"][0, 0, 0] == seq % 256 and r["depth"][0, 0] == 1000 + seq
                assert r["mask"].sum() == 1 and r["mask"].dtype == bool
                np.testing.assert_allclose(r["xyz"], [[0, 0, (1000 + seq) * .001]], rtol=1e-6)
            assert results[0]["result_mode"] == "sam3_direct"
            np.testing.assert_array_equal(results[0]["instance_masks"][0], results[0]["mask"])
            assert get_affordance_details(object="milk bottle")["object"] == "bottle"
            try:
                get_affordance_details("unknown")
            except ValueError as exc:
                assert "object" in str(exc)
            else:
                raise AssertionError("unknown object accepted")
            app.control({"mode": "once", "recording": True})
            with app.condition:
                assert app.condition.wait_for(lambda: app.latest_id and not app.busy, timeout=3)
            web = app.result(app.latest_id)
            assert web["info"]["trigger"] == "web" and web["frame"].sequence % 3 == 2
            assert web["frame"].metadata["depth_stamp_ns"] >= web["info"]["requested_ns"]
            result = get_affordance_details("牛奶瓶")
            assert app.web_frame is web["frame"] and app.status()["input"]["sequence"] == web["frame"].sequence
            recent = app.history.entries("recent", 0)["items"]
            assert [it["trigger"] for it in recent] == ["api", "web"] + ["api"] * 4
            assert recent[0]["sequence"] == result["sequence"]
            for it in recent[:2]:
                assert app.history.read(it["key"], "depth.png").startswith(b"\x89PNG")
            assert app.recorded_count == 2 and len(list(app.record_dir.glob("frame_*"))) == 2
            assert [it["trigger"] for it in app.history.entries("recorded", 0)["items"]] == ["api", "web"]
            assert sum(" · 帧 " in line for line in app.history.lines) == 6
            assert app.history.db.execute("SELECT count(*) FROM queries").fetchone()[0] == 6
            print("同帧 RGB-D、并发查询、直出实例、抓握、点云、历史与网页控制通过")
        finally:
            server.shutdown()
            server.server_close()
            app.close()


if __name__ == "__main__":
    with TemporaryDirectory() as path:
        verify(Path(path))

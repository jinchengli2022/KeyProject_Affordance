"""Exercise web history without a GPU. Run with PYTHONPATH=src python test/verify_web_history.py."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import json
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from PIL import Image

from affordance_jev.paths import realtime_paths
from affordance_jev.realtime.history import LOG_LIMIT, PER_MODE
from affordance_jev.realtime.profiles import load_pipeline
from affordance_jev.realtime.prompts import load_defaults
from affordance_jev.realtime.server import Runtime, encode_image, make_server


def runtime(folder):
    args = Namespace(**realtime_paths(), source_image=True, object="bottle", action="grasp",
                     dry_run=False, paused=True, profile="orin", web_host="127.0.0.1", web_port=0,
                     record_dir=folder / "records")
    args.output = folder / "runs"
    app = Runtime(args, load_pipeline(args.pipeline_config, args.profile), load_defaults(args.prompt_config))
    app.model_state, app.model_message = "ready", "模型已就绪"
    return app


def publish(app, name, auto=False, error=None, empty=False, record=False):
    image = Image.new("RGB", (160, 90), "steelblue")
    mask = np.zeros((image.height, image.width), bool)
    if not empty and not error:
        mask[20:70, 45:80] = True
    depth = encode_image(Image.new("I;16", image.size, 1000), "PNG")
    app.receive({"camera": {"name": "测试", "width": image.width, "height": image.height, "serial": "—"}},
                encode_image(image), 0, depth)
    prediction = dict(settings={**app.settings, "object": name}, result_mode="functional", mask=mask,
                      foreground=mask, seconds=0.123, error=error, regions=[], candidates=[], timing={},
                      function_decisions=[], forward_calls={}, requests={})
    if record:
        app.record_prediction(app.frame, image, prediction, app.revision, app.sequence)
    app.publish(app.frame, image, prediction, app.revision, app.auto_epoch if auto else None)


def verify(folder):
    app = runtime(folder)
    assert app.status()["inference_timing"] == {"count": 0, "average_seconds": None, "latest": None}
    publish(app, "bottle", record=True)
    app.save("1")
    with app.history.db:
        for trigger in ("once", "auto"):
            app.history.db.execute("INSERT INTO queries VALUES (?, ?, ?)",
                                   (trigger, trigger, json.dumps({"trigger": trigger})))
    publish(app, "empty", empty=True)
    publish(app, "error", error="测试错误")
    stats = app.status()["inference_timing"]
    assert stats["count"] == 2 and stats["average_seconds"] == 0.123
    assert stats["latest"] == {"seconds": 0.123, "sequence": 2, "trigger": "web"}
    for i in range(PER_MODE + 1):
        publish(app, f"auto-{i}", auto=True)
    assert app.result("1") is None
    for i in range(LOG_LIMIT + 1):
        app.history.log(str(i))
    app.close()

    app = runtime(folder)
    assert app.status()["inference_timing"]["count"] == 0
    publish(app, "new session")
    server = make_server(app)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def read(path):
        with urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=5) as response:
            return response.read()

    try:
        items = json.loads(read("/api/history"))["items"]
        assert len(items) == 4 and items[0]["object"] == "new session"
        assert items[-1]["object"] == "bottle" and items[-1]["key"] != items[0]["key"]
        assert items[-2]["mask_pixels"] == 0 and not items[-2]["error"] and items[-3]["error"]
        assert all(item["trigger"] == "web" for item in items)
        legacy = json.loads(read("/api/history?source=legacy"))["items"]
        assert [item["trigger"] for item in legacy] == ["auto", "once"]
        assert app.history.db.execute("SELECT count(*) FROM queries").fetchone()[0] == 6
        assert json.loads(read("/api/logs"))["lines"] == [str(i) for i in range(1, LOG_LIMIT + 1)]
        for source in ("saved", "recorded", "recent"):
            key = json.loads(read(f"/api/history?source={source}"))["items"][-1]["key"]
            info = json.loads(read(f"/api/history/{key}/result.json"))["result"]
            assert info["object"] == "bottle"
            for asset in ("mask", "overlay", "rgb", "foreground", "depth"):
                assert read(info[asset + "_url"]).startswith((b"\x89PNG", b"\xff\xd8"))
        for path in ("/api/history?source=bad", "/api/history?source=saved&page=-1",
                     f"/api/history/{key}/history.sqlite3", "/api/history/../input.jpg"):
            try:
                read(path)
            except HTTPError as exc:
                assert exc.code in (400, 404)
            else:
                raise AssertionError(path)
        print("跨会话查询、旧数据隔离、自动推理不保存、空掩膜、失败、日志与归档通过")
    finally:
        server.shutdown()
        app.close()
        server.server_close()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        verify(Path(tmp))

"""Run on a staged RealMan checkout via SSH stdin. Only subscribe to the camera."""
import argparse
import gzip
import json
import os
from pathlib import Path
import struct
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def check_entry(name, expected, *args):
    script = f"scripts/infer_realman_on_robot_{name}.sh"
    cfg = json.loads(subprocess.check_output(["bash", script, *args, "--dry-run"]))
    assert cfg["paths_and_config"] == "ok" and cfg["gpu"] == "0"
    assert cfg["profile"] == expected and cfg["source"] == "realman-head-rgbd"
    print(script, cfg["profile"], cfg["foreground_selector"]["method"], flush=True)
    return script


def check_frame(image):
    # SAM 3 handles bottle grasp itself. YOLOE still uses both downstream workers.
    from API import Affordance
    for profile, source in (("orin", "sam3"), ("orin", "yoloe"), ("standard", "sam3")):
        with Affordance(profile=profile, foreground=source) as model:
            result = model.predict(image, "bottle", "grasp")
            pixels = int(result["mask"].sum())
            print("保存帧", profile, source, pixels, result["timing"], flush=True)
            assert pixels and result["timing"]["foreground"] > 0
            for stage in ("parts", "functions"):
                assert (result["timing"][stage] > 0) == (source == "yoloe")


def check_live(script, port):
    def read(path):
        with urlopen(f"http://127.0.0.1:{port}{path}", timeout=14) as response:
            return response.read()

    assert subprocess.run(["bash", script, "status"]).returncode == 3
    subprocess.run(["bash", script, "start", "--web-port", str(port), "--api-port", str(port + 1),
                    "--object", "bottle",
                    "--action", "grasp"], check=True)
    try:
        # Polling status must not activate the ROS image subscriptions.
        deadline = time.monotonic() + 600
        status = {}
        requested = False
        while time.monotonic() < deadline:
            time.sleep(1)
            subprocess.run(["systemctl", "--user", "is-active", "--quiet",
                            "realman-affordance.service"], check=True)
            try:
                status = json.loads(read("/api/status"))
            except URLError:
                continue
            if status["model"]["state"] == "error":
                raise RuntimeError(status["model"]["error"])
            if status["model"]["state"] == "ready" and not requested:
                assert status["camera"]["state"] == "standby" and status["camera"]["sequence"] == 0
                html = read("/")
                assert b'average-inference-time' in html and b'latest-inference-time' in html
                assert b'timeline.js' not in html and read("/frames.js")
                assert b'data-compare' not in html and b'id="run"' not in html
                assert b'data-cloud=' not in html and b'id="inference-time"' in html
                assert read("/api/live.jpg").startswith(b"\xff\xd8")
                preview = json.loads(read("/api/status"))["camera"]
                assert preview["sequence"] == 1 and not preview["has_depth"]
                assert read("/api/live/cloud.bin")
                cloud = json.loads(read("/api/status"))["camera"]
                assert cloud["sequence"] == 2 and cloud["has_depth"]
                with urlopen(Request(f"http://127.0.0.1:{port}/api/control", data=b'{"mode":"once"}',
                                     headers={"Content-Type": "application/json"}), timeout=14) as response:
                    initial = json.load(response)
                assert initial["input"]["sequence"] == 3
                pinned = read(initial["input"]["rgb_url"])
                assert pinned.startswith(b"\xff\xd8")
                print("输入帧", initial["input"]["sequence"], "提前显示", initial["result"] is None)
                requested = True
                continue
            result = status["result"]
            if requested and result and not status["busy"]:
                if result["error"]:
                    raise RuntimeError(result["error"])
                timing = status["inference_timing"]
                assert timing["count"] == 1 and timing["average_seconds"] == result["seconds"]
                assert timing["latest"]["trigger"] == "web" and timing["latest"]["seconds"] == result["seconds"]
                assert read(result["mask_url"]).startswith(b"\x89PNG")
                packet = gzip.decompress(read(result["cloud_url"]))
                offset = 4 + struct.unpack_from("<I", packet)[0]
                info = json.loads(packet[4:offset])
                assert info["sequence"] == result["sequence"]
                assert result["forward_calls"] == {"foreground": 1, "parts": 0, "functions": 0}
                assert result["bottle_message"]
                count = info["width"] * info["height"]
                assert packet[offset+3*count:] == read(result["rgb_url"]) == pinned
                assert sum(packet[offset+2*count:offset+3*count]) == result["mask_pixels"]
                assert 0 <= result["inference_start_seconds"] <= result["latency_seconds"]
                print("点云内嵌 RGB、标签及帧号一致", info["sequence"], flush=True)
                print("实时 RGB-D", result["sequence"], result["mask_pixels"], result["forward_calls"], flush=True)
                assert b'open-history' in read("/") and read("/history.js")
                entry = json.loads(read("/api/history"))["items"][0]
                assert entry["trigger"] == "web" and entry["sequence"] == result["sequence"]
                info = json.loads(read(f"/api/history/{entry['key']}/result.json"))["result"]
                for key in ("rgb_url", "overlay_url", "mask_url", "depth_url", "foreground_url"):
                    assert info[key].startswith("/api/history/") and read(info[key]) == read(result[key])
                assert any("bottle / grasp" in line for line in json.loads(read("/api/logs"))["lines"])
                print("历史图像、掩膜、深度逐字节一致，日志可读", entry["key"], flush=True)
                subprocess.run(["bash", script, "status"], check=True)
                from API import get_affordance, get_affordance_details
                os.environ["AFFORDANCE_API_PORT"] = str(port + 1)
                for name, target in (("冰箱", "dark vertical gap on white surface"), ("牛奶瓶", "bottle"), ("水杯", "cup")):
                    r = get_affordance_details(object=name)
                    assert min(r["color_stamp_ns"], r["depth_stamp_ns"]) >= r["requested_ns"]
                    assert r["object"] == target and r["action"] == (None if name == "冰箱" else "grasp")
                    assert r["camera"] == ("right_wrist" if name == "水杯" else "left_wrist")
                    assert r["mask"].shape == r["depth"].shape == r["rgb"].shape[:2]
                    assert r["xyz"].shape[1] == 3
                    current = json.loads(read("/api/status"))
                    assert current["session"] == status["session"]
                    assert current["input"] == initial["input"] and current["result"]["id"] == result["id"]
                    assert current["inference_timing"]["latest"] == {
                        "trigger": "api", "sequence": r["sequence"], "seconds": r["seconds"]}
                    latest = json.loads(read("/api/history"))["items"][0]
                    assert latest["trigger"] == "api" and latest["sequence"] == r["sequence"]
                    assert r["history_key"] == latest["key"] and latest["camera"] == r["camera"]
                    assert latest["requested_object"] == name and current["camera"]["id"] == "head"
                    print(name, r["sequence"], r["result_mode"], int(r["mask"].sum()), r["seconds"], flush=True)
                assert r["sequence"] == 6
                import io
                import numpy as np
                from PIL import Image
                rgb, points = get_affordance(object="杯子")
                latest = json.loads(read("/api/history"))["items"][0]
                assert latest["trigger"] == "api" and latest["sequence"] == 7
                overlay = read(f"/api/history/{latest['key']}/overlay.jpg")
                np.testing.assert_array_equal(rgb, np.asarray(Image.open(io.BytesIO(overlay))))
                assert points.dtype == np.float32 and points.shape[1] == 6
                print("叠加图与历史一致", rgb.shape, "实测点云", points.shape)
                return
        raise TimeoutError((status.get("model"), status.get("camera")))
    finally:
        subprocess.run(["bash", script, "stop"], check=True, timeout=70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path, help="机器人已保存的瓶子抓握图像")
    parser.add_argument("--port", type=int, default=18824)
    args = parser.parse_args()
    check_entry("original", "standard")
    optimized = check_entry("optimized", "orin")
    check_entry("optimized", "orin", "--foreground", "yoloe")
    check_frame(args.frame)
    check_live(optimized, args.port)

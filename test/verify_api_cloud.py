"""Compare the Python camera client against the actual browser PLY export."""
import base64
import gzip
import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from API import get_affordance
from affordance_jev.realtime.pointcloud import cloud_packet
from affordance_jev.realtime.server import WEB, encode_image
from affordance_jev.realtime.snapshot import snapshot_result


def compare(page, depth, masks, count):
    height, width = depth.shape
    model = "sam3_direct" if len(masks) > 1 else "functional"
    target = "冰箱" if len(masks) > 1 else "杯子"
    mask = np.logical_or.reduce(masks)
    rgb = Image.new("RGB", (width, height), "steelblue")
    calibration = dict(k=[605.17, 0, 4.6, 0, 607.2, 2.3, 0, 0, 1], width=width, height=height)
    meta = dict(depth_frame_id="head", color_frame_id="head", color_stamp_ns=1, depth_stamp_ns=1,
                depth_unit_m=0.001, camera=dict(color_info=calibration, depth_info=calibration))
    frame = SimpleNamespace(sequence=1, metadata=meta, jpeg=encode_image(rgb),
                            depth_png=encode_image(Image.fromarray(depth), "PNG"))
    info = dict(sequence=1, object=target, action="grasp", seconds=0, timing={},
                result_mode=model, mask_pixels=int(mask.sum()), function_color_rgb=[255, 60, 40])

    def png(m):
        return encode_image(Image.fromarray(m.astype(np.uint8) * 255), "PNG")

    item = dict(frame=frame, info=info, image=rgb, overlay=encode_image(Image.new("RGB", rgb.size, "red")),
                prediction=dict(mask=mask, instance_masks=masks, result_mode=model), mask=png(mask),
                instance_files={f"instance_{i}.png": png(m) for i, m in enumerate(masks)} if len(masks) > 1 else {})
    with patch("API.robot.http.client.HTTPConnection") as connect:
        response = connect.return_value.getresponse.return_value
        response.status = 200
        result = snapshot_result(item, 1)
        assert result["detected"] == bool(mask.any())
        response.read.return_value = json.dumps(result).encode()
        overlay, points = get_affordance(target)
        connect.return_value.request.assert_called_once()
    np.testing.assert_array_equal(overlay, np.asarray(Image.open(io.BytesIO(item["overlay"]))))
    assert points.shape == (count, 6) and points.dtype == np.float32
    data = base64.b64encode(gzip.decompress(cloud_packet(frame, item))).decode()
    n = page.evaluate("""async data => {
        const packet = Uint8Array.from(atob(data), c => c.charCodeAt(0)).buffer;
        const cloud = await window.pointCloud.decode(packet);
        window.pointCloud.present(cloud);
        return cloud.measured.count;
    }""", data)
    assert n == count
    if n:
        with page.expect_download(timeout=4000) as event:
            page.click("#cloud-ply")
        body = event.value.path().read_bytes().split(b"end_header\n", 1)[1]
        ply = np.frombuffer(body, dtype=[("xyz", "<f4", 3), ("colors", "u1", 3)])
        np.testing.assert_array_equal(points[:, :3], ply["xyz"])
        np.testing.assert_array_equal(points[:, 3:], ply["colors"])
    print(target, count, "个实测点与网页一致")


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox", "--enable-unsafe-swiftshader"])
        page = browser.new_page()
        page.set_content((WEB / "index.html").read_text().split("<script")[0])
        page.add_script_tag(path=WEB / "pointcloud.js")
        page.evaluate("document.getElementById('cloud-panel').hidden = false")
        depth = np.zeros((6, 12), np.uint16)
        first = np.zeros_like(depth, bool)
        compare(page, depth, [first], 0)
        first[0, -1] = True
        compare(page, depth, [first], 0)
        depth[0, -1] = 1000
        compare(page, depth, [first], 1)
        first[1:3, :4] = True
        depth[1:3, :4] = [[999, 998, 1000, 0], [1000, 1002, 999, 3500]]
        compare(page, depth, [first], 6)  # Exclude missing, distant and isolated points.
        second = np.zeros_like(first)
        second[1:3, 3:6] = True
        depth[1:3, 3:6] = 2100
        compare(page, depth, [first, second], 12)  # Last instance wins at overlapping pixels.
        browser.close()


if __name__ == "__main__":
    main()

"""Check bottle/cap ownership, task routing, and RGB-D history without a GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import base64

import numpy as np
from PIL import Image

from affordance_jev.realtime.pipeline import predict
from affordance_jev.realtime.prompts import uses_bottle_body
from affordance_jev.realtime.sam3_worker import bottle_body
from affordance_jev.realtime.server import Frame, Query, encode_image
from affordance_jev.realtime.snapshot import object_settings, snapshot_result
from verify_web_history import runtime


def verify(folder):
    app = runtime(folder)
    selected = [{"region_id": 1, "selected": True}, {"region_id": 2, "selected": False}]
    bottles = np.zeros((2, 32, 48), bool)
    bottles[0, 2:30, 4:16] = True
    bottles[1, 2:30, 30:42] = True
    caps = bottles.copy()
    caps[:, 8:] = False
    # The higher-scoring cap belongs to the other bottle.
    body, detail = bottle_body(bottles, selected, caps[::-1], [0.96, 0.81])
    np.testing.assert_array_equal(body, bottles[0] & ~caps[0])
    assert detail["matches"] == [{"region_id": 1, "score": 0.81, "overlap_pixels": 72}]
    missing, reason = bottle_body(bottles, selected, caps[1:], [0.96])
    assert not missing.any() and reason["status"] == "no_matching_cap"
    assert not bottle_body(bottles, selected, [], [])[0].any()
    assert not bottle_body(bottles[[0, 0]], selected, caps[:1], [0.9])[0].any()
    assert not bottle_body(bottles, selected, np.roll(caps[:1], 10, axis=2), [0.9])[0].any()
    empty, no_bottle = bottle_body(bottles[:0], [], [], [])
    assert empty.shape == body.shape and not empty.any() and no_bottle["status"] == "no_bottle"
    assert bottle_body(bottles, selected, bottles[:1], [0.9])[1]["status"] == "empty_body"

    cam, settings = object_settings("牛奶瓶", app.defaults["prompts"])
    assert cam == "left_wrist" and uses_bottle_body("sam3", settings)
    assert not uses_bottle_body("yoloe", settings)
    for change in ({"direct_object": True}, {"action": "open"}, {"object": "cup"}):
        assert not uses_bottle_body("sam3", {**settings, **change})

    image = Image.new("RGB", (48, 32), "steelblue")
    intrinsics = {"width": 48, "height": 32, "k": [20, 0, 0, 0, 20, 0, 0, 0, 1]}
    meta = dict(camera=dict(id=cam, color_info=intrinsics, depth_info=intrinsics), depth_unit_m=.001,
                color_stamp_ns=1, depth_stamp_ns=1, color_frame_id="left", depth_frame_id="left")
    depth = encode_image(Image.new("I;16", image.size, 1000), "PNG")
    frame = Frame(1, meta, encode_image(image), 0, "2026-12-25T00:00:00Z", depth)
    for mask, info in ((body, detail), (missing, reason)):
        def call(cmd, rgb, object_name, direct_object, bottle_grasp):
            assert cmd == "foreground" and bottle_grasp and object_name == "bottle" and not direct_object
            return dict(foreground=bottles[0], body_mask=mask, bottle_body=info, regions=[], decisions=selected,
                        requests=[], timing={"backbone_forward_calls": 1})

        backend = SimpleNamespace(config=app.config, sam3=SimpleNamespace(call=call))
        result = predict(backend, image, settings)
        assert result["forward_calls"] == {"foreground": 1, "parts": 0, "functions": 0}
        query = Query("api", settings, 0, cam, "牛奶瓶")
        item = app.publish(frame, image, result, 0, query=query)
        response = snapshot_result(item, query.requested_ns)
        key = response["history_key"]
        assert app.history_response(key) == response
        assert response["action"] == "grasp" and response["result_mode"] == "functional"
        assert response["detected"] == bool(mask.any())
        assert response["point_cloud"]["shape"] == [mask.sum(), 6]
        cloud = np.frombuffer(base64.b64decode(response["point_cloud"]["data"]), "<f4").reshape(-1, 6)
        assert np.all(cloud[:, 1] >= 8 / 20)
        saved = app.history.read(key, "result.json")
        assert set(saved["models"]) == {"sam3_model"} and saved["bottle_body"] == info
        assert saved["result"]["bottle_message"]
    app.close()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        verify(Path(tmp))
    print("瓶盖归属、空结果、任务分流、实测点云过滤及历史下载通过")

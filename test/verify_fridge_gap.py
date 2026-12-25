"""Verify left-wrist seam selection and the masks consumed by the web, API and history."""
import base64
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from affordance_jev.realtime.foreground import prediction
from affordance_jev.realtime.pipeline import predict
from affordance_jev.realtime.prompts import uses_fridge_gap
from affordance_jev.realtime.server import Frame, Query, encode_image
from affordance_jev.realtime.snapshot import object_settings, snapshot_result
from verify_web_history import runtime


def verify(folder):
    app = runtime(folder)
    cam, settings = object_settings("冰箱", app.defaults["prompts"])
    assert cam == "left_wrist" and uses_fridge_gap("sam3", settings, cam)
    for camera in ("head", "right_wrist", None):
        assert not uses_fridge_gap("sam3", settings, camera)
    assert not uses_fridge_gap("yoloe", settings, cam)
    assert not uses_fridge_gap("sam3", {**settings, "direct_object": False}, cam)
    assert not uses_fridge_gap("sam3", {**settings, "object": "refrigerator door"}, cam)

    # Half-size aligned frame. The best-scoring edge is outside the gripper window.
    shape = (360, 640)
    masks = np.zeros((4, *shape), bool)
    masks[0, :210, 400:410] = True
    masks[1, :100, 340:350] = True  # Does not reach the reference row.
    masks[2, :210, 360:370] = True
    masks[3, :210, 330:340] = True
    scores = np.array([.90, .80, .48, .46])
    boxes = np.zeros((4, 4))
    image = Image.new("RGB", shape[::-1], "steelblue")
    info = dict(width=image.width, height=image.height, k=[500, 0, 0, 0, 500, 0, 0, 0, 1])
    meta = dict(camera=dict(id=cam, color_info=info, depth_info=info), depth_unit_m=.001,
                color_stamp_ns=1, depth_stamp_ns=1, color_frame_id="left", depth_frame_id="left")
    depth = encode_image(Image.new("I;16", image.size, 1000), "PNG")
    frame = Frame(1, meta, encode_image(image), 0, "2026-12-25T00:00:00Z", depth)

    def call(cmd, rgb, object_name, direct_object, fridge_gap=False):
        assert cmd == "foreground" and direct_object
        return prediction("sam3", "test", app.config["sam3"], object_name, direct_object, time.perf_counter(),
                          shape, scores[:count], masks[:count], boxes[:count],
                          direct_selection="left_wrist_gap" if fridge_gap else "union")

    backend = SimpleNamespace(config=app.config, sam3=SimpleNamespace(call=call))
    for count, state in ((4, "selected"), (2, "outside_gripper"), (0, "no_candidate")):
        result = predict(backend, image, settings, camera_id=cam)
        assert result["fridge_gap"] == state and result["forward_calls"] == dict(foreground=1, parts=0, functions=0)
        selected = state == "selected"
        expected = masks[2] if selected else np.zeros(shape, bool)
        np.testing.assert_array_equal(result["mask"], expected)
        assert len(result["instances"]) == len(result["instance_masks"]) == int(selected)
        if selected:
            assert [d["selected"] for d in result["foreground_decisions"]] == [False, False, True, False]
            np.testing.assert_array_equal(result["instance_masks"][0], expected)
        item = app.publish(frame, image, result, 0, query=Query("api", settings, 0, cam, "冰箱"))
        response = snapshot_result(item, item["info"]["requested_ns"])
        key = response["history_key"]
        assert response == app.history_response(key) and response["detected"] == selected
        assert response["point_cloud"]["shape"] == [int(expected.sum()), 6]
        cloud = np.frombuffer(base64.b64decode(response["point_cloud"]["data"]), "<f4").reshape(-1, 6)
        assert np.all((cloud[:, 0] >= 360 / 500) & (cloud[:, 0] < 370 / 500))
        assert app.history.read(key, "result.json")["fridge_gap"] == state
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(app.history.read(key, "mask.png")))) > 0,
                                      expected)
        assert app.history.entries("recent", 0)["items"][0]["gap_message"]
    count = 4
    ordinary = predict(backend, image, settings, camera_id="right_wrist")
    assert len(ordinary["instances"]) == 4 and "fridge_gap" not in ordinary
    np.testing.assert_array_equal(ordinary["mask"], masks.any(axis=0))
    app.close()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        verify(Path(tmp))
    print("左腕单缝选择、空结果、点云、历史下载、相机与普通直出隔离通过")

"""Independent capture, inference and HTTP loops; bounded latest-frame/result buffers."""
from collections import OrderedDict, deque
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid

import numpy as np
from PIL import Image

from ..paths import PROJECT
from .history import History
from .pointcloud import INSTANCE_COLORS, cloud_packet
from .prompts import FRIDGE_GAP_PROMPT, uses_bottle_body, uses_fridge_gap, validate_settings
from .snapshot import ROUTES, object_settings, snapshot_result

WEB = Path(__file__).with_name("web")
STALE_SECONDS = 3
CAMERAS = {"head": "头部", "left_wrist": "左腕", "right_wrist": "右腕"}
GAP_MESSAGES = {
    "selected": "已选中夹爪上方的一条门缝",
    "outside_gripper": "候选竖缝均未通过夹爪位置筛选",
    "no_candidate": "未检出达到分数要求的门缝",
}
BOTTLE_MESSAGES = {
    "ok": "瓶身已扣除瓶盖",
    "no_bottle": "未检出瓶子",
    "no_matching_cap": "未匹配到瓶盖，未输出瓶身",
    "empty_body": "扣除瓶盖后无可用瓶身",
}


class CameraBusy(RuntimeError):
    pass


def encode_image(image, fmt="JPEG"):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **({"quality": 90} if fmt == "JPEG" else {}))
    return buffer.getvalue()


def overlay(rgb, mask, color):
    array = np.array(rgb).copy()
    array[mask] = (0.5 * array[mask] + 0.5 * np.array(color)).astype(np.uint8)
    return encode_image(Image.fromarray(array))


@dataclass(frozen=True)
class Frame:
    sequence: int
    metadata: dict
    jpeg: bytes
    received: float
    received_at: str
    depth_png: bytes | None = None

    @property
    def capture_ms(self):
        """Measure ROS stamp to RGB-D packing on the camera host's clock."""
        if "color_stamp_ns" in self.metadata and "remote_time" in self.metadata:
            return (self.metadata["remote_time"] - self.metadata["color_stamp_ns"] / 1e9) * 1000
        return None


@dataclass(eq=False)
class Query:
    trigger: str
    settings: dict
    revision: int
    camera_id: str
    requested_object: str | None = None
    requested_ns: int = field(default_factory=time.time_ns)
    future: Future = field(default_factory=Future)


class Runtime:
    def __init__(self, args, config, defaults, camera=None):
        self.args, self.config, self.defaults, self.camera = args, config, defaults, camera
        self.source = "image" if args.source_image else args.camera_source
        self.foreground = config["foreground_selector"]["method"]
        self.foreground_name = {"sam3": "SAM 3", "yoloe": "YOLOE"}[self.foreground]
        self.function_method = config["functional_method"]
        if self.function_method != defaults["functional_method"]:
            raise ValueError("pipeline 与 prompt 配置的 functional_method 不一致")
        self.settings = validate_settings({
            "object": args.object, "action": args.action,
            "direct_object": getattr(args, "direct_object", False),
            "definition": "", "prompts": defaults["prompts"],
        })
        self.condition = threading.Condition()
        self.save_lock = threading.Lock()
        self.stop = threading.Event()
        self.frame = None
        self.awaiting_frame = []
        self.live_waiters = {}
        self.web_frame = None
        self.capture_kind = None
        self.capture_id = None
        self.capture_timeout = None
        self.snapshots = deque()
        self.traffic = deque(maxlen=300)
        self.camera_error = None
        self.camera_id = "head"
        self.model_state, self.model_message, self.model_error = "loading", "等待加载模型", None
        self.sequence = self.revision = self.completed = 0
        self.timed_count = 0
        self.total_inference_seconds = 0.0
        self.latest_inference = None
        self.busy = None
        self.results, self.latest_id = OrderedDict(), None
        self.backend = None
        self.threads = []
        self.session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:6]
        self.recording = bool(getattr(args, "record", False))
        self.record_dir = Path(getattr(args, "record_dir", PROJECT / "data/realman_head_rgbd")) / self.session
        self.history = None if args.dry_run else History(args.output, self.record_dir.parent)
        self.history_key = None
        self.inference_count = self.recorded_count = 0
        self.record_error = self.last_record_path = None

    def start(self):
        for target in (self.capture_loop, self.inference_loop):
            thread = threading.Thread(target=target, daemon=True)
            self.threads.append(thread)
            thread.start()

    @property
    def on_demand(self):
        return hasattr(self.camera, "take")

    def receive(self, metadata, jpeg, size, depth_png=None):
        now = time.monotonic()
        with self.condition:
            self.sequence += 1
            frame = Frame(self.sequence, metadata, jpeg, now, datetime.now(timezone.utc).isoformat(), depth_png)
            source = metadata["camera"].get("id", "head")
            # The browser's preview, last device and intrinsics belong to its own camera.
            if source == self.camera_id:
                self.frame = frame
                self.capture_timeout = None
                self.traffic.append((now, size))
                for waiter, needs_depth in list(self.live_waiters.items()):
                    if not needs_depth or depth_png is not None:
                        waiter.set_result(frame)
                        del self.live_waiters[waiter]
            # Pin the first matching pair in the capture thread. A burst of frames must
            # not replace it while the HTTP thread is waiting to run.
            if self.awaiting_frame and depth_png is not None:
                stamp = min(metadata["color_stamp_ns"], metadata["depth_stamp_ns"])
                for query in self.awaiting_frame.copy():
                    if source == query.camera_id and stamp >= query.requested_ns:
                        self.enqueue(frame, query)
                        self.awaiting_frame.remove(query)
            while self.traffic and now - self.traffic[0][0] > 5:
                self.traffic.popleft()
            self.camera_error = None
            self.condition.notify_all()

    def live_frame(self, needs_depth):
        """Concurrent preview clients can share a capture, including a query's frame."""
        with self.condition:
            if not self.on_demand:
                return self.frame
            waiter = Future()
            self.live_waiters[waiter] = needs_depth
            self.condition.notify_all()
            self.condition.wait_for(lambda: waiter.done() or self.stop.is_set(), timeout=STALE_SECONDS)
            self.live_waiters.pop(waiter, None)
            return waiter.result() if waiter.done() else None

    def pull_frames(self, stream):
        while not self.stop.is_set():
            with self.condition:
                self.capture_id = self.capture_kind = None
                self.condition.wait_for(lambda: self.stop.is_set() or self.awaiting_frame
                                        or self.live_waiters)
                if self.stop.is_set():
                    return
                first = self.awaiting_frame[0] if self.awaiting_frame else None
                self.capture_id = first.camera_id if first else self.camera_id
                rgbd = first is not None or any(self.live_waiters.values())
                self.capture_kind = "rgbd" if rgbd else "rgb"
                # Reject delayed images before PNG encoding. receive() checks each
                # individual query again if new callers arrived during this read.
                since = (first.requested_ns if first
                         else time.time_ns() - STALE_SECONDS * 1_000_000_000)
                deadline = time.monotonic() + STALE_SECONDS
            packet = self.camera.take(stream, rgbd, since, deadline, self.capture_id)
            if packet is not None:
                self.receive(*packet)
            else:
                with self.condition:
                    if self.capture_id == self.camera_id:
                        self.capture_timeout = self.capture_kind
                    # Give the other wrist a turn before retrying a missing stream.
                    self.awaiting_frame.sort(key=lambda q: q.camera_id == self.capture_id)

    def log(self, message):
        timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
        self.history.log(f"{timestamp}  {message}")
        print(message, flush=True)

    def capture_loop(self):
        if self.args.source_image:
            image = Image.open(self.args.source_image).convert("RGB")
            jpeg = encode_image(image)
            self.receive({"frame_number": 1, "source_image": str(self.args.source_image),
                          "camera": {"name": "本地图片检查", "serial": "—", "width": image.width,
                                     "height": image.height}}, jpeg, 0)
            return
        from .transport import read_frame, read_rgbd_frame
        read = read_rgbd_frame if self.source == "realman-head-rgbd" else read_frame
        while not self.stop.is_set():
            try:
                stream = self.camera.start()
                if self.on_demand:
                    self.pull_frames(stream)
                    return
                while not self.stop.is_set():
                    self.receive(*read(stream))
            except Exception as exc:
                if self.stop.is_set():
                    return
                with self.condition:
                    self.camera_error = f"{exc}; " + "; ".join(self.camera.errors)
                    self.traffic.clear()
                self.log(f"相机连接异常，3 秒后重试：{self.camera_error}")
                self.stop.wait(3)

    def progress(self, text):
        with self.condition:
            self.model_message = text
        self.log(text)

    def snapshot(self, command, *, details=False):
        if not isinstance(command, dict) or set(command) != {"object"}:
            raise ValueError("请求只需提供 object")
        camera_id, settings = object_settings(command["object"], self.defaults["prompts"])

        with self.condition:
            if self.model_state != "ready" or self.stop.is_set():
                raise RuntimeError("模型尚未就绪")
            query = self.request_frame("api", settings, camera_id, command["object"].strip())
        return snapshot_result(query.future.result(), query.requested_ns, details=details)

    def enqueue(self, frame, query):
        # Only web queries replace the input panel. A later API frame can
        # arrive while this one is still waiting for the shared model.
        if query.trigger == "web" and query.revision == self.revision:
            self.web_frame = frame
        self.snapshots.append((frame, query))
        self.condition.notify_all()

    def request_frame(self, trigger, settings, camera_id, requested_object=None):
        """Called under the condition lock. Capture before waiting for the shared GPU."""
        query = Query(trigger, deepcopy(settings), self.revision, camera_id, requested_object)
        if trigger == "web" and not getattr(self.args, "realman_local", False):
            if not self.frame or (not self.args.source_image and
                                  time.monotonic() - self.frame.received >= STALE_SECONDS):
                raise RuntimeError("尚未收到可用输入帧")
            self.enqueue(self.frame, query)
            return query
        self.awaiting_frame.append(query)
        self.condition.notify_all()
        self.condition.wait_for(lambda: query not in self.awaiting_frame
                                or self.stop.is_set() or self.model_state == "error", timeout=10)
        if query in self.awaiting_frame:
            self.awaiting_frame.remove(query)
            if self.stop.is_set() or self.model_state == "error":
                raise RuntimeError(self.model_error or "服务正在停止")
            raise TimeoutError(f"10 秒内未收到采集时间符合要求的{CAMERAS[camera_id]} RGB-D 配对帧")
        return query

    def inference_loop(self):
        from .backend import Backend
        self.backend = Backend(self.args, self.config, self.args.output / self.session / "logs", self.stop)
        try:
            self.backend.load(self.progress)
            with self.condition:
                self.model_state, self.model_message = "ready", "模型已就绪"
            self.log("模型已就绪；首次推理包含 CUDA 内核预热。")
            while not self.stop.is_set():
                with self.condition:
                    self.condition.wait_for(lambda: self.snapshots or self.stop.is_set())
                    if self.stop.is_set():
                        break
                    frame, query = self.snapshots.popleft()
                    settings, revision, trigger = query.settings, query.revision, query.trigger
                    record_this = self.recording
                    self.inference_count += 1
                    inference_id = self.inference_count
                    self.busy = {"trigger": trigger, "sequence": frame.sequence, "camera": query.camera_id,
                                 "object": settings["object"],
                                 "action": settings["action"], "started": time.monotonic()}
                started = time.monotonic()
                try:
                    image = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
                    infer_start = time.monotonic() - frame.received
                    failure = None
                    try:
                        prediction = self.backend.predict(image, settings, camera_id=query.camera_id)
                    except Exception as exc:
                        if self.stop.is_set():
                            raise
                        failure = exc
                        prediction = {
                            "mask": np.zeros((image.height, image.width), bool),
                            "foreground": np.zeros((image.height, image.width), bool),
                            "settings": settings, "error": f"{type(exc).__name__}: {exc}",
                            "result_mode": f"{self.foreground}_direct" if settings["direct_object"] else "functional",
                            "seconds": time.monotonic() - started, "timing": {}, "requests": {},
                            "regions": [], "candidates": [], "foreground_decisions": [],
                            "function_decisions": [], "forward_calls": {},
                        }
                    if record_this:
                        self.record_prediction(frame, image, prediction, revision, inference_id, trigger)
                    item = self.publish(frame, image, prediction, revision, infer_start, query=query)
                    if failure:
                        raise failure
                    query.future.set_result(item)
                    origin = f"API · {CAMERAS[query.camera_id]}" if trigger == "api" else "网页手动"
                    task = (f"{self.foreground_name} 物体直出 · {settings['object']}" if settings["direct_object"]
                            else f"{settings['object']} / {settings['action']}")
                    if "bottle_message" in item["info"]:
                        task += f" · {item['info']['bottle_message']}"
                    if "gap_message" in item["info"]:
                        task += f" · {item['info']['gap_message']}"
                    self.log(f"{origin} · 帧 {frame.sequence} · {task} · "
                             f"{prediction['seconds']:.3f}s · {int(prediction['mask'].sum())} px")
                except Exception as exc:
                    if not query.future.done():
                        query.future.set_exception(exc)
                    if self.stop.is_set():
                        break
                    self.log(f"{trigger} 推理失败 · {exc}")
                finally:
                    with self.condition:
                        self.busy = None
                        self.condition.notify_all()
        except Exception as exc:
            if not self.stop.is_set():
                with self.condition:
                    self.model_state, self.model_error = "error", f"{type(exc).__name__}: {exc}"
                self.log(f"模型初始化失败：{self.model_error}")
        finally:
            with self.condition:
                while self.snapshots:
                    _, query = self.snapshots.popleft()
                    query.future.set_exception(RuntimeError(self.model_error or "服务已停止"))
                self.condition.notify_all()
            self.backend.close()

    def prepare_result(self, frame, image, prediction):
        mask, foreground = prediction["mask"], prediction["foreground"]
        function_color = self.config.get("visualization", {}).get("function_color_rgb", [255, 60, 40])
        item = {
            "frame": frame, "image": image, "prediction": prediction,
            "mask": encode_image(Image.fromarray(mask.astype("uint8") * 255), "PNG"),
        }
        if prediction["result_mode"].endswith("_direct"):
            from ..visualization import overlay as numbered_overlay
            masks = prediction.get("instance_masks", [])
            colors = [INSTANCE_COLORS[i % len(INSTANCE_COLORS)] for i in range(len(masks))]
            item["instance_files"] = {
                entry["file"]: encode_image(Image.fromarray(mask.astype("uint8") * 255), "PNG")
                for entry, mask in zip(prediction.get("instances", []), masks)
            }
            item["overlay"] = encode_image(numbered_overlay(image, masks, colors=colors))
        else:
            item["overlay"] = overlay(image, mask, function_color)
            item["foreground"] = overlay(image, foreground, [40, 150, 245])
        return item

    def publish(self, frame, image, prediction, revision, infer_start=0, *, query=None):
        tick = time.monotonic()
        item = self.prepare_result(frame, image, prediction)
        mask = prediction["mask"]
        function_color = self.config.get("visualization", {}).get("function_color_rgb", [255, 60, 40])
        preview_seconds = time.monotonic() - tick
        with self.condition:
            trigger = query.trigger if query else "web"
            # Count each completed prediction once, even when clients skip frames or reload.
            if prediction["error"] is None:
                self.timed_count += 1
                self.total_inference_seconds += prediction["seconds"]
                self.latest_inference = {"seconds": prediction["seconds"], "sequence": frame.sequence,
                                         "trigger": trigger}
            self.completed += 1
            result_id = str(self.completed)
            item["info"] = {
                "id": result_id, "sequence": frame.sequence,
                "trigger": trigger,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "received_at": frame.received_at, "object": prediction["settings"]["object"],
                "action": None if prediction["settings"]["direct_object"] else prediction["settings"]["action"],
                "result_mode": prediction["result_mode"], "revision": revision,
                "seconds": prediction["seconds"], "preview_seconds": preview_seconds,
                "inference_start_seconds": infer_start,
                "latency_seconds": time.monotonic() - frame.received,
                "mask_pixels": int(mask.sum()), "error": prediction["error"],
                "function_color_rgb": function_color,
                "object_candidates": len(prediction["regions"]),
                "part_candidates": len(prediction["candidates"]),
                "selected_parts": sum(d["selected"] for d in prediction["function_decisions"]),
                "timing": prediction["timing"], "forward_calls": prediction["forward_calls"],
                "first_inference": self.completed == 1,
                "branch_selection": prediction.get("branch_selection"),
                **{f"{key}_url": f"/api/result/{result_id}/{name}" for key, name in [
                    ("overlay", "overlay.jpg"), ("rgb", "rgb.jpg"), ("mask", "mask.png"),
                    ("details", "result.json"),
                ]},
            }
            if "bottle_body" in prediction:
                item["info"]["bottle_message"] = BOTTLE_MESSAGES[prediction["bottle_body"]["status"]]
            if "fridge_gap" in prediction:
                item["info"]["gap_message"] = GAP_MESSAGES[prediction["fridge_gap"]]
            if frame.depth_png is not None:
                item["info"]["depth_url"] = f"/api/result/{result_id}/depth.png"
                item["info"]["cloud_url"] = f"/api/result/{result_id}/cloud.bin"
            if "instance_files" in item:
                base = f"/api/result/{result_id}/"
                item["info"]["instances"] = [
                    {**entry, "url": base + entry["file"]} for entry in prediction.get("instances", [])
                ]
            else:
                item["info"]["foreground_url"] = f"/api/result/{result_id}/foreground.jpg"
            if query:
                item["info"]["requested_ns"] = query.requested_ns
                if query.requested_object:
                    item["info"]["requested_object"] = query.requested_object
            if trigger != "api" and revision == self.revision:
                self.web_frame = frame
                self.results[result_id], self.latest_id = item, result_id
                while len(self.results) > 8:
                    self.results.popitem(last=False)
            self.condition.notify_all()
        # History uses the same encoded images, outside the live camera/status lock.
        try:
            key = f"{self.session}-{result_id}"
            if self.history.add(key, item, self.details(item)):
                item["history_key"] = key
                with self.condition:
                    self.history_key = key
        except (TypeError, ValueError) as exc:
            self.history.error = f"无法序列化历史结果 · {exc}"
            self.log(self.history.error)
        return item

    def control(self, command):
        if not isinstance(command, dict) or set(command) - {"settings", "mode", "recording", "camera"}:
            raise ValueError("控制参数只能为 settings / mode / recording / camera")
        if "camera" in command and (not self.on_demand or command["camera"] not in CAMERAS):
            raise ValueError("请选择机器人头部、左腕或右腕相机")
        if "recording" in command and type(command["recording"]) is not bool:
            raise ValueError("recording 必须为 true 或 false")
        updated = validate_settings(command["settings"]) if "settings" in command else None
        mode = command.get("mode")
        if mode not in (None, "once"):
            raise ValueError("仅支持单次推理 mode=once")
        events = []
        with self.condition:
            switched = "camera" in command and command["camera"] != self.camera_id
            if switched:
                if self.camera_in_use():
                    raise CameraBusy("正在取帧或推理，完成后可切换相机")
                self.camera_id = command["camera"]
                self.frame = self.camera_error = self.capture_timeout = None
                self.traffic.clear()
                events.append(f"切换相机 · {CAMERAS[self.camera_id]}")
            if "recording" in command:
                self.recording = command["recording"]
                events.append("开启查询归档" if self.recording else "关闭查询归档")
                if self.recording:
                    self.record_error = None
            changed = updated is not None and updated != self.settings
            if changed or switched or mode == "once":
                self.revision += 1
                self.latest_id = self.web_frame = None
            if changed:
                self.settings = updated
                task = "物体直出" if updated["direct_object"] else updated["action"]
                events.append(f"应用查询 · {updated['object']} / {task}")
            if mode == "once":
                self.request_frame("web", self.settings, self.camera_id)
                events.append("请求单次推理")
            self.condition.notify_all()
        if events:
            self.log(" · ".join(events))

    def camera_in_use(self):
        return bool(self.busy or self.awaiting_frame or self.snapshots or self.capture_kind or self.live_waiters)

    def status(self):
        with self.condition:
            now = time.monotonic()
            age = now - self.frame.received if self.frame else None
            connected = self.frame and (self.args.source_image or age < STALE_SECONDS) and not self.camera_error
            request = self.capture_kind if self.capture_id == self.camera_id else None
            state = ("error" if self.camera_error else "online" if connected else
                     "timeout" if self.capture_timeout else "waiting" if request or not self.on_demand
                     else "standby")
            samples = list(self.traffic)
            span = samples[-1][0] - samples[0][0] if len(samples) > 1 else 0
            result = dict(self.results[self.latest_id]["info"]) if self.latest_id else None
            if result:
                result["age_seconds"] = now - self.results[self.latest_id]["frame"].received
            busy = dict(self.busy) if self.busy else None
            if busy:
                busy["elapsed_seconds"] = now - busy.pop("started")
            frame = self.web_frame
            web_input = {"sequence": frame.sequence,
                         "rgb_url": f"/api/input/{self.revision}/{frame.sequence}.jpg"} if frame else None
            bottle = uses_bottle_body(self.foreground, self.settings)
            return {
                "session": self.session,
                "camera": {"connected": bool(connected), "error": self.camera_error,
                           "id": self.camera_id if self.on_demand else None,
                           "choices": CAMERAS if self.on_demand else {},
                           "in_use": self.camera_in_use(),
                           "on_demand": self.on_demand, "state": state,
                           "request": request, "timeout": self.capture_timeout,
                           "has_depth": bool(self.frame and self.frame.depth_png is not None),
                           "fps": (len(samples) - 1) / span if span and connected else 0,
                           "mbps": sum(n for _, n in samples[1:]) * 8 / span / 1e6 if span and connected else 0,
                           "sequence": self.frame.sequence if self.frame else 0, "received_age_seconds": age,
                           "capture_ms": self.frame.capture_ms if self.frame else None,
                           "jpeg_kb": len(self.frame.jpeg) / 1000 if self.frame else 0,
                           "device": self.frame.metadata["camera"] if self.frame else None,
                           "source": self.source},
                "model": {"state": self.model_state, "message": self.model_message,
                          "error": self.model_error, "foreground": self.foreground_name,
                          "bottle_body": bottle,
                          "fridge_gap": uses_fridge_gap(self.foreground, self.settings, self.camera_id),
                          "name": "SAM 3 整瓶减瓶盖" if bottle else
                          f"{self.foreground_name} 物体直出" if self.settings["direct_object"]
                          else f"{self.foreground_name} 前景＋PartGLEE 部件＋Valen 功能"},
                "inference_timing": {
                    "count": self.timed_count,
                    "average_seconds": self.total_inference_seconds / self.timed_count if self.timed_count else None,
                    "latest": self.latest_inference,
                },
                "input": web_input,
                "settings": deepcopy(self.settings), "revision": self.revision,
                "busy": busy,
                "pending_once": (any(q.trigger == "web" for q in self.awaiting_frame)
                                 or any(q.trigger == "web" for _, q in self.snapshots)),
                "completed": self.completed, "result": result,
                "history_error": self.history.error, "history_key": self.history_key,
                "recording": {"enabled": self.recording, "saved": self.recorded_count,
                              "directory": str(self.record_dir), "last_path": self.last_record_path,
                              "error": self.record_error},
            }

    def result(self, result_id):
        with self.condition:
            return self.results.get(result_id)

    def history_response(self, key):
        """Rebuild the API response from the saved frame without another capture or prediction."""
        data = self.history.read(key, "result.json")
        if not data or not data["result"].get("requested_object") or data["result"].get("error"):
            return None
        info = data["result"]
        def read(name):
            return self.history.read(key, name)

        def mask(name):
            return np.asarray(Image.open(io.BytesIO(read(name))), dtype=bool)

        frame = Frame(info["sequence"], data["camera"], read("input.jpg"), 0, info["received_at"], read("depth.png"))
        prediction = {"mask": mask("mask.png"),
                      "instance_masks": [mask(entry["file"]) for entry in data.get("instances", [])]}
        item = {"frame": frame, "info": info, "history_key": key, "prediction": prediction,
                "image": Image.open(io.BytesIO(frame.jpeg)).convert("RGB"), "overlay": read("overlay.jpg")}
        return snapshot_result(item, info["requested_ns"])

    def details(self, item):
        direct = item["prediction"]["result_mode"].endswith("_direct")
        bottle = item["prediction"].get("bottle_body")
        models = [f"{self.foreground}_model"]
        if self.foreground == "yoloe" or (not direct and not bottle):
            models.append("clip_model")
        if not direct and not bottle:
            models.extend(("partglee_root", "partglee_weights", "valen_model"))
        note = "mask 对齐本结果 RGB。输入为 RGB、物体名称和操作名称。"
        if "fridge_gap" in item["prediction"]:
            note = "左腕冰箱门缝只保留夹爪上方最高分的实例。" + GAP_MESSAGES[item["prediction"]["fridge_gap"]] + "。"
        elif direct:
            note = f"{self.foreground_name} 按物体名称直接分割。mask.png 是所有检出实例的并集。"
        elif bottle:
            note = "SAM 3 整瓶减瓶盖。" + BOTTLE_MESSAGES[bottle["status"]] + "。"
        return {
            **{k: v for k, v in item["prediction"].items() if k not in ("mask", "foreground", "instance_masks")},
            "result": item["info"], "camera": item["frame"].metadata, "pipeline_config": self.config,
            "profile": self.args.profile,
            "models": {key: str(getattr(self.args, key)) for key in models},
            "note": note,
        }

    def save(self, result_id):
        item = self.result(result_id)
        if item is None:
            raise ValueError("结果已过期，请保存当前结果")
        output = self.args.output / self.session / f"result_{int(result_id):06d}"
        self.save_item(item, output)
        self.log(f"手动保存帧 #{item['frame'].sequence} · {output}")
        return str(output)

    def save_item(self, item, output):
        with self.save_lock:
            if not (output / "result.json").exists():
                output.mkdir(parents=True, exist_ok=True)
                (output / "input.jpg").write_bytes(item["frame"].jpeg)
                item["image"].save(output / "rgb.png")
                if item["frame"].depth_png is not None:
                    (output / "depth.png").write_bytes(item["frame"].depth_png)
                for name, content in item.get("instance_files", {}).items():
                    (output / name).write_bytes(content)
                for name, key in [("mask.png", "mask"), ("overlay.jpg", "overlay")]:
                    (output / name).write_bytes(item[key])
                if "foreground" in item:
                    (output / "foreground_overlay.jpg").write_bytes(item["foreground"])
                    Image.fromarray(item["prediction"]["foreground"].astype("uint8") * 255).save(output / "foreground.png")
                # Write the completion marker last; metadata includes the exact expanded prompts.
                temporary = output / "result.json.tmp"
                temporary.write_text(json.dumps(self.details(item), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                temporary.replace(output / "result.json")

    def record_prediction(self, frame, image, prediction, revision, inference_id, trigger="web"):
        """Archive opted-in web and API queries, including errors and superseded queries.

        The switch is sampled when inference starts. Synchronous writes bound memory
        and complete before the next inference, independently of the eight-item UI cache.
        """
        output = self.record_dir / f"frame_{inference_id:06d}"
        try:
            item = self.prepare_result(frame, image, prediction)
            with self.condition:
                current_revision = self.revision
            item["info"] = {
                "inference_id": inference_id, "sequence": frame.sequence, "revision": revision,
                "trigger": trigger,
                "current_revision_at_completion": current_revision,
                "received_at": frame.received_at,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "object": prediction["settings"]["object"], "result_mode": prediction["result_mode"],
                "action": None if prediction["settings"]["direct_object"] else prediction["settings"]["action"],
                "seconds": prediction["seconds"], "error": prediction["error"],
                "mask_pixels": int(prediction["mask"].sum()),
            }
            self.save_item(item, output)
            with self.condition:
                self.recorded_count += 1
                self.last_record_path = str(output)
            self.log(f"已记录输入与结果：{output}")
        except Exception as exc:
            # Do not turn a disk failure into a fake model result or silently drop frames.
            with self.condition:
                self.record_error = f"记录失败：{type(exc).__name__}: {exc}"
                self.recording = False
            self.log(self.record_error + "；已关闭另存查询文件，请检查目录。")

    def close(self):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        if self.camera is not None:
            self.camera.close()
        if self.backend is not None:
            self.backend.close()
        for thread in self.threads:
            thread.join(timeout=3)
        with self.history.lock:
            self.history.close()


def make_server(runtime, *, api=False):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle(self):
            try:
                super().handle()
            except ConnectionResetError:
                # Closing a browser tab can reset an idle HTTP/1.1 connection between requests.
                pass

        def log_message(self, *_):
            pass

        def send(self, body, mime="application/json; charset=utf-8", status=200, encoding=None, frame=None):
            if isinstance(body, dict):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime)
            if encoding:
                self.send_header("Content-Encoding", encoding)
            if frame is not None:
                now = time.monotonic()
                self.send_header("X-Session", runtime.session)
                self.send_header("X-Frame-Sequence", str(frame.sequence))
                self.send_header("X-Frame-Age-Ms", f"{(now - frame.received) * 1000:.3f}")
                self.send_header("X-Processing-Ms", f"{(now - self.request_start) * 1000:.3f}")
                if frame.capture_ms is not None:
                    self.send_header("X-Capture-Ms", f"{frame.capture_ms:.3f}")
            if status != 204:
                self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_cloud(self, frame, item=None):
            if frame is None or frame.depth_png is None:
                self.send({"error": "尚无配对深度图"}, status=404)
                return
            try:
                self.send(cloud_packet(frame, item), "application/octet-stream", encoding="gzip", frame=frame)
            except ValueError as exc:
                self.send({"error": str(exc)}, status=422)

        def do_GET(self):
            self.request_start = time.monotonic()
            path = urlsplit(self.path).path
            try:
                if api:
                    if path != "/api/v1/health":
                        return self.send({"error": "Not found"}, status=404)
                    state = runtime.status()
                    camera, model = state["camera"], state["model"]["state"]
                    return self.send({"ready": model == "ready" and not camera["error"],
                                      "model": model, "camera": camera["id"], "camera_state": camera["state"],
                                      "api_cameras": {obj: route[0] for obj, route in ROUTES.items()},
                                      "busy": camera["in_use"]})
                if path in ("/", "/app.js", "/frames.js", "/history.js", "/pointcloud.js",
                            "/style.css", "/fonts/live-ui.woff"):
                    filename, mime = {
                        "/": ("index.html", "text/html; charset=utf-8"),
                        "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                        "/frames.js": ("frames.js", "text/javascript; charset=utf-8"),
                        "/history.js": ("history.js", "text/javascript; charset=utf-8"),
                        "/pointcloud.js": ("pointcloud.js", "text/javascript; charset=utf-8"),
                        "/style.css": ("style.css", "text/css; charset=utf-8"),
                        "/fonts/live-ui.woff": ("fonts/live-ui.woff", "font/woff"),
                    }[path]
                    self.send((WEB / filename).read_bytes(), mime)
                elif path == "/api/logs":
                    with runtime.history.lock:
                        lines = list(runtime.history.lines)
                    self.send({"lines": lines, "error": runtime.history.error})
                elif path == "/api/history":
                    params = parse_qs(urlsplit(self.path).query)
                    try:
                        self.send(runtime.history.entries(params.get("source", ["recent"])[0],
                                                          int(params.get("page", [0])[0])))
                    except (ValueError, OverflowError) as exc:
                        self.send({"error": str(exc)}, status=400)
                elif path.startswith("/api/history/"):
                    parts = path.split("/")
                    if len(parts) == 5 and parts[4] == "affordance.json":
                        data = runtime.history_response(parts[3])
                    else:
                        data = runtime.history.read(*parts[3:]) if len(parts) == 5 else None
                    if data is None:
                        self.send({"error": "此记录不存在或已过期，请刷新历史列表"}, status=404)
                    elif isinstance(data, dict):
                        self.send(data)
                    else:
                        self.send(data, "image/png" if path.endswith(".png") else "image/jpeg")
                elif path == "/api/status":
                    self.send(runtime.status())
                elif path == "/api/defaults":
                    self.send({**runtime.defaults, "supports_direct_object": True,
                               "fridge_gap_prompt": FRIDGE_GAP_PROMPT,
                               "foreground_selector": runtime.config.get("foreground_selector", {})})
                elif path.startswith("/api/input/"):
                    with runtime.condition:
                        frame, revision = runtime.web_frame, runtime.revision
                    if frame and path == f"/api/input/{revision}/{frame.sequence}.jpg":
                        self.send(frame.jpeg, "image/jpeg", frame=frame)
                    else:
                        self.send({"error": "该次输入已切换"}, status=404)
                elif path in ("/api/live.jpg", "/api/live/cloud.bin"):
                    after = parse_qs(urlsplit(self.path).query).get("after", [None])[0]
                    frame = runtime.live_frame(path.endswith(".bin"))
                    if not frame or str(frame.sequence) == after:
                        self.send(b"", status=204)
                    elif path.endswith(".jpg"):
                        self.send(frame.jpeg, "image/jpeg", frame=frame)
                    else:
                        self.send_cloud(frame)
                elif path == "/api/live.mjpg":
                    if runtime.args.source_image:
                        # A one-frame MJPEG stream may wait for a second boundary
                        # before browsers display it. Static checks use plain JPEG.
                        with runtime.condition:
                            runtime.condition.wait_for(lambda: runtime.frame is not None or runtime.stop.is_set(), timeout=5)
                            frame = runtime.frame
                        if frame:
                            self.send(frame.jpeg, "image/jpeg")
                        else:
                            self.send({"error": "本地 RGB 尚未就绪"}, status=503)
                    else:
                        self.stream_camera()
                elif path.startswith("/api/result/"):
                    components = path.split("/")
                    item = runtime.result(components[3]) if len(components) == 5 else None
                    key = {"overlay.jpg": "overlay", "mask.png": "mask",
                           "foreground.jpg": "foreground"}.get(components[-1])
                    if item and key in item:
                        self.send(item[key], "image/png" if key == "mask" else "image/jpeg", frame=item["frame"])
                    elif item and components[-1] == "rgb.jpg":
                        self.send(item["frame"].jpeg, "image/jpeg", frame=item["frame"])
                    elif item and components[-1] == "depth.png" and item["frame"].depth_png is not None:
                        self.send(item["frame"].depth_png, "image/png", frame=item["frame"])
                    elif item and components[-1] == "cloud.bin":
                        self.send_cloud(item["frame"], item)
                    elif item and components[-1] in item.get("instance_files", {}):
                        name = components[-1]
                        self.send(item["instance_files"][name], "image/png" if name.endswith(".png") else "image/jpeg",
                                  frame=item["frame"])
                    elif item and components[-1] == "result.json":
                        self.send(runtime.details(item))
                    else:
                        self.send({"error": "结果不存在或已过期"}, status=404)
                else:
                    self.send({"error": "Not found"}, status=404)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def do_POST(self):
            try:
                path = urlsplit(self.path).path
                if api and path != "/api/v1/affordance":
                    self.close_connection = True
                    return self.send({"error": "Not found"}, status=404)
                origin = self.headers.get("Origin")
                if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                    self.close_connection = True
                    self.send({"error": "Origin mismatch"}, status=403)
                    return
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    self.close_connection = True
                    self.send({"error": "Expected application/json"}, status=415)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 192 * 1024:
                    self.close_connection = True
                    raise ValueError("请求长度无效")
                self.connection.settimeout(10)
                command = json.loads(self.rfile.read(length))
                if api:
                    details = self.headers.get("Accept") == "application/zip"
                    result = runtime.snapshot(command, details=details)
                    self.send(result, "application/zip" if details else "application/json; charset=utf-8")
                elif path == "/api/control":
                    runtime.control(command)
                    self.send(runtime.status())
                elif path == "/api/save":
                    if not isinstance(command, dict) or not isinstance(command.get("id"), str):
                        raise ValueError("需要结果 id")
                    self.send({"path": runtime.save(command["id"])})
                else:
                    self.send({"error": "Not found"}, status=404)
            except (ValueError, TypeError) as exc:
                self.send({"error": str(exc)}, status=400)
            except CameraBusy as exc:
                self.send({"error": str(exc)}, status=409)
            except TimeoutError as exc:
                self.send({"error": str(exc)}, status=504)
            except RuntimeError as exc:
                self.send({"error": str(exc)}, status=503)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self.send({"error": f"{type(exc).__name__}: {exc}"}, status=500)

        def stream_camera(self):
            self.connection.settimeout(10)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            previous = 0
            while not runtime.stop.is_set():
                if runtime.on_demand:
                    frame = runtime.live_frame(False)
                else:
                    with runtime.condition:
                        runtime.condition.wait_for(
                            lambda: runtime.stop.is_set() or (runtime.frame and runtime.frame.sequence != previous),
                            timeout=1,
                        )
                        frame = runtime.frame
                if not frame or frame.sequence == previous:
                    continue
                previous = frame.sequence
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(frame.jpeg)).encode() + b"\r\n\r\n" + frame.jpeg + b"\r\n")
                self.wfile.flush()
            self.close_connection = True

    address = ("127.0.0.1", runtime.args.api_port) if api else (runtime.args.web_host, runtime.args.web_port)
    server = ThreadingHTTPServer(address, Handler)
    server.daemon_threads = True
    return server

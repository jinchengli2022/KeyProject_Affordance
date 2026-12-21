"""macOS AVFoundation RGB source, framed JPEG over loopback + SSH tunnel."""
import argparse
from collections import deque
import json
import signal
import os
import socket
import struct
import threading
import time
from pathlib import Path

import AVFoundation as av
import cv2
from camera_devices import matches_device, opencv_avfoundation_devices


def capture_devices():
    return opencv_avfoundation_devices(
        av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeVideo),
        av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeMuxed))


def report(state, message, device):
    path = Path(os.environ['CAMERA_STATE_DIR']) / 'camera_status.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(state=state, message=message, device=device,
                                   updated_at=time.time()), ensure_ascii=False))
    temp.replace(path)
    print(message, flush=True)


def normalize(frame, width=640, height=480):
    h, w = frame.shape[:2]
    if w * height > h * width:
        cw = h * width // height
        x = (w - cw) // 2
        crop, box = frame[:, x:x + cw], [x, 0, cw, h]
    else:
        ch = w * height // width
        y = (h - ch) // 2
        crop, box = frame[y:y + ch, :], [0, y, w, ch]
    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA), box


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['realsense', 'macbook', 'iphone'], default='realsense')
    p.add_argument('--port', type=int, default=18814)
    args = p.parse_args()
    authorization = av.AVCaptureDevice.authorizationStatusForMediaType_(av.AVMediaTypeVideo)
    if authorization == 0:
        ready = threading.Event()
        av.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            av.AVMediaTypeVideo, lambda granted: ready.set())
        ready.wait(45)
        authorization = av.AVCaptureDevice.authorizationStatusForMediaType_(av.AVMediaTypeVideo)
        if authorization == 0:
            report('permission_denied', '相机权限尚未授予。请在 Mac 本机 Terminal 执行 bash src/launch/capture_mac_rgb.sh 并允许相机访问。SSH 会话无法代替图形授权。', args.device)
            raise SystemExit(77)
    if authorization in (1, 2):
        report('permission_denied', '相机权限被拒绝：请在 macOS 隐私与安全性→相机中允许启动脚本的终端应用。', args.device)
        raise SystemExit(77)
    devices = capture_devices()
    device_ids = [str(d.uniqueID()) for d in devices]
    print('OpenCV AVFoundation device mapping: ' + json.dumps([
        dict(index=i, name=str(d.localizedName()), unique_id=str(d.uniqueID()))
        for i, d in enumerate(devices)], ensure_ascii=False), flush=True)
    matches = [(i, d) for i, d in enumerate(devices) if matches_device(str(d.localizedName()), args.device)]
    if len(matches) != 1:
        if not matches:
            hint = ('请连接 RealSense USB 彩色摄像头。' if args.device == 'realsense' else
                    'iPhone 请连接 Mac 并锁屏；若点过“断开连接”，请用 USB 重新连接。')
            report('waiting', f'等待 {args.device} 出现在系统摄像头列表；当前设备：{[str(d.localizedName()) for d in devices]}。' + hint, args.device)
            raise SystemExit(75)
        report('error', f'发现多个 {args.device}，请断开不使用的摄像头后重试。', args.device)
        raise SystemExit(78)
    index, device = matches[0]
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    report('opening', f'正在打开 {device.localizedName()}（OpenCV 索引 {index}，ID {device.uniqueID()}），等待连接和 30 帧预热…', args.device)
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        report('retrying', '摄像头尚未准备好，将自动重新打开；请留意 macOS 相机授权提示。', args.device)
        raise SystemExit(75)
    # Fail closed if a hot-plug changed indices while OpenCV opened the device.
    if device_ids != [str(d.uniqueID()) for d in capture_devices()]:
        cap.release()
        report('retrying', '打开过程中摄像头列表发生变化，重新核对设备索引。', args.device)
        raise SystemExit(75)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)
    camera = dict(name=str(device.localizedName()), serial=str(device.uniqueID()),
                  backend='avfoundation_realsense' if args.device == 'realsense' else 'avfoundation',
                  capture_device=args.device, width=640, height=480, requested_fps=15,
                  jpeg_quality=85, warmup_frames=30, color_space='RGB',
                  resize_policy='center_crop_4_3_then_resize', mirrored=False,
                  calibration_available=False, fx=None, fy=None, cx=None, cy=None,
                  depth_available=False, serial_type='avfoundation_unique_id',
                  selection_method='opencv_avfoundation_unique_id_sorted',
                  opencv_camera_index=index, opencv_version=cv2.__version__,
                  distortion_model=None, distortion_coeffs=None,
                  native_fps=cap.get(cv2.CAP_PROP_FPS))
    latest, condition = {}, threading.Condition()
    failure = []

    def capture():
        count = 0
        last_good = time.monotonic()
        try:
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if time.monotonic() - last_good > 15:
                        raise RuntimeError(f'摄像头连续 15 秒未返回图像；检查 {args.device} 是否仍连接')
                    stop.wait(0.1)
                    continue
                last_good = time.monotonic()
                count += 1
                if count <= 30:
                    continue
                captured = time.time()
                rgb_input, crop = normalize(frame)
                ok, encoded = cv2.imencode('.jpg', rgb_input, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise RuntimeError('JPEG 编码失败')
                jpeg = encoded.tobytes()
                info = dict(camera, native_width=frame.shape[1], native_height=frame.shape[0], crop_xywh=crop)
                meta = dict(camera=info, frame_number=count - 30, camera_timestamp_ms=captured * 1000,
                            timestamp_domain='system_time', remote_time=captured, jpeg_bytes=len(jpeg), frame_settings={})
                header = json.dumps(meta, separators=(',', ':')).encode()
                with condition:
                    latest.update(number=count, packet=struct.pack('!I', len(header)) + header + jpeg)
                    condition.notify_all()
                if count == 31:
                    (Path(os.environ['CAMERA_STATE_DIR']) / (args.device + '_check.jpg')).write_bytes(jpeg)
                    print(json.dumps(info, ensure_ascii=False), flush=True)
                    report('streaming', f'{device.localizedName()} 已开始采集：640×480 / 15 FPS / JPEG 85', args.device)
        except Exception as exc:
            failure.append(str(exc))
            report('retrying', f'采集中断，将自动重连：{exc}', args.device)
            stop.set()
        finally:
            cap.release()

    thread = threading.Thread(target=capture, daemon=True)
    thread.start()
    try:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(('127.0.0.1', args.port))
            listener.listen(1)
            listener.settimeout(1)
            print(f'{args.device}: loopback 127.0.0.1:{args.port}; 640x480 / 15 FPS / JPEG 85', flush=True)
            while not stop.is_set():
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(3)
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    last, deadline, sent = -1, time.monotonic(), deque(maxlen=150)
                    try:
                        while not stop.is_set():
                            if stop.wait(max(0, deadline - time.monotonic())):
                                break
                            with condition:
                                condition.wait_for(lambda: latest.get('number', -1) != last or stop.is_set(), timeout=1)
                                if stop.is_set():
                                    break
                                if latest.get('number', -1) == last:
                                    continue
                                last, packet = latest['number'], latest['packet']
                            conn.sendall(packet)
                            now = time.monotonic()
                            sent.append(now)
                            deadline = max(deadline + 1 / 15, now)
                            if len(sent) == 150:
                                print(f'OUTPUT {args.device}: {(len(sent)-1)/(sent[-1]-sent[0]):.2f} FPS; latest frame {last-30}', flush=True)
                                sent.clear()
                    except (OSError, TimeoutError):
                        print('接收端断开，等待重连', flush=True)
    finally:
        stop.set()
        thread.join(timeout=5)
    if failure:
        raise SystemExit(75)


if __name__ == '__main__':
    main()

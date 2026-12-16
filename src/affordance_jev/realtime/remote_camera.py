"""Executed in memory on the camera host via SSH; stdout is a framed JPEG stream."""
import argparse
import json
import signal
import struct
import sys
import threading
import time


def configure_exposure_streams(rs, pipeline, config, args):
    """D405 RGB shares the stereo imager: keep depth streaming for its auto exposure.

    Only RGB is encoded/transmitted. Enabling depth here prevents the overexposed
    color-only mode observed on D405 firmware 5.16.0.1, at both 15 and 30 FPS.
    """
    device = config.resolve(rs.pipeline_wrapper(pipeline)).get_device()
    auxiliary_depth = 'D405' in device.get_info(rs.camera_info.name)
    if auxiliary_depth:
        config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
        sensor = device.first_depth_sensor()
        if sensor.supports(rs.option.enable_auto_exposure):
            sensor.set_option(rs.option.enable_auto_exposure, 1)
    return auxiliary_depth


def main():
    import cv2
    import numpy as np
    import pyrealsense2 as rs

    parser = argparse.ArgumentParser()
    parser.add_argument('--serial', default='')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--jpeg-quality', type=int, default=85)
    parser.add_argument('--warmup', type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error('--warmup 必须 >= 0')
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    def watch_connection():
        # Local shutdown closes SSH stdin, even when no further RGB frames arrive.
        sys.stdin.buffer.read()
        stop.set()

    threading.Thread(target=watch_connection, daemon=True).start()
    cv2.setNumThreads(1)
    pipeline = rs.pipeline()
    config = rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    auxiliary_depth = configure_exposure_streams(rs, pipeline, config, args)
    started = False
    try:
        profile = pipeline.start(config)
        started = True
        device = profile.get_device()
        intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        camera = {
            'name': device.get_info(rs.camera_info.name),
            'serial': device.get_info(rs.camera_info.serial_number),
            'usb': device.get_info(rs.camera_info.usb_type_descriptor)
                   if device.supports(rs.camera_info.usb_type_descriptor) else 'unknown',
            'width': intrinsics.width, 'height': intrinsics.height,
            'fx': intrinsics.fx, 'fy': intrinsics.fy,
            'cx': intrinsics.ppx, 'cy': intrinsics.ppy,
            'distortion_model': str(intrinsics.model), 'distortion_coeffs': list(intrinsics.coeffs),
            'requested_fps': args.fps,
            'auxiliary_depth_stream': auxiliary_depth,
            'warmup_frames': args.warmup,
        }
        print(f'相机 {camera["name"]}：'
              f'{"RGB+深度（深度仅用于 D405 自动曝光）" if auxiliary_depth else "RGB"}，'
              f'预热 {args.warmup} 帧；仅传输 RGB。', file=sys.stderr, flush=True)
        for _ in range(args.warmup):
            if stop.is_set():
                return
            pipeline.wait_for_frames(timeout_ms=5000)
        while not stop.is_set():
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            color = frames.get_color_frame()
            if not color:
                continue
            ok, encoded = cv2.imencode('.jpg', np.asanyarray(color.get_data()),
                                      [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
            if not ok:
                continue
            jpeg = encoded.tobytes()
            frame_settings = {}
            for name in ('actual_exposure', 'auto_exposure', 'gain_level'):
                key = getattr(rs.frame_metadata_value, name)
                if color.supports_frame_metadata(key):
                    frame_settings[name] = color.get_frame_metadata(key)
            header = json.dumps({
                'camera': camera, 'frame_number': color.get_frame_number(),
                'camera_timestamp_ms': color.get_timestamp(),
                'timestamp_domain': str(color.get_frame_timestamp_domain()),
                'remote_time': time.time(), 'jpeg_bytes': len(jpeg),
                'frame_settings': frame_settings,
            }, separators=(',', ':')).encode('utf-8')
            sys.stdout.buffer.write(struct.pack('!I', len(header)) + header + jpeg)
            sys.stdout.buffer.flush()
    except BrokenPipeError:
        pass
    finally:
        if started:
            pipeline.stop()


if __name__ == '__main__':
    main()

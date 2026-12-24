"""Read one RealMan ROS 2 camera on demand, or stream the head camera over SSH."""
import argparse
import json
import os
import select
import struct
import sys
import time

import cv2
import message_filters
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image


CAMERAS = {
    'head': (os.environ.get('AFFORDANCE_HEAD_CAMERA', '/head_wide_cam'), '头部'),
    'left_wrist': ('/left_arm_wide_cam', '左腕'),
    'right_wrist': ('/right_arm_wide_cam', '右腕'),
}


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def calibration(msg):
    return {
        'frame_id': msg.header.frame_id, 'width': msg.width, 'height': msg.height,
        'k': list(msg.k), 'd': list(msg.d), 'r': list(msg.r), 'p': list(msg.p),
        'distortion_model': msg.distortion_model,
    }


def depth_png(msg):
    if msg.encoding != '16UC1':
        raise ValueError(f'深度图编码为 {msg.encoding}，需要 16UC1')
    pixels = np.ndarray((msg.height, msg.width), buffer=msg.data,
                        dtype='>u2' if msg.is_bigendian else '<u2', strides=(msg.step, 2))
    ok, png = cv2.imencode('.png', pixels.astype(np.uint16, copy=False),
                           [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError('深度图 PNG 编码失败')
    return memoryview(png).cast('B')


class Camera:
    """One ROS node, with subscriptions only for the active consumers."""

    def __init__(self, node, camera_id):
        self.node = node
        self.id = camera_id
        self.prefix, self.name = CAMERAS[camera_id]
        self.color_topic = self.prefix + '/color/image_raw/compressed'
        self.depth_topic = self.prefix + '/depth/image_raw'
        self.wrist_map = None
        self.subscriptions = {}
        self.info = {}
        self.sequence = 0
        self.last_depth = 0
        self.filters = None

    def subscribe(self, channel):
        if channel in self.subscriptions:
            return
        color = channel == 'color'
        image = self.node.create_subscription(
            CompressedImage if color else Image, self.color_topic if color else self.depth_topic,
            self.on_color if color else self.on_depth, qos_profile_sensor_data)
        info = self.node.create_subscription(
            CameraInfo, f'{self.prefix}/{channel}/camera_info',
            lambda msg: self.info.update({channel: msg}), qos_profile_sensor_data)
        self.subscriptions[channel] = (image, info)

    def release(self, channel):
        self.filters = None
        for subscription in self.subscriptions.pop(channel, ()):
            self.node.destroy_subscription(subscription)
        self.info.pop(channel, None)
        self.wrist_map = None

    def on_color(self, msg):
        if 'color' not in self.info or stamp_ns(msg.header) < self.since:
            return
        if self.filters:
            self.filters[0].signalMessage(msg)
        else:
            self.result = (msg, None)

    def on_depth(self, msg):
        if self.filters and 'depth' in self.info and stamp_ns(msg.header) >= self.since:
            self.filters[1].signalMessage(msg)

    def accept(self, color, depth):
        # A previous RGB-D request may have left an unmatched image in the queue.
        if min(stamp_ns(color.header), stamp_ns(depth.header)) >= self.since:
            self.result = (color, depth)

    def take(self, rgbd, since, deadline, idle):
        self.since, self.result = since, None
        self.subscribe('color')
        if rgbd:
            self.subscribe('depth')
            self.last_depth = time.monotonic()
            if self.filters is None:
                self.filters = [message_filters.SimpleFilter(), message_filters.SimpleFilter()]
                sync = message_filters.ApproximateTimeSynchronizer(self.filters, queue_size=6, slop=1/60)
                sync.registerCallback(self.accept)
        else:
            self.filters = None
            if time.monotonic() - self.last_depth >= idle:
                self.release('depth')
        while rclpy.ok():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if select.select([sys.stdin], [], [], 0)[0]:
                raise EOFError
            rclpy.spin_once(self.node, timeout_sec=min(remaining, 0.25))
            if self.result:
                color, depth = self.result
                self.result = None
                return color, depth

    def rectify_wrist(self, jpeg, color, depth):
        # RealMan D405G uses the left imager for both streams (identity
        # depth-to-color transform). Rectify RGB onto the pinhole depth grid
        # so measured depth values and pixel support remain untouched.
        if self.wrist_map is None:
            self.wrist_map = cv2.initUndistortRectifyMap(
                np.array(color['k']).reshape(3, 3), np.array(color['d']), None,
                np.array(depth['k']).reshape(3, 3), (depth['width'], depth['height']), cv2.CV_16SC2)
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        rectified = cv2.remap(bgr, *self.wrist_map, cv2.INTER_LINEAR)
        ok, image = cv2.imencode('.jpg', rectified, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError('腕部 RGB 对齐图编码失败')
        return memoryview(image).cast('B')

    def write(self, color, depth):
        if 'jpeg' not in color.format.lower():
            raise ValueError(f'彩色图格式为 {color.format}，需要 JPEG')
        jpeg = memoryview(color.data)
        info = calibration(self.info['color'])
        color_ns = stamp_ns(color.header)
        camera = dict(id=self.id, name=f'RealMan {self.name} RGB-D', width=info['width'], height=info['height'],
                      color_topic=self.color_topic, depth_topic=self.depth_topic, color_info=info)
        self.sequence += 1
        meta = dict(camera=camera, frame_number=self.sequence, color_stamp_ns=color_ns,
                    color_frame_id=color.header.frame_id, jpeg_bytes=len(jpeg))
        png = b''
        if depth is not None:
            png = depth_png(depth)
            depth_ns = stamp_ns(depth.header)
            camera['depth_info'] = calibration(self.info['depth'])
            if self.id != 'head' and depth.header.frame_id != color.header.frame_id:
                target = camera['depth_info']
                jpeg = self.rectify_wrist(jpeg, info, target)
                camera.update(raw_color_info=info, color_info=target, width=target['width'],
                              height=target['height'], alignment='color_to_depth')
                meta.update(color_frame_id=depth.header.frame_id, jpeg_bytes=len(jpeg))
            meta.update(depth_stamp_ns=depth_ns, depth_frame_id=depth.header.frame_id,
                        sync_delta_ms=(depth_ns - color_ns) / 1e6, depth_encoding=depth.encoding,
                        depth_unit_m=0.001, depth_png_bytes=len(png))
        meta['remote_time'] = time.time()
        header = json.dumps(meta, separators=(',', ':')).encode()
        # -u makes stdout unbuffered. Avoid copying three large buffers into one.
        for block in (struct.pack('!I', len(header)) + header, jpeg, png):
            sys.stdout.buffer.write(block)
        sys.stdout.buffer.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fps', type=int, required=True, help='最大传输帧率')
    parser.add_argument('--pull', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rclpy.init(args=[])
    node = rclpy.create_node(f'affordance_rgbd_{os.getpid()}',
                             enable_rosout=False, start_parameter_services=False)
    camera = Camera(node, 'head')
    idle = 3
    next_send = 0.0
    try:
        while rclpy.ok():
            if args.pull:
                if camera.subscriptions and not select.select([sys.stdin], [], [], idle)[0]:
                    camera.release('depth')
                    camera.release('color')
                line = sys.stdin.buffer.readline()
                if not line:
                    break
                kind, since, deadline, selected = line.split()
                if selected.decode() != camera.id:
                    camera.release('depth')
                    camera.release('color')
                    camera = Camera(node, selected.decode())
                rgbd, since, deadline = kind == b'D', int(since), float(deadline)
            else:
                rgbd, since, deadline = True, 0, float('inf')
            if args.pull and next_send > time.monotonic() and select.select(
                    [sys.stdin], [], [], max(0, next_send - time.monotonic()))[0]:
                break
            pair = camera.take(rgbd, since, deadline, idle)
            if not args.pull and time.monotonic() < next_send:
                continue  # Keep draining the continuous SSH stream between sends.
            if pair is None:
                sys.stdout.buffer.write(b'\0')
                continue
            next_send = time.monotonic() + 1 / args.fps
            if args.pull:
                sys.stdout.buffer.write(b'\1')
            camera.write(*pair)
    except (EOFError, BrokenPipeError):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

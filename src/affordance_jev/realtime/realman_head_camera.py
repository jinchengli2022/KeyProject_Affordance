"""Read the robot's running ROS 2 head camera and stream paired JPEG / uint16 PNG."""
import argparse
from functools import partial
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


HEAD = os.environ.get('AFFORDANCE_HEAD_CAMERA', '/head_wide_cam')
COLOR = f'{HEAD}/color/image_raw/compressed'
DEPTH = f'{HEAD}/depth/image_raw'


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
        raise ValueError(f'头部深度图编码为 {msg.encoding}，需要 16UC1')
    pixels = np.ndarray((msg.height, msg.width), buffer=msg.data,
                        dtype='>u2' if msg.is_bigendian else '<u2', strides=(msg.step, 2))
    ok, png = cv2.imencode('.png', pixels.astype(np.uint16, copy=False),
                           [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError('深度图 PNG 编码失败')
    return png.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fps', type=int, required=True, help='最大传输帧率')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rclpy.init(args=[])
    node = rclpy.create_node(f'affordance_head_rgbd_{os.getpid()}',
                             enable_rosout=False, start_parameter_services=False)
    info = {}
    sequence = 0
    next_send = 0.0

    def send(color, depth):
        nonlocal sequence, next_send
        now = time.monotonic()
        if now < next_send or len(info) != 2:
            return
        if 'jpeg' not in color.format.lower():
            raise ValueError(f'头部彩色图格式为 {color.format}，需要 JPEG')
        jpeg = bytes(color.data)
        png = depth_png(depth)
        color_ns, depth_ns = stamp_ns(color.header), stamp_ns(depth.header)
        sequence += 1
        header = json.dumps({
            'camera': {'name': 'RealMan 头部 RGB-D', 'width': info['color']['width'],
                       'height': info['color']['height'], 'color_topic': COLOR, 'depth_topic': DEPTH,
                       'color_info': info['color'], 'depth_info': info['depth']},
            'frame_number': sequence, 'color_stamp_ns': color_ns, 'depth_stamp_ns': depth_ns,
            'color_frame_id': color.header.frame_id, 'depth_frame_id': depth.header.frame_id,
            'sync_delta_ms': (depth_ns - color_ns) / 1e6, 'depth_encoding': depth.encoding,
            'depth_unit_m': 0.001,
            'remote_time': time.time(), 'jpeg_bytes': len(jpeg), 'depth_png_bytes': len(png),
        }, separators=(',', ':')).encode()
        sys.stdout.buffer.write(struct.pack('!I', len(header)) + header + jpeg + png)
        sys.stdout.buffer.flush()
        next_send = now + 1 / args.fps

    def update(channel, msg):
        info[channel] = calibration(msg)

    try:
        for channel in ('color', 'depth'):
            node.create_subscription(CameraInfo, f'{HEAD}/{channel}/camera_info',
                                     partial(update, channel), qos_profile_sensor_data)
        color = message_filters.Subscriber(node, CompressedImage, COLOR, qos_profile=qos_profile_sensor_data)
        depth = message_filters.Subscriber(node, Image, DEPTH, qos_profile=qos_profile_sensor_data)
        # Half the native 30 Hz period keeps each color sample with its nearest depth frame.
        sync = message_filters.ApproximateTimeSynchronizer([color, depth], queue_size=6, slop=1/60)
        sync.registerCallback(send)
        print(f'订阅 {COLOR} 和 {DEPTH}，最多传输 {args.fps} 对/秒', file=sys.stderr, flush=True)
        # The parent closes stdin when the service exits (local pipe or SSH).
        while rclpy.ok() and not select.select([sys.stdin], [], [], 0)[0]:
            rclpy.spin_once(node, timeout_sec=0.25)
    except BrokenPipeError:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

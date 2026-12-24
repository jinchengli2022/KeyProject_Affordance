"""Local ROS 2 subscription and RGB-D frame decoding."""
from collections import deque
import json
from pathlib import Path
import shlex
import struct
import subprocess
import threading


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) == size:
        return data
    # Unbuffered pipes may split a JPEG / PNG into many reads.
    chunks = [data]
    remaining = size - len(data)
    while remaining:
        part = stream.read(remaining)
        if not part:
            raise EOFError('相机数据流已关闭')
        chunks.append(part)
        remaining -= len(part)
    return b''.join(chunks)


def read_frame(stream):
    size = struct.unpack('!I', read_exact(stream, 4))[0]
    if not 0 < size <= 65536:
        raise ValueError('相机数据头损坏')
    meta = json.loads(read_exact(stream, size))
    jpeg_size = meta['jpeg_bytes']
    if type(jpeg_size) is not int or not 0 < jpeg_size <= 8 * 1024 * 1024:
        raise ValueError('JPEG 大小无效')
    jpeg = read_exact(stream, jpeg_size)
    if not jpeg.startswith(b'\xff\xd8') or not jpeg.endswith(b'\xff\xd9'):
        raise ValueError('JPEG 数据损坏')
    return meta, jpeg, 4 + size + jpeg_size


def read_rgbd_frame(stream):
    meta, jpeg, size = read_frame(stream)
    depth_size = meta['depth_png_bytes']
    if type(depth_size) is not int or not 0 < depth_size <= 8 * 1024 * 1024:
        raise ValueError('深度 PNG 大小无效')
    png = read_exact(stream, depth_size)
    if not png.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('深度 PNG 数据损坏')
    return meta, jpeg, size + depth_size, png


class ProcessCamera:
    def __init__(self, args):
        self.args = args
        self.process = None
        self.errors = deque(maxlen=8)
        self.lock = threading.RLock()
        self.closed = False

    def start(self):
        with self.lock:
            if self.closed:
                raise EOFError('相机连接已关闭')
            return self._start()

    def _start(self):
        self.stop_stream()
        self.errors.clear()
        process = subprocess.Popen(self.process_command(),
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, bufsize=0)
        self.process = process

        def drain_errors():
            try:
                for line in process.stderr:
                    text = line.decode('utf-8', errors='replace').strip()
                    self.errors.append(text)
                    print(f'[相机] {text}', flush=True)
            except (ValueError, OSError):
                pass  # The main thread can close stderr during shutdown.

        threading.Thread(target=drain_errors, daemon=True).start()
        return process.stdout

    def stop_stream(self):
        with self.lock:
            self._stop_stream()

    def _stop_stream(self):
        process, self.process = self.process, None
        if process is not None:
            try:
                process.stdin.close()
                process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            finally:
                for stream in (process.stdout, process.stderr):
                    stream.close()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.stop_stream()


def realman_command(fps, python="/usr/bin/python3", *, pull=False):
    # Pass the subscriber inline so neither mode updates a robot program on disk.
    source = Path(__file__).with_name('realman_head_camera.py').read_text()
    profile = Path(__file__).with_name('realman_udp.xml').read_text()
    launch = shlex.join([python, '-u', '-c', source, '--fps', str(fps)])
    if pull:
        launch += ' --pull'
    command = f"""set -e
umask 077
if [[ -f /rm_app/rm_robot_ws/install/setup.bash ]]; then
  root="${{AFFORDANCE_RUNTIME:-$HOME/ke2/affordance/.runtime}}/camera"
  export AFFORDANCE_HEAD_CAMERA=/head_wide_cam
else
  root=/home/realman/ssd/ljc/camera
  export AFFORDANCE_HEAD_CAMERA=/head_cam
fi
mkdir -p "$root"
cd "$root"
export HOME="$PWD/home" TMPDIR="$PWD/tmp" ROS_HOME="$PWD/ros_home" ROS_LOG_DIR="$PWD/ros_logs"
mkdir -p "$HOME" "$TMPDIR" "$ROS_HOME" "$ROS_LOG_DIR"
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
if [[ "$AFFORDANCE_HEAD_CAMERA" == /head_wide_cam ]]; then
  source /opt/ros/humble/setup.bash >&2
  source /rm_app/rm_robot_ws/install/setup.bash >&2
  export ROS_LOCALHOST_ONLY=1
else
  source /rm_app/rm_robot_bringup/scripts/setup.bash >&2
  stage=$(mktemp "$TMPDIR/udp.XXXXXXXX.xml")
cat > "$stage" <<'XML'
{profile}
XML
  profile="$PWD/udp.xml"
  mv "$stage" "$profile"
  export FASTDDS_DEFAULT_PROFILES_FILE="$profile" FASTRTPS_DEFAULT_PROFILES_FILE="$profile"
fi
exec {launch}"""
    return ['bash', '-c', command]


class LocalRealManHeadCamera(ProcessCamera):
    def connect(self):
        print('通过本机 ROS 2 按需订阅 RealMan 头部或腕部相机', flush=True)

    def process_command(self):
        return realman_command(self.args.fps, pull=True)

    def take(self, stream, rgbd, since_ns, deadline, camera_id):
        """One request at a time on the local pipe. Both ends share the robot clock."""
        with self.lock:
            if self.closed:
                raise EOFError('相机连接已关闭')
            kind = 'D' if rgbd else 'C'
            self.process.stdin.write(f'{kind} {since_ns} {deadline} {camera_id}\n'.encode())
        if read_exact(stream, 1) == b'\0':
            return None
        return read_rgbd_frame(stream) if rgbd else read_frame(stream)

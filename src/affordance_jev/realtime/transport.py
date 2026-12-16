"""Authenticated camera transports and their binary frame formats."""
from collections import deque
import json
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile
import threading


def read_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise EOFError('远端相机数据流已关闭')
        data.extend(chunk)
    return bytes(data)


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


class SSHCamera(ProcessCamera):
    def __init__(self, args):
        super().__init__(args)
        self.directory = tempfile.TemporaryDirectory(prefix='affordance-ssh-')
        self.socket = str(Path(self.directory.name) / 'connection')
        self.target = f'{args.ssh_user}@{args.ssh_host}'
        self.common = ['ssh', '-p', str(args.ssh_port), '-S', self.socket,
                       '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=10',
                       '-o', 'ServerAliveCountMax=3', '-o', 'StrictHostKeyChecking=accept-new']

    def connect(self):
        print(f'连接相机服务器 {self.target}:{self.args.ssh_port}（如需密码，请在终端输入）', flush=True)
        subprocess.run(self.common + ['-M', '-N', '-f', '-o', 'ControlPersist=no', self.target], check=True)

    def stream_command(self):
        source = Path(__file__).with_name('remote_camera.py').read_text()
        return shlex.join([
            self.args.remote_python, '-u', '-c', source,
            '--serial', self.args.serial, '--width', str(self.args.width),
            '--height', str(self.args.height), '--fps', str(self.args.fps),
            '--jpeg-quality', str(self.args.jpeg_quality),
            '--warmup', str(self.args.warmup),
        ])

    def process_command(self):
        return self.common + ['-T', '-o', 'BatchMode=yes', self.target, self.stream_command()]

    def close(self):
        with self.lock:
            if self.closed:
                return
            super().close()
            try:
                subprocess.run(self.common + ['-O', 'exit', self.target],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=12)
            except (subprocess.TimeoutExpired, OSError):
                pass
            self.directory.cleanup()


def realman_command(args):
    # Pass the subscriber inline so neither mode updates a robot program on disk.
    source = Path(__file__).with_name('realman_head_camera.py').read_text()
    profile = Path(__file__).with_name('realman_udp.xml').read_text()
    launch = shlex.join([args.remote_python, '-u', '-c', source, '--fps', str(args.fps)])
    command = f"""set -e
umask 077
root=/home/realman/ssd/ljc/camera
mkdir -p "$root"
cd "$root"
export HOME="$PWD/home" TMPDIR="$PWD/tmp" ROS_HOME="$PWD/ros_home" ROS_LOG_DIR="$PWD/ros_logs"
mkdir -p "$HOME" "$TMPDIR" "$ROS_HOME" "$ROS_LOG_DIR"
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
source /rm_app/rm_robot_bringup/scripts/setup.bash >&2
stage=$(mktemp "$TMPDIR/udp.XXXXXXXX.xml")
cat > "$stage" <<'XML'
{profile}
XML
profile="$PWD/udp.xml"
mv "$stage" "$profile"
export FASTDDS_DEFAULT_PROFILES_FILE="$profile" FASTRTPS_DEFAULT_PROFILES_FILE="$profile"
exec {launch}"""
    return ['bash', '-c', command]


class RealManHeadCamera(SSHCamera):
    def stream_command(self):
        return shlex.join(realman_command(self.args))


class LocalRealManHeadCamera(ProcessCamera):
    def connect(self):
        print('通过本机 ROS 2 订阅 RealMan 头部相机', flush=True)

    def process_command(self):
        return realman_command(self.args)


class TCPCamera:
    """Framed RGB via a loopback-only SSH reverse tunnel from a desktop camera."""
    def __init__(self, args):
        self.port = args.camera_tcp_port
        self.socket = self.stream = None
        self.errors = deque(maxlen=8)
        self.lock = threading.RLock()
        self.closed = False

    def connect(self):
        print(f'连接桌面相机 SSH 隧道 127.0.0.1:{self.port}', flush=True)

    def start(self):
        import socket
        with self.lock:
            if self.closed:
                raise EOFError('相机连接已关闭')
            self.stop_stream()
            self.socket = socket.create_connection(('127.0.0.1', self.port), timeout=10)
            self.stream = self.socket.makefile('rb')
            return self.stream

    def stop_stream(self):
        import socket
        with self.lock:
            sock, stream = self.socket, self.stream
            self.socket = self.stream = None
            if sock:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            if stream:
                stream.close()
            if sock:
                sock.close()

    def close(self):
        with self.lock:
            self.closed = True
            self.stop_stream()

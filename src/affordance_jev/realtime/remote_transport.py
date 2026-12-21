"""Development server transports for remote RGB and RGB-D sources."""
from collections import deque
from pathlib import Path
import shlex
import subprocess
import tempfile
import threading

from .transport import ProcessCamera, realman_command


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


class RealManHeadCamera(SSHCamera):
    def stream_command(self):
        return shlex.join(realman_command(self.args.fps, self.args.remote_python))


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

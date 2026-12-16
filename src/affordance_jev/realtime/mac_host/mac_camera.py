"""Supervise macOS capture: rediscover missing devices and reconnect on frame loss."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['realsense', 'macbook', 'iphone'], default='realsense')
    parser.add_argument('--port', type=int, default=18814)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    state_dir = Path(os.environ['CAMERA_STATE_DIR'])
    lock = (state_dir / 'camera.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('采集服务已在运行；请先停止现有采集服务。')
    pidfile = state_dir / 'camera.pid'
    pidfile.write_text(str(os.getpid()))
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    process = None
    exit_code = 0
    try:
        while not stop.is_set():
            # A new process refreshes AVFoundation discovery after the phone reappears.
            try:
                process = subprocess.Popen(
                    [sys.executable, '-u', str(base / 'mac_camera_worker.py'),
                     '--device', args.device, '--port', str(args.port)],
                    stdin=subprocess.DEVNULL)
            except OSError as exc:
                if exc.errno not in (11, 35):
                    raise
                print('本机进程资源不足，暂停创建采集进程，30 秒后再试。', flush=True)
                stop.wait(30)
                continue
            while process.poll() is None and not stop.wait(0.2):
                pass
            if stop.is_set():
                break
            if process.returncode in (77, 78):
                exit_code = process.returncode
                break  # Permission denied or ambiguous camera selection needs user action.
            print(f'采集进程已结束（{process.returncode}），3 秒后重新检测 {args.device}', flush=True)
            stop.wait(3)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=7)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if pidfile.exists() and pidfile.read_text().strip() == str(os.getpid()):
            pidfile.unlink()
        if stop.is_set():
            status = dict(state='stopped', message='采集服务已停止', device=args.device,
                          updated_at=time.time())
            path = state_dir / 'camera_status.json'
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(status, ensure_ascii=False))
            temp.replace(path)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())

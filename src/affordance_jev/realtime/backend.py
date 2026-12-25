"""Resident model workers, one visible GPU, no historical output dependency."""
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time


from .rpc import pack, unpack
from .triton_cache import check_triton_cache
from ..paths import PROJECT


class Worker:
    def __init__(self, python, module, kind, directory, logs, stop):
        self.socket = str(directory / f"{kind}.sock")
        self.connection = None
        self.process = None
        self.stop = stop
        self.log = logs / f"{kind}.log"
        self.stream = self.log.open("w", encoding="utf-8")
        env = {
            **os.environ, "PYTHONPATH": str(PROJECT / "src"),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1",
            "OMP_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false",
        }
        try:
            self.process = subprocess.Popen(
                [str(python), "-m", module, "--socket", self.socket, "--root", str(directory)],
                stdout=self.stream, stderr=subprocess.STDOUT, env=env, start_new_session=True,
            )
        except BaseException:
            self.stream.close()
            raise

    def wait_ready(self):
        started = time.monotonic()
        while not Path(self.socket).exists():
            if self.stop.wait(0.2):
                raise InterruptedError("模型启动已取消")
            if self.process.poll() is not None:
                raise RuntimeError(f"模型进程退出，请检查 {self.log}")
            if time.monotonic() - started > 600:
                raise TimeoutError(f"模型加载超时，请检查 {self.log}")
        self.connection = Client(self.socket, family="AF_UNIX", authkey=b"affordance-local-latency")
        if not self.call(cmd="ping")["ready"]:
            raise RuntimeError(f"模型未就绪：{self.log}")

    def call(self, **payload):
        if self.stop.is_set():
            raise InterruptedError("推理已停止")
        self.connection.send(pack(payload))
        started = time.monotonic()
        while not self.connection.poll(0.2):
            if self.stop.is_set():
                raise InterruptedError("推理已停止")
            if self.process.poll() is not None:
                raise RuntimeError(f"模型进程退出，请检查 {self.log}")
            if time.monotonic() - started > 180:
                raise TimeoutError(f"模型响应超时，请检查 {self.log}")
        reply = self.connection.recv()
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        return unpack(reply["result"])

    def close(self):
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=8)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
        if self.connection is not None:
            self.connection.close()
        self.stream.close()


class Backend:
    def __init__(self, args, config, output, stop):
        self.args, self.config, self.stop = args, config, stop
        self.output = output
        self.directory = None
        self.workers = []
        self.lock = threading.Lock()

    def load(self, progress):
        check_triton_cache(progress)
        self.output.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(prefix="aff-jev-live-")
        root = Path(self.directory.name)
        source = self.config["foreground_selector"]["method"]
        models = {key: str(getattr(self.args, key)) for key in (
            "partglee_root", "partglee_weights", "clip_model", "valen_model", f"{source}_model",
        )}
        workers = [
            ("partglee", self.args.partglee_python, "affordance_jev.realtime.part_worker"),
            ("valen", self.args.valen_python, "affordance_jev.realtime.worker"),
            (source, self.args.valen_python if source == "yoloe" else self.args.sam3_python,
             "affordance_jev.realtime.foreground"),
        ]
        (root / "models.json").write_text(json.dumps(models))
        (root / "pipeline.json").write_text(json.dumps(self.config))
        for kind, python, module in workers:
            progress(f"正在加载 {kind}…")
            with self.lock:
                if self.stop.is_set():
                    raise InterruptedError("模型启动已取消")
                worker = Worker(python, module, kind, root, self.output, self.stop)
                self.workers.append(worker)
            worker.wait_ready()
            setattr(self, kind, worker)

    def predict(self, rgb, settings, *, camera_id=None):
        from .pipeline import predict
        return predict(self, rgb, settings, camera_id=camera_id)

    def close(self):
        with self.lock:
            for worker in reversed(self.workers):
                worker.close()
            self.workers.clear()
            if self.directory is not None:
                self.directory.cleanup()
                self.directory = None

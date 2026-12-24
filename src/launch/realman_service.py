"""Manage the two robot profiles as one transient user service on the Orin."""
import argparse
import http.client
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]
UNIT = "realman-affordance.service"
CONTROL = ["systemctl", "--user"]


def service():
    fields = "ActiveState,MainPID,WorkingDirectory,Environment"
    data = subprocess.check_output([*CONTROL, "show", UNIT, "--property=" + fields], text=True)
    state = dict(line.split("=", 1) for line in data.splitlines())
    env = dict(pair.split("=", 1) for pair in shlex.split(state["Environment"]))
    return state, env


def status(state, env):
    port = env["AFFORDANCE_WEB_PORT"]
    api_port = env["AFFORDANCE_API_PORT"]
    print(f'{env["AFFORDANCE_ROBOT_PROFILE"]} · {state["ActiveState"]} · PID {state["MainPID"]} · 控制 {port} · HTTP API {api_port}')
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=3)
    try:
        conn.request("GET", "/api/status")
        info = json.load(conn.getresponse())
        conn.close()
        conn = http.client.HTTPConnection("127.0.0.1", int(api_port), timeout=3)
        conn.request("GET", "/api/v1/health")
        health = json.load(conn.getresponse())
    except (OSError, http.client.HTTPException):
        print("HTTP 尚未就绪，请稍后查询。")
        return 1
    finally:
        conn.close()
    model, camera = info["model"], info["camera"]
    message = model["error"] or model["message"]
    standby = camera.get("state") == "standby"
    source = "按需待命" if standby else "等待取帧"
    if camera["connected"]:
        kind = "RGB-D" if camera.get("has_depth", True) else "RGB 预览"
        source = f'{kind} · 帧 {camera["sequence"]}'
    elif camera.get("timeout"):
        source = "RGB-D 配对超时" if camera["timeout"] == "rgbd" else "RGB 取帧超时"
    print(f'模型 {model["foreground"]} · {message} | 相机 {camera["error"] or source}')
    print(f'按需推理 · {camera["id"]} · http://127.0.0.1:{api_port}/api/v1/affordance')
    return 0 if health["ready"] and (standby or camera["connected"]) else 1


def main(profile, args):
    parser = argparse.ArgumentParser(description="RealMan 常驻推理服务。启动参数可接在 start 后。")
    parser.add_argument("command", choices=("start", "status", "stop"), nargs="?", default="start")
    launch = ["/usr/bin/bash", str(PROJECT / "src/launch/realman_env.sh"), profile]
    if args == ["start", "--help"]:
        os.execv(launch[0], [*launch, "--help"])
    if not args or args[0].startswith("-"):
        args = ["start", *args]
    options, extra = parser.parse_known_args(args)
    if options.command != "start" and extra:
        parser.error("status 和 stop 无需启动参数")
    if "--dry-run" in extra:
        os.execv(launch[0], [*launch, *extra])
    state, env = service()
    active = state["ActiveState"] not in ("inactive", "failed")
    if active:
        if state["WorkingDirectory"] != str(PROJECT) or env.get("AFFORDANCE_ROBOT_PROFILE") != profile:
            print(f'当前运行的是 {state["WorkingDirectory"]} 下的 {env.get("AFFORDANCE_ROBOT_PROFILE")}，'
                  '请用对应入口停止后再切换。', file=sys.stderr)
            return 1
        if options.command == "stop":
            subprocess.run([*CONTROL, "stop", UNIT], check=True)
            print("已停止推理服务。")
            return 0
        if options.command == "start":
            print("服务已启动，沿用当前配置。")
            return 0
        return status(state, env)
    if options.command != "start":
        print("推理服务已停止。")
        return 3 if options.command == "status" else 0

    # Check paths and options before detaching so input errors stay in the terminal.
    config = json.loads(subprocess.check_output([*launch, *extra, "--dry-run"]))
    port = config["url"].rsplit(":", 1)[1]
    api_port = config["api_port"]
    subprocess.run([
        "systemd-run", "--user", "--collect", "--service-type=exec", f"--unit={UNIT}",
        f"--working-directory={PROJECT}", "--property=KillMode=mixed", "--property=TimeoutStopSec=60",
        f"--setenv=AFFORDANCE_ROBOT_PROFILE={profile}", f"--setenv=AFFORDANCE_WEB_PORT={port}",
        f"--setenv=AFFORDANCE_API_PORT={api_port}",
        *launch, *extra,
    ], check=True)
    print(f"后台启动 {profile} · 控制 {port} · HTTP API {api_port}，用 status 确认模型和相机就绪。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1], sys.argv[2:]))
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)

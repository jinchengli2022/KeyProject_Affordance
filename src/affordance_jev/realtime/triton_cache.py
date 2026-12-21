"""Isolate broken entries in the robot's private Triton cache before loading models."""
from datetime import datetime
import json
import os
from pathlib import Path
import re


def invalid_artifact(path):
    if path.stat().st_size == 0:
        return True
    if path.suffix != ".json":
        return False
    try:
        data = json.loads(path.read_bytes())
    except ValueError:
        return True
    if not isinstance(data, dict):
        return True
    if path.name.endswith(".autotune.json"):
        return not data.get("configs_timings")
    if path.name.startswith("__grp__"):
        return not data.get("child_paths")
    return not data.get("hash")


def check_triton_cache(log):
    runtime = os.getenv("AFFORDANCE_RUNTIME")
    if not runtime:
        return
    cache = Path(runtime) / "home/.cache/triton"
    if os.getenv("TRITON_CACHE_DIR") != str(cache) or cache.resolve() != cache:
        log("Triton 缓存未使用机器人项目专用目录，跳过自动检查。")
        return

    log("正在检查 Triton 缓存…")
    if not cache.exists():
        log("Triton 缓存尚未创建，将在首次使用时生成。")
        return
    # Triton 3.5 stores each compilation or tuning result under a base32 key.
    # Its temporary staging directories and non-cache files are not artifacts.
    backup = cache.with_name("triton_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    moved = invalid = 0
    for entry in sorted(cache.iterdir()):
        if not re.fullmatch(r"[A-Z2-7]{52}", entry.name) or entry.is_symlink() or not entry.is_dir():
            continue
        bad = [p for p in entry.iterdir() if not p.is_symlink() and p.is_file()
               and p.suffix in {".json", ".cubin", ".so", ".ttir", ".ttgir", ".llir", ".ptx", ".source"}
               and invalid_artifact(p)]
        if not bad:
            continue
        if not moved:
            backup.mkdir()
            log(f"Triton 缓存异常，备份目录为 {backup}")
        # Keep the group manifest and compiled files together on the same disk.
        entry.rename(backup / entry.name)
        moved += 1
        invalid += len(bad)
        log(f"Triton 已移出 {entry.name}，发现 {len(bad)} 个异常文件，含 {bad[0].name}")
    if moved:
        log(f"Triton 已备份 {moved} 个缓存目录，共 {invalid} 个异常文件。下次使用时自动重新编译。")
    else:
        log("Triton 缓存检查通过。")
        previous = max(cache.parent.glob("triton_backup_*"), default=None)
        if previous:
            log(f"Triton 上次备份保存在 {previous}")

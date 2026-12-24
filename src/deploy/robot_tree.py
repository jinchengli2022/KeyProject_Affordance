"""Print a deployable Git tree from a server commit, without modifying any checkout."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def git(*args, **kwargs):
    return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parents[2], **kwargs)


# Only these application files go to the device. A new server tool is never
# included just because it happens to live beside the runtime modules.
FILES = {
    ".gitignore", "API/README.md", "API/__init__.py", "API/affordance.py", "API/robot.py",
    "config/requirements-orin-partglee.txt", "config/requirements-orin-valen-4b-sft.txt",
    "scripts/infer_realman_on_robot_original.sh", "scripts/infer_realman_on_robot_optimized.sh",
    "src/launch/realman_env.sh", "src/launch/realman_service.py", "config/realtime_prompts.json",
    "config/realtime_remote_sam3_evidence.json",
}
PACKAGE = "src/affordance_jev/"
REALTIME = PACKAGE + "realtime/"
FILES.update(PACKAGE + name + ".py" for name in "__init__ common cuda_graph paths visualization".split())
FILES.update(REALTIME + name + ".py" for name in (
    "__init__ backend cli foreground history part_worker pipeline pointcloud profiles prompts "
    "realman_head_camera robot rpc sam3_worker server snapshot transport triton_cache valen valen_language valen_vision "
    "worker worker_service yoloe"
).split())
FILES.add(REALTIME + "realman_udp.xml")
ASSETS = (PACKAGE + "assets/", PACKAGE + "segmentation/", REALTIME + "web/")
VENDOR = "src/third_party/PartGLEE/"
PARTGLEE = "projects/PartGLEE/partglee/"
RENAME = {
    "src/deploy/robot-readme.md": "README.md",
    "src/deploy/robot-agents.md": "AGENTS.md",
    "src/deploy/partglee_init.py": VENDOR + PARTGLEE + "__init__.py",
}


def vendor_required(path):
    # Keep the extension sources for ARM64 builds and dataset metadata used
    # by PartGLEE's category constants. Skip trainers, evaluators and examples.
    if " copy" in path or path.endswith(("/test.py", "/make.sh", ".md")):
        return False
    if path.startswith("detectron2/"):
        return path.split("/")[1] in {
            "__init__.py", "checkpoint", "config", "data", "layers", "modeling",
            "projects", "structures", "utils",
        } and path not in {
            "detectron2/data/benchmark.py", "detectron2/utils/analysis.py",
            "detectron2/utils/testing.py", "detectron2/utils/video_visualizer.py",
            "detectron2/utils/collect_env.py",
        }
    if path.startswith(PARTGLEE):
        name = path[len(PARTGLEE):]
        return name in {"PartGLEE.py", "config.py", "backbone/__init__.py", "backbone/swin.py",
                        "backbone/registry.py", "backbone/backbone.py", "backbone/build.py",
                        "backbone/resnet.py", "data/seginw/seginw_categories.py"} or name.startswith(
            ("data/datasets/", "models/", "utils/", "language/", "modules/"))
    return path in {"setup.cfg", "setup.py"} or path.startswith(("datasets/", "projects/PartGLEE/configs/"))


def robot_tree(ref):
    entries = {}
    for entry in git("ls-tree", "-rz", ref).split(b"\0"):
        if not entry:
            continue
        obj, name = entry.split(b"\t", 1)
        path = name.decode()
        if (path in FILES or path in RENAME or path.startswith(ASSETS)
                or (path.startswith(VENDOR) and vendor_required(path[len(VENDOR):]))):
            entries[RENAME.get(path, path)] = obj
    missing = (FILES | set(RENAME.values())) - entries.keys()
    if missing:
        raise SystemExit(f"部署源缺失文件 {sorted(missing)}")
    with TemporaryDirectory() as folder:
        env = dict(os.environ, GIT_INDEX_FILE=f"{folder}/index")
        index = b"".join(obj + b"\t" + name.encode() + b"\0" for name, obj in entries.items())
        git("update-index", "-z", "--index-info", input=index, env=env)
        return git("write-tree", env=env).decode().strip()


if __name__ == "__main__":
    print(robot_tree(sys.argv[1] if len(sys.argv) > 1 else "HEAD"))

from pathlib import Path
import os

PROJECT = Path(__file__).resolve().parents[2]


def conda_python(name):
    conda = Path(os.environ.get("CONDA_EXE", Path.home() / "miniconda3/bin/conda"))
    root = Path(os.environ.get("CONDA_ROOT", conda.parent.parent))
    return root / "envs" / name / "bin/python"


def realtime_paths():
    """Shared model and configuration paths for the realtime CLI and Python API."""
    valen = Path(os.getenv("VALEN_PYTHON", conda_python("valen-4b-sft")))
    return {
        "pipeline_config": PROJECT / "config/realtime_remote_sam3_evidence.json",
        "prompt_config": PROJECT / "config/realtime_prompts.json",
        "partglee_python": Path(os.getenv("PARTGLEE_PYTHON", conda_python("partglee"))),
        "valen_python": valen,
        "partglee_root": PROJECT / "src/third_party/PartGLEE",
        "partglee_weights": PROJECT / "model/partglee/PartGLEE_SwinL.pth",
        "clip_model": PROJECT / "model/clip_vit_base_patch32",
        "valen_model": PROJECT / "model/valen", "output": PROJECT / "data/runs",
        "yoloe_model": Path(os.getenv("YOLOE_MODEL", PROJECT / "model/yoloe/yoloe-11l-seg.ts")),
        "sam3_python": Path(os.getenv("SAM3_PYTHON", valen)),
        "sam3_model": Path(os.getenv("SAM3_MODEL", PROJECT / "model/sam3")),
    }

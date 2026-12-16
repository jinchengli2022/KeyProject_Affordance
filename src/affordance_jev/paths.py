from pathlib import Path
import os

PROJECT = Path(__file__).resolve().parents[2]


def conda_python(name):
    conda = Path(os.environ.get("CONDA_EXE", Path.home() / "miniconda3/bin/conda"))
    return conda.parent.parent / "envs" / name / "bin/python"

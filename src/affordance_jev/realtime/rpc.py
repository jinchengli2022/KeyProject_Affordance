import numpy as np
from PIL import Image


def pack(value):
    """Portable RPC data across the separate NumPy/Pillow Conda environments."""
    if isinstance(value, np.ndarray):
        a = np.ascontiguousarray(value)
        return {"__ndarray__": True, "shape": a.shape, "dtype": a.dtype.str, "data": a.tobytes()}
    if isinstance(value, Image.Image):
        return {"__pil__": True, "mode": value.mode, "size": value.size, "data": value.tobytes()}
    if isinstance(value, dict):
        return {k: pack(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [pack(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def unpack(value):
    if isinstance(value, dict):
        if value.get("__ndarray__"):
            return np.frombuffer(value["data"], dtype=np.dtype(value["dtype"])).reshape(value["shape"]).copy()
        if value.get("__pil__"):
            return Image.frombytes(value["mode"], value["size"], value["data"])
        return {k: unpack(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unpack(v) for v in value]
    return value

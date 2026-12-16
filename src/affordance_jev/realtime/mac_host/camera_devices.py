"""Explicit device selection: never fall back to a different physical camera."""


def opencv_avfoundation_devices(video_devices, muxed_devices):
    """Match OpenCV's AVFoundation indices, NOT the OS enumeration order.

    OpenCV 5.0.0 cap_avfoundation_mac.mm combines video + muxed devices and
    sorts by uniqueID before indexing. Device IDs here are ASCII identifiers.
    Keep all entries (including duplicates) exactly as the backend does.
    """
    return sorted([*video_devices, *muxed_devices], key=lambda d: str(d.uniqueID()))


def matches_device(name, device):
    name = name.lower()
    if device == "realsense":
        return "realsense" in name and "rgb" in name
    if device == "iphone":
        return "iphone" in name
    if device == "macbook":
        return "macbook" in name and "iphone" not in name
    raise ValueError(f"Unknown camera device: {device}")

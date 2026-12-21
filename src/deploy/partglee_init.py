"""Register only the PartGLEE architecture and Swin backbone used on RealMan."""
from .config import add_partglee_config
from .PartGLEE import PartGLEE
from .backbone.swin import D2SwinTransformer

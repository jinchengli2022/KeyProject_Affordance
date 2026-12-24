"""Robot snapshots and offline affordance inference."""

from .affordance import Affordance, infer
from .robot import get_affordance, get_affordance_details

__all__ = ["get_affordance", "get_affordance_details", "Affordance", "infer"]

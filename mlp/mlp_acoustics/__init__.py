"""Physics-informed surrogate model for layered acoustic propagation."""

from .config import AcousticConfig
from .model import LayeredAcousticNet

__all__ = ["AcousticConfig", "LayeredAcousticNet"]

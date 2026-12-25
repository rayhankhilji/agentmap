"""The view from above: open aerial and satellite pictures, worldwide."""

from .api import available, look, picture
from .readers import Window

__all__ = ["Window", "available", "look", "picture"]

"""A place to walk through in a browser: the 3D file of a survey in, one HTML file out.

    from agentmap import walk
    path = walk.save(survey, "files/forge/<id>.glb", ws, call={"tool": ..., "arguments": {...}, "seconds": 80})

The page holds everything it needs and asks no server for anything, so it opens offline with a double click. The
visitor walks, rises to 40 m and clicks a wall to read whose photograph is on it, or why there is none. Nothing is
added to make it look complete: what nobody photographed is black in the street and grey from above.

Needs the extra `walk`.
"""

from .page import page, save

__all__ = ["page", "save"]

"""Filesystem paths shared by the STA plotters and website writer."""

import os
from pathlib import Path


def material_directory(root, material):
    """Resolve parent components before Windows applies its path-length limit."""
    path = os.path.abspath(os.path.join(root, material))
    if os.name == "nt" and not path.startswith(("\\\\?\\", "\\\\.\\")):
        if path.startswith("\\\\"):
            path = "UNC\\" + path[2:]
        path = "\\\\?\\" + path
    return Path(path)


def directory(root, material):
    return material_directory(root, material) / "STA"

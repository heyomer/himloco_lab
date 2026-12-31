"""Bridge to the map networks in the folder ``depth2map`` of this repository, which is not an installed package."""

import sys
from pathlib import Path

_FOLDER = Path(__file__).resolve().parents[4] / "depth2map"
if not (_FOLDER / "depth2map" / "footholds.py").is_file():
    raise ImportError(f"{_FOLDER} is missing. Install himloco_lab with 'pip install -e' from the cloned repository.")
sys.path.insert(0, str(_FOLDER))

from .terrain_view import TerrainView  # noqa: E402, F401

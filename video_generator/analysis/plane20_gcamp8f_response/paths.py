"""Paths shared by the directly executable video scripts."""
from pathlib import Path
import sys

VIDEO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = VIDEO_ROOT.parent
# The video tools also run as standalone scripts from their own directory.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXAMPLE = VIDEO_ROOT / 'results' / 'Plane20'
PROFILE = EXAMPLE / 'profile.npz'

"""Make ``src/`` importable: the modules use flat imports such as ``from config import Config``."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

"""Allow one `python3 -B -m unittest` run for the training and refinement suites."""
from pathlib import Path
import sys

project = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(project / "src"), str(project / "refinement")]

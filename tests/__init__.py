"""Mount the published sources in the import layout used by the workers."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

project = Path(__file__).resolve().parents[1]
if not (project / "src").is_dir() and (project / "tools/runtime.json").is_file():
    import atexit

    from tools import datasets

    # Keep the mirror alive for lazy imports during the entire test session.
    _mirror = TemporaryDirectory(prefix="qwen-test-")
    atexit.register(_mirror.cleanup)
    work = Path(_mirror.name)
    datasets.materialize_code(work, set())
    project = work / datasets.PROJECT

sys.path[:0] = [str(project / name) for name in ("src", "refinement", "ops")]

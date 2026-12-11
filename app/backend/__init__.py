"""FastAPI backend for the WT-EXAFS local web app (Phase 3)."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

try:  # allow `uvicorn app.backend.main:app` from a source checkout without `pip install -e .`
    import wtexafs  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPO_ROOT / "src"))

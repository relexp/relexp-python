"""Pytest bootstrap for this repository.

The parent directory (``..``) contains a ``pyproject.toml`` with
``[tool.pytest.ini_options] pythonpath = ["."]``. If pytest discovers that
file as the ini-root (e.g. when invoked from the parent directory, or when
no closer ini file exists), ``.`` resolves relative to *that* directory,
not this one -- which would make ``src`` and ``run`` unimportable even
though the ``ch2`` translation lives entirely under this directory.

Adding this directory explicitly to ``sys.path`` makes ``import
src....`` / ``import run....`` work regardless of which ini file pytest
ends up using as its rootdir.
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

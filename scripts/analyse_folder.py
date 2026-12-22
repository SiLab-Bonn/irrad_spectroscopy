#!/usr/bin/env python3
"""Compatibility wrapper for the analyse-folder CLI.

Prefer the installed console command::

    irrad-analyse-folder /path/to/measurement/folder
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from irrad_spectroscopy.cli import main

if __name__ == "__main__":
    main()

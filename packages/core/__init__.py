"""Hyperlocal forecasting and verification for Figtree House, Nevis."""

import os as _os
from pathlib import Path as _Path

# Météo-France's local BUFR tables (radar sweeps; goes/mf_bufr/NOTICE) must
# be on ecCodes' path before ecCodes first starts: it fixes the path then.
# EXTRA keeps its own definitions behind ours.
_mf = _Path(__file__).resolve().parent.parent / "goes" / "mf_bufr"
if not _mf.is_dir():   # installed layout: nevis_forecast/goes/mf_bufr
    _mf = _Path(__file__).resolve().parent / "goes" / "mf_bufr"
if _mf.is_dir() and "ECCODES_EXTRA_DEFINITION_PATH" not in _os.environ:
    _os.environ["ECCODES_EXTRA_DEFINITION_PATH"] = str(_mf)

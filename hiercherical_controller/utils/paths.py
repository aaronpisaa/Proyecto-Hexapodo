# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

THIS_FILE = Path(__file__).resolve()
PKG_ROOT = next(p for p in [THIS_FILE, *THIS_FILE.parents] if p.name == "hiercherical_controller")
PROJECT_ROOT = PKG_ROOT.parent
CUSTOM_HEXAPOD_ROOT = PROJECT_ROOT / "CustomHexapod"
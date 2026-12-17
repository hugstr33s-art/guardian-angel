#!/usr/bin/env python3
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "tests" / "test_full_system_gauntlet.py"), run_name="__main__")

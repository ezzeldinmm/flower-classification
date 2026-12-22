"""Build the final report HTML from saved outputs and notebook source."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name("build_report_simple.py")), run_name="__main__")

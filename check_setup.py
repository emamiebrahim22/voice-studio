"""Report local prerequisites without downloading or uploading anything."""
import os
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
print("Python", sys.version.split()[0])
print("Git available", bool(shutil.which("git")))
print("Logical CPUs", os.cpu_count())
print("Free GiB on project drive", round(shutil.disk_usage(root).free / 2**30, 1))
if sys.version_info < (3, 10):
    sys.exit("Use Python 3.10 or newer.")

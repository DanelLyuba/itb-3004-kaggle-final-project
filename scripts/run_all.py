"""Reproduce everything with one command (Windows, macOS, Linux), from the repository root:

    python scripts/run_all.py

Steps: download and verify the data -> run the leakage tests -> main experiment -> A-level
CQR experiment. Stops at the first failing step.
"""
import subprocess
import sys

STEPS = [
    ["scripts/download_data.py"],
    ["-m", "pytest", "-q", "tests"],
    ["src/run_main.py"],
    ["src/run_cqr.py"],
]

for step in STEPS:
    print("\n=== python", " ".join(step), flush=True)
    if subprocess.run([sys.executable, *step]).returncode != 0:
        sys.exit(f"Step failed: python {' '.join(step)}")
print("\nAll steps finished. Tables: results/  Figures: figures/")

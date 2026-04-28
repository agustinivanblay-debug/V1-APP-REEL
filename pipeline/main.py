"""
End-to-end orchestrator.

Steps:
  1. transcribe.py (only the raws without a fresh JSON)
  2. refine_tcs.py (guion_grilla.csv -> guion_grilla_refined.csv)
  3. build_xml.py
  4. build_video.py

Usage:
    python pipeline/main.py [--skip-transcribe] [--skip-video] [--model small]
"""

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(cmd):
    print(f"\n$ {' '.join(cmd)}")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"Failed: {cmd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-transcribe", action="store_true")
    ap.add_argument("--skip-refine", action="store_true")
    ap.add_argument("--skip-xml", action="store_true")
    ap.add_argument("--skip-video", action="store_true")
    ap.add_argument("--model", default="small")
    args = ap.parse_args()

    pipeline = ROOT / "pipeline"

    if not args.skip_transcribe:
        run([PY, str(pipeline / "transcribe.py"), "--model", args.model])
    if not args.skip_refine:
        run([PY, str(pipeline / "refine_tcs.py")])
    if not args.skip_xml:
        run([PY, str(pipeline / "build_xml.py")])
    if not args.skip_video:
        run([PY, str(pipeline / "build_video.py")])


if __name__ == "__main__":
    main()

"""Corre todo el pipeline post-LLM desde un `analysis/highlights.json` ya escrito:

  1. analyze.py --revalidate-only      → aplica scope, resolve_segment_ids (si hace falta),
                                          extend_for_completeness, drop_repetitive, escribe
                                          guion_short.csv / guion_long.csv.
  2. refine_tcs.py por versión         → ancla TCs a word boundaries exactos.
  3. build_video.py por versión        → MP4 preview.
  4. build_xml.py por versión          → XML Premiere + FCPXML DaVinci.

Pensado para el flujo donde Claude Code (u otro LLM externo) escribe highlights.json y
después corrés este script para rebuildear todo sin volver a llamar al LLM.

Usage:
    python pipeline/rebuild_all.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIPELINE = ROOT / "pipeline"


def run(cmd: list[str]) -> bool:
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        print(f"!! exit {r.returncode}")
        return False
    return True


def main():
    highlights = ROOT / "analysis" / "highlights.json"
    if not highlights.exists():
        sys.exit(
            f"No existe {highlights}. Escribí primero el análisis (manual o vía "
            "`python pipeline/analyze.py`) antes de correr rebuild_all."
        )

    # 1. Revalidate (escribe guion_{short,long}.csv)
    if not run([sys.executable, str(PIPELINE / "analyze.py"), "--revalidate-only"]):
        sys.exit("revalidate-only falló")

    # 2-4. Por cada versión: refine → video → xml
    for vname in ("short", "long"):
        csv_raw = ROOT / f"guion_{vname}.csv"
        csv_ref = ROOT / f"guion_{vname}_refined.csv"
        mp4 = ROOT / f"primer_corte_{vname}.mp4"
        xml_prem = ROOT / f"reel_{vname}_premiere.xml"
        xml_fcp = ROOT / f"reel_{vname}.fcpxml"
        if not csv_raw.exists():
            print(f"(skip {vname}: no existe {csv_raw.name})")
            continue
        run([sys.executable, str(PIPELINE / "refine_tcs.py"),
             "--input", str(csv_raw), "--output", str(csv_ref)])
        run([sys.executable, str(PIPELINE / "build_video.py"),
             "--input", str(csv_ref), "--output", str(mp4)])
        run([sys.executable, str(PIPELINE / "build_xml.py"),
             "--input", str(csv_ref), "--format", "both",
             "--output-premiere", str(xml_prem),
             "--output-fcpxml", str(xml_fcp)])

    print("\n✓ rebuild_all listo. Abrí http://127.0.0.1:7860 (tab Guion+Generar) para ver los videos.")


if __name__ == "__main__":
    main()

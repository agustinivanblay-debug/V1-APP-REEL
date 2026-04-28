"""
Cut each row of a guion CSV from its raw video and concat into primer_corte.mp4.

Uses a SINGLE ffmpeg invocation with `trim` + `concat` filter graph so there
are no intermediate files and PTS is reset per clip (avoiding the drift bug
that the concat demuxer has with HEVC sources + B-frames + DJI metadata).

Usage:
    python pipeline/build_video.py [--input guion_grilla_refined.csv] [--output primer_corte.mp4]
"""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


ROOT = Path(__file__).resolve().parent.parent
PROXIES_DIR = ROOT / "proxies"


def parse_tc(tc: str):
    m = re.match(r"\s*(\d+):(\d+(?:\.\d+)?)\s*a\s*(\d+):(\d+(?:\.\d+)?)\s*", tc)
    if not m:
        raise ValueError(f"TC no parseable: {tc!r}")
    m1, s1, m2, s2 = m.groups()
    return int(m1) * 60 + float(s1), int(m2) * 60 + float(s2)


def build_and_run(rows, movs_by_name: dict, output: Path):
    """
    Single-pass ffmpeg: trim each (src, start, end) and concat all into one MP4.
    - Each unique source file becomes one `-i` input.
    - `trim` + `setpts=PTS-STARTPTS` / `atrim` + `asetpts=PTS-STARTPTS` zero each clip's PTS.
    - `scale` + `fps` normalize every clip to the same params (required by concat filter).
    - `aresample=48000,aformat=...` normalizes audio.
    """
    # map crudo stem → ffmpeg input index.
    # PREFERIR proxy 720p si existe — decodifica ~5x más rápido que el 4K HEVC
    # y el preview final igual es para verificación (el edit real usa XML+crudos).
    unique_srcs = []
    src_index_by_stem = {}
    using_proxy_count = 0
    for row in rows:
        crudo = row["CRUDO"].strip()
        if crudo not in src_index_by_stem:
            src_index_by_stem[crudo] = len(unique_srcs)
            proxy = PROXIES_DIR / f"{crudo}_720p.mp4"
            if proxy.exists():
                unique_srcs.append(proxy)
                using_proxy_count += 1
            else:
                src = movs_by_name.get(crudo)
                if not src:
                    raise SystemExit(f"CRUDO no encontrado: {crudo}")
                unique_srcs.append(src)
    if using_proxy_count:
        print(f"  Usando {using_proxy_count}/{len(unique_srcs)} proxies 720p "
              f"(más rápido que decodificar 4K HEVC)")

    # build filter_complex
    OUT_W, OUT_H = 1080, 1920  # portrait 9:16
    # crudos iPhone/DJI son 29.97fps (30000/1001). matcheamos exactamente eso
    # para que video y XML tengan el mismo framerate que los crudos.
    FPS = "30000/1001"
    SAMPLE_RATE = 48000
    filter_parts = []
    concat_inputs = []
    # Padding invisible al usuario: 0.10s antes + 0.20s después para evitar
    # cortar consonantes. El grid muestra los TCs exactos del transcript,
    # este padding se aplica solo al cortar.
    PAD_START = 0.10
    PAD_END = 0.20
    for i, row in enumerate(rows):
        crudo = row["CRUDO"].strip()
        src_i = src_index_by_stem[crudo]
        tc_start, tc_end = parse_tc(row["TC"])
        start = max(0.0, tc_start - PAD_START)
        end = tc_end + PAD_END
        dur = max(0.04, end - start)
        vlabel = f"v{i}"
        alabel = f"a{i}"
        # Video: trim → reset PTS → normalize fps + size (preserve aspect, pad to 1080x1920)
        filter_parts.append(
            f"[{src_i}:v:0]"
            f"trim=start={start:.3f}:duration={dur:.3f},"
            f"setpts=PTS-STARTPTS,"
            f"fps={FPS},"
            f"scale=w={OUT_W}:h={OUT_H}:force_original_aspect_ratio=decrease,"
            f"pad=w={OUT_W}:h={OUT_H}:x=(ow-iw)/2:y=(oh-ih)/2:color=black,"
            f"setsar=1"
            f"[{vlabel}]"
        )
        filter_parts.append(
            f"[{src_i}:a:0]"
            f"atrim=start={start:.3f}:duration={dur:.3f},"
            f"asetpts=PTS-STARTPTS,"
            f"aresample={SAMPLE_RATE},"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo"
            f"[{alabel}]"
        )
        concat_inputs.append(f"[{vlabel}][{alabel}]")

    concat_filter = (
        "".join(concat_inputs) + f"concat=n={len(rows)}:v=1:a=1[vout][aout]"
    )
    filter_complex = ";".join(filter_parts + [concat_filter])

    cmd = ["ffmpeg", "-y"]
    for src in unique_srcs:
        cmd += ["-i", str(src)]
    cmd += [
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "[aout]",
        # ultrafast + crf 23: suficiente para preview, encode ~3x más rápido.
        # El edit real en DaVinci/Premiere usa los crudos 4K originales vía XML.
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-loglevel", "error",
        "-stats",
        str(output),
    ]

    print(f"Building {output.name} from {len(rows)} clips ({len(unique_srcs)} unique sources)...")
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "guion_grilla_refined.csv"))
    ap.add_argument("--output", default=str(ROOT / "primer_corte.mp4"))
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        fallback = ROOT / "guion_grilla.csv"
        if fallback.exists():
            print(f"{inp.name} not found; using {fallback.name}")
            inp = fallback
        else:
            raise SystemExit(f"No CSV found: {args.input}")

    with open(inp, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["CRUDO"].strip()]

    if not rows:
        raise SystemExit("CSV vacío.")

    movs_by_name = {}
    for pat in ("*.mov", "*.MOV", "*.mp4", "*.MP4", "*.m4v", "*.M4V"):
        for p in ROOT.glob(pat):
            if p.stem not in movs_by_name:
                movs_by_name[p.stem] = p

    build_and_run(rows, movs_by_name, Path(args.output))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

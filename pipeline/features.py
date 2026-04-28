"""
Capa B — Features acústicos/estructurales por crudo (sin LLM).

Para cada .mov se computa un JSON con:
  - silences: [(start, end)] — regiones de silencio (ffmpeg silencedetect)
  - loudness: avg dB por segmento (para marcar picos de volumen)
  - segment_features: por cada segmento del transcript, flags derivados:
      pause_before_s, pause_after_s, short_phrase (<8 words), loud, quiet

Output: features/<NAME>.json

Se consume en analyze.py como contexto adicional para el LLM.

Usage:
    python pipeline/features.py [--only APERTURA,NINATO] [--force]
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = ROOT / "transcripts"
FEATURES_DIR = ROOT / "features"

SKIP_PATTERNS = ("CC9A0A9E", "E85008F6")
SHORT_PHRASE_WORDS = 8


def should_skip(p: Path) -> bool:
    return any(pat in p.name for pat in SKIP_PATTERNS)


def detect_silences(mov: Path, noise_db: float = -30, min_dur: float = 0.35) -> list[tuple[float, float]]:
    """Run ffmpeg silencedetect and parse its stderr output."""
    cmd = [
        "ffmpeg", "-i", str(mov),
        "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}",
        "-f", "null", "-",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    output = r.stderr

    starts, ends = [], []
    for line in output.splitlines():
        m = re.search(r"silence_start: ([\d.]+)", line)
        if m:
            starts.append(float(m.group(1)))
        m = re.search(r"silence_end: ([\d.]+)", line)
        if m:
            ends.append(float(m.group(1)))

    silences = list(zip(starts, ends))
    # truncate to matched pairs (ffmpeg can leave a dangling start if audio ends in silence)
    return silences[: min(len(starts), len(ends))]


def detect_volume_stats(mov: Path) -> dict:
    """Use ffmpeg volumedetect to get mean/max volume in dB."""
    cmd = [
        "ffmpeg", "-i", str(mov),
        "-af", "volumedetect",
        "-vn", "-sn", "-dn",
        "-f", "null", "-",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    output = r.stderr
    stats = {}
    for key in ("mean_volume", "max_volume"):
        m = re.search(rf"{key}: ([-\d.]+) dB", output)
        if m:
            stats[key] = float(m.group(1))
    return stats


def silence_around_segment(segment_start: float, segment_end: float, silences: list[tuple[float, float]]) -> tuple[float, float]:
    """Return (pause_before_s, pause_after_s) for a given segment."""
    pause_before = 0.0
    pause_after = 0.0
    for s_start, s_end in silences:
        # silence ending just before segment start
        if s_end <= segment_start and segment_start - s_end < 2.0:
            pause_before = max(pause_before, s_end - s_start)
        # silence starting just after segment end
        if s_start >= segment_end and s_start - segment_end < 2.0:
            pause_after = max(pause_after, s_end - s_start)
    return pause_before, pause_after


def compute_features_for_crudo(mov: Path, transcript: dict) -> dict:
    silences = detect_silences(mov)
    volume = detect_volume_stats(mov)

    segments_out = []
    for seg in transcript.get("segments", []):
        text = seg["text"].strip()
        word_count = len(text.split())
        pause_before, pause_after = silence_around_segment(seg["start"], seg["end"], silences)
        segments_out.append({
            "start": seg["start"],
            "end": seg["end"],
            "text": text,
            "word_count": word_count,
            "is_short_phrase": word_count <= SHORT_PHRASE_WORDS,
            "pause_before_s": round(pause_before, 2),
            "pause_after_s": round(pause_after, 2),
        })

    return {
        "source": mov.name,
        "duration": transcript.get("duration"),
        "silences": [{"start": s, "end": e} for s, e in silences],
        "volume": volume,
        "segments": segments_out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    FEATURES_DIR.mkdir(exist_ok=True)
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    seen = set()
    movs = []
    patterns = ["*.mov", "*.MOV", "*.mp4", "*.MP4", "*.m4v", "*.M4V"]
    collected = []
    for pat in patterns:
        collected.extend(ROOT.glob(pat))
    for m in sorted(collected):
        rp = str(m.resolve()).lower()
        if rp in seen or should_skip(m):
            continue
        seen.add(rp)
        movs.append(m)
    if only:
        movs = [m for m in movs if m.stem in only]

    for i, mov in enumerate(movs, 1):
        transcript_f = TRANSCRIPTS_DIR / f"{mov.stem}.json"
        if not transcript_f.exists():
            print(f"[{i}/{len(movs)}] SKIP {mov.name} — no transcript")
            continue
        out = FEATURES_DIR / f"{mov.stem}.json"
        if out.exists() and not args.force and out.stat().st_mtime > mov.stat().st_mtime:
            print(f"[{i}/{len(movs)}] cached {mov.name}")
            continue
        print(f"[{i}/{len(movs)}] {mov.name}")
        transcript = json.loads(transcript_f.read_text(encoding="utf-8"))
        try:
            data = compute_features_for_crudo(mov, transcript)
            out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"    {len(data['silences'])} silencios, vol mean={data['volume'].get('mean_volume')}dB")
        except Exception as e:
            print(f"    FAILED: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()

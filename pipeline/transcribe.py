"""
Transcribe every .mov raw in the project folder to word-level JSON using
faster-whisper. Outputs one <NAME>.json per source into transcripts/.

Usage:
    python pipeline/transcribe.py [--model small|medium|large-v3] [--language es]
    python pipeline/transcribe.py --only APERTURA,NINATO   # re-run specific raws

The JSON schema is:
    {
      "source": "APERTURA.mov",
      "duration": 48.5167,
      "language": "es",
      "model": "small",
      "words": [
        {"start": 0.12, "end": 0.34, "word": "Hola"},
        ...
      ],
      "segments": [
        {"start": 0.0, "end": 3.5, "text": "..."},
        ...
      ]
    }

Only regenerates a JSON if the .mov is newer than the existing JSON
(or if --force is passed).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from faster_whisper import WhisperModel


ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = ROOT / "transcripts"

# UUID references we explicitly do not want transcribed
SKIP_PATTERNS = ("CC9A0A9E", "E85008F6")


def extract_audio(mov: Path) -> Path:
    """Extract 16kHz mono WAV to a temp file so whisper decodes fast."""
    fd, tmp_str = tempfile.mkstemp(suffix=".wav", prefix="whisper_")
    os.close(fd)  # windows needs the fd closed before ffmpeg can write
    tmp = Path(tmp_str)
    cmd = [
        "ffmpeg", "-y", "-i", str(mov),
        "-ac", "1", "-ar", "16000",
        "-map", "0:a:0",
        "-vn",
        "-loglevel", "error",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    return tmp


def should_skip(mov: Path) -> bool:
    return any(p in mov.name for p in SKIP_PATTERNS)


def needs_rerun(mov: Path, json_out: Path, force: bool) -> bool:
    if force or not json_out.exists():
        return True
    return mov.stat().st_mtime > json_out.stat().st_mtime


def transcribe_one(model: WhisperModel, mov: Path, language: str, model_name: str) -> dict:
    audio = extract_audio(mov)
    try:
        segments_iter, info = model.transcribe(
            str(audio),
            language=language,
            word_timestamps=True,
            vad_filter=True,
        )
        words, segments = [], []
        for seg in segments_iter:
            segments.append({"start": seg.start, "end": seg.end, "text": seg.text.strip()})
            if seg.words:
                for w in seg.words:
                    words.append({"start": w.start, "end": w.end, "word": w.word.strip()})
        return {
            "source": mov.name,
            "duration": info.duration,
            "language": info.language,
            "model": model_name,
            "segments": segments,
            "words": words,
        }
    finally:
        audio.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small", help="whisper model size (tiny/base/small/medium/large-v3)")
    ap.add_argument("--language", default="es")
    ap.add_argument("--only", default="", help="comma-separated crudo names to re-run (without .mov)")
    ap.add_argument("--force", action="store_true", help="rebuild even if JSON is newer than .mov")
    ap.add_argument("--compute-type", default="int8", help="int8|float16|float32")
    ap.add_argument("--device", default="cpu", help="cpu|cuda|auto")
    args = ap.parse_args()

    TRANSCRIPTS_DIR.mkdir(exist_ok=True)
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    # dedupe by resolved path (Windows is case-insensitive)
    seen_paths = set()
    movs = []
    patterns = ["*.mov", "*.MOV", "*.mp4", "*.MP4", "*.m4v", "*.M4V"]
    collected = []
    for pat in patterns:
        collected.extend(ROOT.glob(pat))
    for m in sorted(collected):
        rp = str(m.resolve()).lower()
        if rp in seen_paths:
            continue
        seen_paths.add(rp)
        movs.append(m)
    movs = [m for m in movs if not should_skip(m)]
    if only:
        movs = [m for m in movs if m.stem in only]
    if not movs:
        print("No .mov sources found to transcribe.")
        return

    todo = [m for m in movs if needs_rerun(m, TRANSCRIPTS_DIR / f"{m.stem}.json", args.force)]
    if not todo:
        print("All transcripts up to date. Use --force to rebuild.")
        return

    print(f"Loading whisper model {args.model!r} on {args.device} ({args.compute_type})...")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    for i, mov in enumerate(todo, 1):
        out = TRANSCRIPTS_DIR / f"{mov.stem}.json"
        print(f"[{i}/{len(todo)}] {mov.name} -> {out.name}")
        try:
            data = transcribe_one(model, mov, args.language, args.model)
            out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"    {len(data['words'])} words, duration {data['duration']:.1f}s")
        except Exception as e:
            print(f"    FAILED: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()

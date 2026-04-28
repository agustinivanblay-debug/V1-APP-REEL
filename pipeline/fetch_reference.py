"""
Descarga un reel de Instagram/TikTok/YouTube Shorts, extrae audio,
transcribe con Whisper y guarda el resultado en references/ como JSON.

El JSON queda:
  {
    "name": "...",
    "source_url": "...",
    "source_platform": "instagram|tiktok|youtube",
    "duration": 42.1,
    "picked_phrases": ["frase 1", "frase 2", ...]  # segmentos del transcript
  }

Usage (CLI):
    python pipeline/fetch_reference.py --url "https://www.instagram.com/reel/..." --name "mi_reel"

El módulo expone `fetch_reference(url, name, model)` para usar desde la UI.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import yt_dlp
from faster_whisper import WhisperModel


ROOT = Path(__file__).resolve().parent.parent
REFERENCES_DIR = ROOT / "references"


def slugify(s: str) -> str:
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE).strip().lower()
    return re.sub(r"[-\s]+", "_", s)[:80] or "reference"


def detect_platform(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if "instagram" in host:
        return "instagram"
    if "tiktok" in host:
        return "tiktok"
    if "youtube" in host or "youtu.be" in host:
        return "youtube"
    return host or "unknown"


def download_audio(url: str, tmpdir: Path) -> tuple[Path, dict]:
    opts = {
        "outtmpl": str(tmpdir / "%(id)s.%(ext)s"),
        "format": "bestaudio/best",
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "0",
        }],
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    # yt-dlp renames to .wav after postprocessing
    wavs = list(tmpdir.glob("*.wav"))
    if not wavs:
        raise RuntimeError(f"No se pudo extraer audio de {url}")
    return wavs[0], info


def transcribe_audio(wav: Path, model_name: str = "small", language: str | None = "es") -> list[dict]:
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(wav), language=language, vad_filter=True)
    return [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]


def fetch_reference(
    url: str,
    name: str | None = None,
    model: str = "small",
    refs_dir: Path = REFERENCES_DIR,
) -> dict:
    refs_dir.mkdir(exist_ok=True)
    platform = detect_platform(url)
    tmp = Path(tempfile.mkdtemp(prefix="ref_"))
    try:
        wav, info = download_audio(url, tmp)
        title = info.get("title") or info.get("id") or "reel"
        name = name or title
        segments = transcribe_audio(wav, model_name=model)
        data = {
            "name": name,
            "source_url": url,
            "source_platform": platform,
            "source_title": title,
            "source_duration": info.get("duration"),
            "picked_phrases": [s["text"] for s in segments if s["text"]],
            "segments": segments,
        }
        out = refs_dir / f"{slugify(name)}.json"
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return data
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--model", default="small")
    args = ap.parse_args()

    data = fetch_reference(args.url, name=args.name, model=args.model)
    print(f"Guardado: {len(data['picked_phrases'])} frases de {data['source_platform']} "
          f"({data.get('source_duration', '?')}s)")
    for p in data["picked_phrases"][:5]:
        print(f"  · {p}")


if __name__ == "__main__":
    main()

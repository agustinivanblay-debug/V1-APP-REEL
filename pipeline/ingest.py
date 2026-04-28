"""
Ingesta de crudos: mueve/copia archivos a la raíz del proyecto
y opcionalmente genera proxies 720p H.264 para preview rápido.

Usage:
    python pipeline/ingest.py --src "C:\\path\\to\\new_clips" [--proxy] [--move|--copy]
    python pipeline/ingest.py --list             # listar crudos actuales
    python pipeline/ingest.py --make-proxies     # generar proxies para los .mov existentes
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

# ensure unicode stdout on windows terminals (cp1252 default)
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


ROOT = Path(__file__).resolve().parent.parent
PROXIES_DIR = ROOT / "proxies"

SKIP_PATTERNS = ("CC9A0A9E", "E85008F6")
VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".MOV", ".MP4"}


def should_skip(p: Path) -> bool:
    return any(pat in p.name for pat in SKIP_PATTERNS)


def list_crudos() -> list[Path]:
    seen = set()
    out = []
    for f in sorted(ROOT.iterdir()):
        if f.suffix in VIDEO_EXTS and not should_skip(f):
            key = str(f.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(f)
    return out


def make_proxy(src: Path, out: Path):
    """Generate a 720p H.264 proxy of a raw .mov."""
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-map", "0:v:0", "-map", "0:a:0",
        "-vf", "scale=-2:720",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-loglevel", "error",
        str(out),
    ]
    subprocess.run(cmd, check=True)


def cmd_list():
    for p in list_crudos():
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  {p.name:<30}  {size_mb:7.1f} MB")


def cmd_ingest(src_dir: Path, mode: str, proxy: bool):
    if not src_dir.exists():
        raise SystemExit(f"Carpeta fuente no existe: {src_dir}")
    movs = [f for f in src_dir.iterdir() if f.suffix in VIDEO_EXTS and not should_skip(f)]
    if not movs:
        print(f"No hay videos en {src_dir}")
        return
    for f in movs:
        dest = ROOT / f.name
        if dest.exists():
            print(f"  skip (ya existe): {f.name}")
            continue
        if mode == "move":
            shutil.move(str(f), dest)
            print(f"  moved: {f.name}")
        else:
            shutil.copy2(str(f), dest)
            print(f"  copied: {f.name}")
    if proxy:
        cmd_make_proxies()


def cmd_make_proxies():
    PROXIES_DIR.mkdir(exist_ok=True)
    for src in list_crudos():
        out = PROXIES_DIR / f"{src.stem}_720p.mp4"
        if out.exists() and out.stat().st_mtime > src.stat().st_mtime:
            print(f"  cached: {out.name}")
            continue
        print(f"  proxy: {src.name} → {out.name}")
        try:
            make_proxy(src, out)
        except subprocess.CalledProcessError as e:
            print(f"    FAILED: {e}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="carpeta con crudos a importar")
    ap.add_argument("--copy", action="store_true", help="copiar en vez de mover (default: copy)")
    ap.add_argument("--move", action="store_true", help="mover los crudos a la carpeta del proyecto")
    ap.add_argument("--proxy", action="store_true", help="generar proxies 720p después de importar")
    ap.add_argument("--list", action="store_true", help="listar crudos actuales")
    ap.add_argument("--make-proxies", action="store_true", help="solo generar proxies de los crudos actuales")
    args = ap.parse_args()

    if args.list:
        cmd_list()
        return
    if args.make_proxies:
        cmd_make_proxies()
        return
    if args.src:
        mode = "move" if args.move else "copy"
        cmd_ingest(Path(args.src), mode=mode, proxy=args.proxy)
        return
    ap.print_help()


if __name__ == "__main__":
    main()

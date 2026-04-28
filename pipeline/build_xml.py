"""
Read a guion CSV and generate timeline XMLs referencing the raw .mov files
with in/out timecodes (non-destructive edit).

Formats supported:
- premiere (FCP7 XMEML v5)         — Premiere Pro imports natively
- fcpxml   (FCPXML 1.8)            — DaVinci Resolve / Final Cut native

Usage:
    python pipeline/build_xml.py [--input guion_grilla_refined.csv] \\
        [--format premiere|fcpxml|both] \\
        [--output-premiere reel_premiere.xml] [--output-fcpxml reel_davinci.fcpxml]

Expected CSV columns: #,CRUDO,TC,FRASE,COMENTARIOS
"""

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent.parent
# crudos iPhone/DJI son 29.97fps = 30000/1001. representamos así:
# - FCP7 XML: timebase=30, ntsc=TRUE (Premiere lo interpreta como 29.97)
# - FCPXML 1.8: frameDuration=1001/30000s, TCs expresados en unidades de 30000
FPS_INT = 30      # frames/s nominal, usado para in/out (con ntsc=TRUE)
FPS_NUM = 30000   # numerador del framerate exacto
FPS_DEN = 1001    # denominador del framerate exacto
NTSC_RATE = FPS_NUM / FPS_DEN  # 29.97002997...
WIDTH = 3840
HEIGHT = 2160
# Padding silencioso (invisible en la grilla). Mismo que build_video.
PAD_START = 0.10
PAD_END = 0.20


def pad_tc(start_s: float, end_s: float, duration_s: float | None = None):
    """Aplica padding invisible y clampea. duration_s opcional para clampear el end."""
    s = max(0.0, start_s - PAD_START)
    e = end_s + PAD_END
    if duration_s is not None:
        e = min(e, duration_s)
    return s, e


def parse_tc(tc: str):
    m = re.match(r"\s*(\d+):(\d+(?:\.\d+)?)\s*a\s*(\d+):(\d+(?:\.\d+)?)\s*", tc)
    if not m:
        raise ValueError(f"TC no parseable: {tc!r}")
    m1, s1, m2, s2 = m.groups()
    return int(m1) * 60 + float(s1), int(m2) * 60 + float(s2)


def probe_duration(mov: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(mov)
    ], text=True).strip()
    return float(out)


def file_url(p: Path) -> str:
    # use file://localhost/<absolute-path-with-forward-slashes-and-percent-encoded>
    posix = p.resolve().as_posix()
    # on windows this looks like "C:/Users/.../APERTURA.mov"
    encoded = quote(posix, safe="/:")
    return f"file://localhost/{encoded}"


def build_xml(rows, movs_by_name: dict[str, Path], durations_frames: dict[str, int], durations_seconds: dict[str, float], project_name: str = "Reel Calle") -> str:
    # compute timeline positions
    clips = []
    timeline = 0
    for i, row in enumerate(rows, 1):
        crudo = row["CRUDO"].strip()
        mov = movs_by_name.get(crudo)
        if not mov:
            raise SystemExit(f"CRUDO no encontrado en carpeta: {crudo}.mov")
        start_s, end_s = parse_tc(row["TC"])
        start_s, end_s = pad_tc(start_s, end_s, durations_seconds.get(crudo))
        # "frames" aquí son en la escala 29.97 (NTSC). Premiere con
        # ntsc=TRUE + timebase=30 interpreta cada frame como 1001/30000s.
        in_f = round(start_s * NTSC_RATE)
        out_f = round(end_s * NTSC_RATE)
        dur = max(1, out_f - in_f)
        tl_start = timeline
        tl_end = timeline + dur
        timeline = tl_end
        # El nombre del clipitem es exactamente el nombre del archivo crudo —
        # así el editor ve en el timeline el archivo de origen sin anotaciones.
        name = mov.name
        clips.append({
            "idx": i,
            "crudo": crudo,
            "name": name,
            "in_f": in_f,
            "out_f": out_f,
            "dur": dur,
            "tl_start": tl_start,
            "tl_end": tl_end,
        })

    seq_duration = timeline

    # unique crudos in order of first appearance → first asset defines the file
    seen = {}
    first_clip_for = {}
    for c in clips:
        if c["crudo"] not in seen:
            seen[c["crudo"]] = movs_by_name[c["crudo"]]
            first_clip_for[c["crudo"]] = c["idx"]

    def file_block(crudo: str, first: bool) -> str:
        fid = f"file-{crudo}"
        if not first:
            return f'<file id="{fid}"/>'
        mov = seen[crudo]
        dur = durations_frames[crudo]
        url = file_url(mov)
        return (
            f'<file id="{fid}">'
            f'<name>{mov.name}</name>'
            f'<pathurl>{url}</pathurl>'
            f'<rate><timebase>{FPS_INT}</timebase><ntsc>TRUE</ntsc></rate>'
            f'<duration>{dur}</duration>'
            f'<media>'
            f'<video><samplecharacteristics><width>{WIDTH}</width><height>{HEIGHT}</height></samplecharacteristics></video>'
            f'<audio><channelcount>2</channelcount></audio>'
            f'</media>'
            f'</file>'
        )

    def clipitem(c, kind: str) -> str:
        cid = f"{'v' if kind == 'video' else 'a'}-clip-{c['idx']}"
        is_first_for_file = first_clip_for[c["crudo"]] == c["idx"] and kind == "video"
        fb = file_block(c["crudo"], first=is_first_for_file)
        dur = durations_frames[c["crudo"]]
        sourcetrack = "<sourcetrack><mediatype>audio</mediatype><trackindex>1</trackindex></sourcetrack>" if kind == "audio" else ""
        links = (
            f'<link><linkclipref>v-clip-{c["idx"]}</linkclipref><mediatype>video</mediatype><trackindex>1</trackindex><clipindex>{c["idx"]}</clipindex></link>'
            f'<link><linkclipref>a-clip-{c["idx"]}</linkclipref><mediatype>audio</mediatype><trackindex>1</trackindex><clipindex>{c["idx"]}</clipindex></link>'
        )
        return (
            f'<clipitem id="{cid}">'
            f'<name>{c["name"]}</name>'
            f'<duration>{dur}</duration>'
            f'<rate><timebase>{FPS_INT}</timebase><ntsc>TRUE</ntsc></rate>'
            f'<start>{c["tl_start"]}</start><end>{c["tl_end"]}</end>'
            f'<in>{c["in_f"]}</in><out>{c["out_f"]}</out>'
            f'{fb}'
            f'{sourcetrack}'
            f'{links}'
            f'</clipitem>'
        )

    # Slug del project_name para el uuid (lowercase, alfanum + guión)
    import re as _re
    project_slug = _re.sub(r"[^a-z0-9]+", "-", project_name.lower()).strip("-") or "reel"

    # For audio, we always reference existing files (so first=False)
    video_clips_xml = "\n".join(clipitem(c, "video") for c in clips)
    # For audio track, override first_clip_for so file defs don't repeat
    audio_first = {k: -1 for k in first_clip_for}
    original_first = first_clip_for.copy()
    first_clip_for.clear()
    first_clip_for.update(audio_first)
    audio_clips_xml = "\n".join(clipitem(c, "audio") for c in clips)
    first_clip_for.clear()
    first_clip_for.update(original_first)

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE xmeml>
<xmeml version="5">
  <sequence id="seq-1">
    <uuid>{project_slug}-auto</uuid>
    <name>{project_name}</name>
    <duration>{seq_duration}</duration>
    <rate><timebase>{FPS_INT}</timebase><ntsc>TRUE</ntsc></rate>
    <timecode>
      <rate><timebase>{FPS_INT}</timebase><ntsc>TRUE</ntsc></rate>
      <string>00:00:00:00</string><frame>0</frame><displayformat>NDF</displayformat>
    </timecode>
    <in>-1</in><out>-1</out>
    <media>
      <video>
        <format>
          <samplecharacteristics>
            <width>{WIDTH}</width><height>{HEIGHT}</height>
            <pixelaspectratio>square</pixelaspectratio>
            <rate><timebase>{FPS_INT}</timebase><ntsc>TRUE</ntsc></rate>
            <fielddominance>none</fielddominance>
            <colordepth>24</colordepth>
          </samplecharacteristics>
        </format>
        <track>
{video_clips_xml}
        </track>
      </video>
      <audio>
        <format><samplecharacteristics><depth>16</depth><samplerate>48000</samplerate></samplecharacteristics></format>
        <outputs>
          <group>
            <index>1</index><numchannels>2</numchannels><downmix>0</downmix>
            <channel><index>1</index></channel>
            <channel><index>2</index></channel>
          </group>
        </outputs>
        <track>
{audio_clips_xml}
        </track>
      </audio>
    </media>
  </sequence>
</xmeml>
"""


def build_fcpxml(rows, movs_by_name: dict[str, Path], durations_seconds: dict[str, float], project_name: str = "Reel Calle") -> str:
    # (applies PAD_START/PAD_END silently, clamping end to source duration)
    """Emit FCPXML 1.8 — native format for DaVinci Resolve and Final Cut Pro."""
    # asset entries: one per unique crudo, in order of first appearance
    unique_crudos = []
    seen = set()
    for r in rows:
        c = r["CRUDO"].strip()
        if c not in seen:
            seen.add(c)
            unique_crudos.append(c)

    # FCPXML 1.8 con framerate exacto 30000/1001 (29.97 NTSC).
    # frameDuration = 1001/30000s. TCs expresados como N*1001/30000s.
    asset_lines = [
        f'        <format id="r1" name="FFVideoFormat{WIDTH}x{HEIGHT}p2997" '
        f'frameDuration="{FPS_DEN}/{FPS_NUM}s" width="{WIDTH}" height="{HEIGHT}"/>'
    ]
    asset_id_by_crudo = {}
    for i, crudo in enumerate(unique_crudos, 1):
        aid = f"a{i}"
        asset_id_by_crudo[crudo] = aid
        mov = movs_by_name[crudo]
        url = file_url(mov)
        # frame-align the duration: frames en escala 29.97
        total_frames = round(durations_seconds[crudo] * NTSC_RATE)
        asset_lines.append(
            f'        <asset id="{aid}" name="{crudo}" src="{url}" '
            f'start="0s" duration="{total_frames * FPS_DEN}/{FPS_NUM}s" '
            f'format="r1" hasVideo="1" hasAudio="1"/>'
        )
    resources_xml = "\n".join(asset_lines)

    # spine clips: each row → <asset-clip>. TCs en N*1001/30000s.
    timeline_f = 0
    spine_lines = []
    for i, row in enumerate(rows, 1):
        crudo = row["CRUDO"].strip()
        start_s, end_s = parse_tc(row["TC"])
        start_s, end_s = pad_tc(start_s, end_s, durations_seconds.get(crudo))
        in_f = round(start_s * NTSC_RATE)
        out_f = round(end_s * NTSC_RATE)
        dur_f = max(1, out_f - in_f)
        # El nombre del clipitem = nombre exacto del archivo crudo.
        name = movs_by_name[crudo].name
        name = name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        aid = asset_id_by_crudo[crudo]
        spine_lines.append(
            f'                        <asset-clip ref="{aid}" name="{name}" '
            f'offset="{timeline_f * FPS_DEN}/{FPS_NUM}s" '
            f'start="{in_f * FPS_DEN}/{FPS_NUM}s" '
            f'duration="{dur_f * FPS_DEN}/{FPS_NUM}s"/>'
        )
        timeline_f += dur_f

    spine_xml = "\n".join(spine_lines)
    sequence_duration_xml = f"{timeline_f * FPS_DEN}/{FPS_NUM}s"

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.8">
    <resources>
{resources_xml}
    </resources>

    <library>
        <event name="{project_name}">
            <project name="{project_name}">
                <sequence format="r1" tcStart="0s" tcFormat="NDF" duration="{sequence_duration_xml}">
                    <spine>
{spine_xml}
                    </spine>
                </sequence>
            </project>
        </event>
    </library>
</fcpxml>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "guion_grilla_refined.csv"))
    ap.add_argument("--format", choices=["premiere", "fcpxml", "both"], default="both")
    ap.add_argument("--output-premiere", default=str(ROOT / "reel_jovenes_noticias_premiere.xml"))
    ap.add_argument("--output-fcpxml", default=str(ROOT / "reel_jovenes_noticias.fcpxml"))
    ap.add_argument("--project-name", default="Reel Calle",
                    help="Nombre del proyecto/secuencia en los XML (lo ve Premiere/DaVinci al importar)")
    # legacy flag compatibility
    ap.add_argument("--output", default=None, help="(legacy) alias for --output-premiere")
    args = ap.parse_args()

    if args.output:
        args.output_premiere = args.output

    inp = Path(args.input)
    if not inp.exists():
        fallback = ROOT / "guion_grilla.csv"
        if fallback.exists():
            print(f"{inp.name} not found; falling back to {fallback.name}")
            inp = fallback
        else:
            raise SystemExit(f"No CSV found: {args.input}")

    with open(inp, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["CRUDO"].strip()]

    movs_by_name = {}
    for pat in ("*.mov", "*.MOV", "*.mp4", "*.MP4", "*.m4v", "*.M4V"):
        for p in ROOT.glob(pat):
            if p.stem not in movs_by_name:
                movs_by_name[p.stem] = p
    missing = {r["CRUDO"].strip() for r in rows} - set(movs_by_name)
    if missing:
        raise SystemExit(f"Faltan .mov para: {missing}")

    durations_seconds = {name: probe_duration(p) for name, p in movs_by_name.items()}
    durations_frames = {name: round(d * NTSC_RATE) for name, d in durations_seconds.items()}

    if args.format in ("premiere", "both"):
        xml = build_xml(rows, movs_by_name, durations_frames, durations_seconds, project_name=args.project_name)
        Path(args.output_premiere).write_text(xml, encoding="utf-8")
        print(f"Wrote {args.output_premiere} — {len(rows)} clips (FCP7/Premiere)")
    if args.format in ("fcpxml", "both"):
        fx = build_fcpxml(rows, movs_by_name, durations_seconds, project_name=args.project_name)
        Path(args.output_fcpxml).write_text(fx, encoding="utf-8")
        print(f"Wrote {args.output_fcpxml} — {len(rows)} clips (FCPXML 1.8 / DaVinci)")


if __name__ == "__main__":
    main()

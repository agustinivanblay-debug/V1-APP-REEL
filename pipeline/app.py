"""
Gradio UI del pipeline de reels.

Run:
    python pipeline/app.py    → http://127.0.0.1:7860

Tabs:
- 📁 Crudos          drop/listar crudos + proxies + transcribir + features
- 🎯 Preset          editor JSON del preset CALLE
- 🎞️ Referencias     subir reels previos (few-shot)
- 🤖 Analizar        Claude genera short + long, preview lado a lado
- ✍️ Guion           grilla editable + regenerar XML+MP4
- 📼 Transcripción   visor de transcripts
- ⚙️ Configuración   ANTHROPIC_API_KEY, modelo Whisper
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gradio as gr
import pandas as pd
from dotenv import load_dotenv, set_key


ROOT = Path(__file__).resolve().parent.parent
PIPELINE = ROOT / "pipeline"
PRESETS_DIR = PIPELINE / "presets"
TRANSCRIPTS_DIR = ROOT / "transcripts"
FEATURES_DIR = ROOT / "features"
REFERENCES_DIR = ROOT / "references"
ANALYSIS_DIR = ROOT / "analysis"
PROXIES_DIR = ROOT / "proxies"

CSV_MAIN = ROOT / "guion_grilla.csv"
CSV_REFINED = ROOT / "guion_grilla_refined.csv"
CSV_SHORT = ROOT / "guion_short.csv"
CSV_LONG = ROOT / "guion_long.csv"

LAST_QUESTIONS_FILE = ROOT / "analysis" / "last_questions.json"

XML_PREMIERE = ROOT / "reel_jovenes_noticias_premiere.xml"
XML_FCPXML = ROOT / "reel_jovenes_noticias.fcpxml"

MP4_MAIN = ROOT / "primer_corte.mp4"
MP4_SHORT = ROOT / "primer_corte_short.mp4"
MP4_LONG = ROOT / "primer_corte_long.mp4"

CSV_SHORT_REFINED = ROOT / "guion_short_refined.csv"
CSV_LONG_REFINED = ROOT / "guion_long_refined.csv"
XML_SHORT_PREMIERE = ROOT / "reel_short_premiere.xml"
XML_SHORT_FCPXML = ROOT / "reel_short.fcpxml"
XML_LONG_PREMIERE = ROOT / "reel_long_premiere.xml"
XML_LONG_FCPXML = ROOT / "reel_long.fcpxml"

ENV_FILE = ROOT / ".env"
SKIP_PATTERNS = ("CC9A0A9E", "E85008F6")

load_dotenv(ENV_FILE)


# ============================================================
# Helpers
# ============================================================

def run_step(cmd, log: list[str]) -> bool:
    log.append(f"\n$ {' '.join(str(c) for c in cmd)}")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run(
        cmd, capture_output=True, text=True,
        env=env, encoding="utf-8", errors="replace",
    )
    if r.stdout:
        log.append(r.stdout.strip())
    if r.stderr:
        log.append(r.stderr.strip())
    if r.returncode != 0:
        log.append(f"!! exit {r.returncode}")
        return False
    return True


def list_crudos() -> list[Path]:
    out, seen = [], set()
    for f in sorted(ROOT.iterdir()):
        if f.suffix.lower() in (".mov", ".mp4", ".m4v") and not any(p in f.name for p in SKIP_PATTERNS):
            key = str(f.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(f)
    return out


def crudos_status_line() -> str:
    """Una línea: si está todo OK, '✓ N/N crudos transcriptos'. Si falta algo,
    '⚠ N/M · Faltan: X, Y'. Silencioso sobre proxy/features (corren auto)."""
    crudos = list_crudos()
    if not crudos:
        return "_No hay crudos todavía. Arrastrá videos arriba._"
    n = len(crudos)
    missing = [f.name for f in crudos if not (TRANSCRIPTS_DIR / f"{f.stem}.json").exists()]
    if not missing:
        return f"✓ **{n}/{n}** crudos transcriptos"
    done = n - len(missing)
    missing_short = ", ".join(missing[:3])
    if len(missing) > 3:
        missing_short += f" (+{len(missing)-3} más)"
    return f"⚠ **{done}/{n}** crudos transcriptos · Faltan: {missing_short}"


def _highlight_pool_tcs() -> dict[str, list[tuple[float, float]]]:
    """Lee analysis/highlights.json (si existe) y devuelve por crudo una lista
    de (start, end) que el LLM marcó como relevantes. Se usa para resaltar
    esas frases en el doc de transcripción."""
    out: dict[str, list[tuple[float, float]]] = {}
    hj = ANALYSIS_DIR / "highlights.json"
    if not hj.exists():
        return out
    try:
        data = json.loads(hj.read_text(encoding="utf-8"))
    except Exception:
        return out
    for h in data.get("highlights", []):
        crudo = h.get("crudo", "").strip()
        for ext in (".mov", ".MOV", ".mp4", ".MP4", ".m4v", ".M4V"):
            if crudo.endswith(ext):
                crudo = crudo[: -len(ext)]
                break
        try:
            s, e = float(h["start"]), float(h["end"])
        except Exception:
            continue
        out.setdefault(crudo, []).append((s, e))
    return out


def _fmt_tc_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:05.2f}"


def build_transcript_doc() -> str:
    """HTML doc con los transcripts de todos los crudos.
    - Amarillo: preguntas del entrevistador (heurística: termina en '?' o empieza con '¿').
    - Verde: frases que el LLM marcó como highlight (del pool completo, estén o no en el video final).
    """
    if not TRANSCRIPTS_DIR.exists() or not any(TRANSCRIPTS_DIR.glob("*.json")):
        return "<em>Sin transcripts aún. Apretá Transcribir arriba.</em>"
    pool = _highlight_pool_tcs()
    parts = [
        '<div style="font-family:system-ui,sans-serif;max-height:520px;overflow-y:auto;'
        'padding:12px;background:#fafafa;border-radius:8px;border:1px solid #e5e5e5;color:#222;">',
        '<p style="margin:0 0 12px 0;color:#555;font-size:13px;">'
        '<span style="background:#fff59d;color:#222;padding:2px 6px;border-radius:3px;">Amarillo</span> = '
        'pregunta del entrevistador · '
        '<span style="background:#c8e6c9;color:#222;padding:2px 6px;border-radius:3px;">Verde</span> = '
        'frase marcada como relevante por el LLM (aunque no esté en el video final)'
        '</p>',
    ]
    for j in sorted(TRANSCRIPTS_DIR.glob("*.json")):
        try:
            data = json.loads(j.read_text(encoding="utf-8"))
        except Exception:
            continue
        stem = j.stem
        parts.append(f'<h4 style="margin:16px 0 6px 0;color:#222;">📹 {stem}</h4>')
        hl_tcs = pool.get(stem, [])
        for seg in data.get("segments", []):
            text = seg.get("text", "").strip()
            if not text:
                continue
            s, e = seg.get("start", 0), seg.get("end", 0)
            tc = f"{_fmt_tc_mmss(s)} → {_fmt_tc_mmss(e)}"
            is_question = text.endswith("?") or text.startswith("¿") or text.startswith("¿")
            is_highlight = any(hs <= s and he >= e - 0.5 or abs(hs - s) < 0.5 for hs, he in hl_tcs)
            style = ""
            if is_question:
                style = "background:#fff59d;"
            elif is_highlight:
                style = "background:#c8e6c9;"
            parts.append(
                f'<div style="margin:2px 0;padding:3px 8px;{style}border-radius:3px;font-size:13px;color:#222;">'
                f'<code style="color:#666;font-size:11px;">{tc}</code> &nbsp; {text}'
                f'</div>'
            )
    parts.append("</div>")
    return "".join(parts)


CRUDOS_DF_COLUMNS = ["#", "Crudo", "Duración", "Palabras", "Estado", "🗑"]


def crudos_status_df() -> pd.DataFrame:
    """Grilla visible en el tab Transcribir. Click en la celda '🗑' dispara borrado
    en cascada del crudo correspondiente (archivo + transcript + features + proxy + refs
    en análisis vigente)."""
    rows = []
    for i, f in enumerate(list_crudos(), start=1):
        t_path = TRANSCRIPTS_DIR / f"{f.stem}.json"
        has_transcript = t_path.exists()
        dur_str = "—"
        words_str = "—"
        if has_transcript:
            try:
                data = json.loads(t_path.read_text(encoding="utf-8"))
                dur = float(data.get("duration", 0))
                mm, ss = int(dur // 60), int(dur % 60)
                dur_str = f"{mm}:{ss:02d}"
                words_str = str(len(data.get("words", [])))
            except Exception:
                pass
        has_proxy = (PROXIES_DIR / f"{f.stem}_720p.mp4").exists()
        estado_parts = ["✓ transcripto" if has_transcript else "⚠ falta"]
        if has_proxy:
            estado_parts.append("proxy")
        rows.append({
            "#": str(i),
            "Crudo": f.name,
            "Duración": dur_str,
            "Palabras": words_str,
            "Estado": " · ".join(estado_parts),
            "🗑": "🗑",
        })
    if not rows:
        return pd.DataFrame(columns=CRUDOS_DF_COLUMNS)
    return pd.DataFrame(rows)


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["#", "CRUDO", "TC", "FRASE", "COMENTARIOS"])
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def save_csv(df: pd.DataFrame, path: Path) -> int:
    df = df.copy()
    df = df[df["CRUDO"].astype(str).str.strip() != ""]
    df.to_csv(path, index=False)
    return len(df)


def fresh_video_path(stable_path: Path) -> str | None:
    """Return a timestamp-suffixed COPY of `stable_path` so Gradio/browser
    don't serve a cached copy of the previous MP4 (same URL = cached bytes).
    Cleans up older copies of the same stem."""
    import shutil
    if not stable_path.exists():
        return None
    # clean old copies
    for old in stable_path.parent.glob(f"{stable_path.stem}_v*{stable_path.suffix}"):
        try:
            old.unlink()
        except Exception:
            pass
    stamp = int(stable_path.stat().st_mtime)
    fresh = stable_path.with_name(f"{stable_path.stem}_v{stamp}{stable_path.suffix}")
    try:
        shutil.copy2(stable_path, fresh)
    except Exception:
        return str(stable_path)
    return str(fresh)


# ============================================================
# Panel del leitmotiv detectado
# ============================================================

TYPOLOGY_EMOJI = {
    # nuevos subtypes del schema nuevo (gold_subtype)
    "humor": "😅",
    "contrast": "⚡",
    "surprise": "❓",
    "quote": "💎",
    "reflexive": "🎯",
    "ironic": "🌀",
    # legacy (compat con highlights.json viejos)
    "humor_involuntario": "😅",
    "contraste_extremo": "⚡",
    "respuesta_inesperada": "❓",
    "joya_quotable": "💎",
    "cierre_reflexivo": "🎯",
}

TYPOLOGY_EMOJI_CLIP = {
    # tipologías de C4-curado (por clip completo del reel)
    "hook": "🎬",
    "opening_affirm": "✅",
    "gold": "💎",
    "contrast_pair": "⚡",
    "pacing_filler": "·",
    "breath_beat": "🌿",
    "close": "🎯",
}


def build_leitmotiv_panel() -> str:
    """Renderiza el razonamiento editorial del último análisis.
    Surface: leitmotiv, por qué el hook, orden, clips de oro, crudo de apertura y descartados.
    Se lee de analysis/highlights.json."""
    hj = ANALYSIS_DIR / "highlights.json"
    if not hj.exists():
        return (
            "### 🧠 Leitmotiv\n\n"
            "_Apretá **🤖 Analizar** para que el LLM identifique el tema central, "
            "elija el mejor hook y arme el arco del reel._"
        )
    try:
        d = json.loads(hj.read_text(encoding="utf-8"))
    except Exception:
        return "### 🧠 Leitmotiv\n\n_Error leyendo highlights.json._"

    leitmotiv = (d.get("leitmotiv") or "").strip()
    hook_rationale = (d.get("hook_rationale") or "").strip()
    order_rationale = (d.get("order_rationale") or "").strip()
    analysis = (d.get("analysis") or "").strip()
    gold_clips = d.get("gold_clips") or []
    discarded_crudos = d.get("discarded_crudos") or []
    context_crudo = d.get("context_crudo")
    highlights = d.get("highlights") or []
    by_id = {h.get("id"): h for h in highlights}

    # Fallback: análisis viejo sin los campos principales
    if not leitmotiv and not hook_rationale and not gold_clips:
        return (
            "### 🧠 Leitmotiv\n\n"
            f"_{analysis or 'Análisis disponible, pero sin campo leitmotiv — análisis viejo.'}_ "
            "Volvé a apretar Analizar para un razonamiento completo."
        )

    parts = ["### 🧠 Leitmotiv"]
    if leitmotiv:
        parts.append(f"**Tema central:** {leitmotiv}")

    # Crudo de apertura + descartados (si el LLM los identificó)
    meta_bits = []
    if context_crudo and isinstance(context_crudo, dict) and context_crudo.get("id"):
        meta_bits.append(f"📍 **Apertura:** crudo `{context_crudo['id']}` — {context_crudo.get('reason', '')}")
    if discarded_crudos:
        lines = [f"- crudo `{d.get('id', '?')}` — {d.get('reason', '')}" for d in discarded_crudos[:5]]
        meta_bits.append("🗑 **Crudos descartados (técnicos):**\n" + "\n".join(lines))
    if meta_bits:
        parts.append("\n\n".join(meta_bits))

    if hook_rationale:
        parts.append(f"**Por qué este hook:** {hook_rationale}")
    if order_rationale:
        parts.append(f"**Orden (por ritmo):** {order_rationale}")

    narrative_arc = d.get("narrative_arc")
    if isinstance(narrative_arc, dict) and any(narrative_arc.values()):
        arc_order = [
            ("hook", "🎬 Hook"),
            ("warm_up", "🟢 Warm-up"),
            ("extremos", "⚡ Extremos"),
            ("respiro", "🌿 Respiro"),
            ("joya", "💎 Joya"),
            ("close", "🎯 Close"),
        ]
        arc_lines = ["**🧭 Arco narrativo:**"]
        for key, label in arc_order:
            val = (narrative_arc.get(key) or "").strip()
            if val:
                arc_lines.append(f"- **{label}** — {val}")
        if len(arc_lines) > 1:
            parts.append("\n".join(arc_lines))

    # Clips de oro (por tipología / gold_subtype)
    if gold_clips:
        gc_lines = ["**💎 Clips de oro:**"]
        for gc in gold_clips:
            hid = gc.get("highlight_id") or gc.get("id", "?")
            typ = gc.get("typology", "")
            emoji = TYPOLOGY_EMOJI.get(typ, "·")
            note = gc.get("note", "")
            ref = by_id.get(hid, {})
            text_preview = (ref.get("text") or "")[:80]
            gc_lines.append(f"- {emoji} `{hid}` [{typ}] — {note}" + (f" · _\"{text_preview}\"_" if text_preview else ""))
        parts.append("\n".join(gc_lines))

    if analysis:
        parts.append(f"_{analysis}_")

    return "\n\n".join(parts)


# ============================================================
# Preguntas obligatorias (bloques de structure)
# ============================================================

def _fmt_tc_short(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:04.1f}"


def list_questions_choices() -> list[tuple[str, str]]:
    """Lee transcripts y arma [(label, value), ...] para los dropdowns.
    Value es 'crudo|start|end' para poder pasarlo como CLI arg a analyze.py."""
    if not TRANSCRIPTS_DIR.exists() or not any(TRANSCRIPTS_DIR.glob("*.json")):
        return []
    try:
        sys.path.insert(0, str(ROOT))
        from pipeline.analyze import extract_questions, load_all_transcripts as _load
    except Exception:
        return []
    qs = extract_questions(_load())
    out = []
    for q in qs:
        text_short = q["text"] if len(q["text"]) <= 70 else q["text"][:67] + "..."
        label = f"[{q['crudo']} · {_fmt_tc_short(q['start'])}] {text_short}"
        value = f"{q['crudo']}|{q['start']:.2f}|{q['end']:.2f}"
        out.append((label, value))
    return out


def load_last_questions() -> tuple[str | None, list[str]]:
    """Devuelve (primary_value, [secondary_values,...]) de la última selección."""
    if not LAST_QUESTIONS_FILE.exists():
        return None, []
    try:
        d = json.loads(LAST_QUESTIONS_FILE.read_text(encoding="utf-8"))
        return d.get("primary"), d.get("secondaries", [])
    except Exception:
        return None, []


def save_last_questions(primary: str | None, secondaries: list[str]):
    LAST_QUESTIONS_FILE.parent.mkdir(exist_ok=True)
    LAST_QUESTIONS_FILE.write_text(
        json.dumps({"primary": primary or None, "secondaries": secondaries or []},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def on_refresh_questions():
    """Recarga choices + restaura la última selección si sigue siendo válida."""
    choices = list_questions_choices()
    valid_values = {v for _, v in choices}
    prev_primary, prev_secondaries = load_last_questions()
    primary_val = prev_primary if prev_primary in valid_values else None
    sec_vals = [v for v in prev_secondaries if v in valid_values]
    return (
        gr.update(choices=choices, value=primary_val),
        gr.update(choices=choices, value=sec_vals),
    )


# ============================================================
# Handlers
# ============================================================

def on_ingest_files(files):
    """Copia crudos al proyecto. Proxies y features se generan después con
    el botón Transcribir (solo para faltantes)."""
    log = ["Ingestando archivos..."]
    if not files:
        return "No elegiste archivos.", crudos_status_line(), build_transcript_doc(), crudos_status_df()
    for f in files:
        src = Path(f)
        dest = ROOT / src.name
        if dest.exists():
            log.append(f"  skip (ya existe): {src.name}")
            continue
        shutil.copy2(src, dest)
        log.append(f"  copiado: {src.name}")
    return "\n".join(log), crudos_status_line(), build_transcript_doc(), crudos_status_df()


def on_make_proxies():
    log = []
    run_step([sys.executable, str(PIPELINE / "ingest.py"), "--make-proxies"], log)
    return "\n".join(log), crudos_status_df()


def on_transcribe(model: str):
    """Transcribe faltantes + auto-genera proxies y features para los crudos
    que aún no los tengan. Devuelve (log, status_line, transcript_doc_html, crudos_df)."""
    log = []
    run_step([sys.executable, str(PIPELINE / "transcribe.py"), "--model", model], log)
    # proxies y features se skipean automáticamente si ya existen (--make-proxies
    # y features.py ambos chequean mtime antes de regenerar).
    run_step([sys.executable, str(PIPELINE / "ingest.py"), "--make-proxies"], log)
    run_step([sys.executable, str(PIPELINE / "features.py")], log)
    return "\n".join(log), crudos_status_line(), build_transcript_doc(), crudos_status_df()


# ============================================================
# Borrado de crudos desde la UI (cascada)
# ============================================================

VIDEO_EXTS = (".mov", ".MOV", ".mp4", ".MP4", ".m4v", ".M4V")


def _strip_video_ext(name: str) -> str:
    s = str(name).strip()
    for ext in VIDEO_EXTS:
        if s.endswith(ext):
            return s[:-len(ext)]
    return s


def delete_crudo(stem: str) -> list[str]:
    """Borrado en cascada de un crudo:
      1. Archivo físico en la raíz + transcript + features + proxy 720p.
      2. Purga de `analysis/highlights.json` (highlights, versions.*.clip_ids,
         leitmotiv_qids_by_crudo, context_crudo, discarded_crudos, gold_clips).
      3. Purga de filas en los 4 CSVs (guion_short[_refined].csv / guion_long[_refined].csv)
         + CSV_MAIN y CSV_REFINED por las dudas.
      4. Rebuild de los MP4 previews desde los CSVs refinados limpios (si quedaron
         con filas). Si un CSV quedó vacío, se borra el MP4 correspondiente.
    El historial `analysis/history/` NO se toca — es inmutable."""
    log: list[str] = []
    stem = _strip_video_ext(stem)

    # 1. Borrar archivos físicos
    candidates = [ROOT / f"{stem}{ext}" for ext in VIDEO_EXTS]
    candidates += [
        TRANSCRIPTS_DIR / f"{stem}.json",
        FEATURES_DIR / f"{stem}.json",
        PROXIES_DIR / f"{stem}_720p.mp4",
    ]
    for p in candidates:
        try:
            if p.exists():
                p.unlink()
                log.append(f"  borrado: {p.name}")
        except Exception as e:
            log.append(f"  !! no pude borrar {p.name}: {e}")

    # 2. Purgar highlights.json
    hj = ANALYSIS_DIR / "highlights.json"
    removed_ids: set[str] = set()
    if hj.exists():
        try:
            d = json.loads(hj.read_text(encoding="utf-8"))
            kept = []
            for h in d.get("highlights", []):
                h_crudo = _strip_video_ext(h.get("crudo", ""))
                if h_crudo == stem:
                    if h.get("id"):
                        removed_ids.add(h["id"])
                else:
                    kept.append(h)
            d["highlights"] = kept

            if "leitmotiv_qids_by_crudo" in d and isinstance(d["leitmotiv_qids_by_crudo"], dict):
                d["leitmotiv_qids_by_crudo"] = {
                    k: v for k, v in d["leitmotiv_qids_by_crudo"].items()
                    if str(k) != stem
                }

            ctx = d.get("context_crudo")
            if isinstance(ctx, dict) and str(ctx.get("id")) == stem:
                d["context_crudo"] = None

            if isinstance(d.get("discarded_crudos"), list):
                d["discarded_crudos"] = [
                    c for c in d["discarded_crudos"]
                    if str((c or {}).get("id")) != stem
                ]

            if isinstance(d.get("gold_clips"), list):
                d["gold_clips"] = [
                    g for g in d["gold_clips"]
                    if ((g or {}).get("highlight_id") or (g or {}).get("id")) not in removed_ids
                ]

            for vname in ("short", "long"):
                v = (d.get("versions") or {}).get(vname)
                if isinstance(v, dict) and isinstance(v.get("clip_ids"), list):
                    v["clip_ids"] = [cid for cid in v["clip_ids"] if cid not in removed_ids]

            hj.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
            if removed_ids:
                log.append(f"  highlights.json: {len(removed_ids)} clips purgados")
        except Exception as e:
            log.append(f"  !! error purgando highlights.json: {e}")

    # 3. Purgar CSVs
    csv_files = [CSV_SHORT, CSV_LONG, CSV_SHORT_REFINED, CSV_LONG_REFINED, CSV_MAIN, CSV_REFINED]
    for csv_path in csv_files:
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
            if "CRUDO" not in df.columns or len(df) == 0:
                continue
            before = len(df)
            mask_keep = df["CRUDO"].apply(lambda v: _strip_video_ext(v) != stem)
            df = df[mask_keep].reset_index(drop=True)
            if len(df) != before:
                df.to_csv(csv_path, index=False)
                log.append(f"  {csv_path.name}: {before - len(df)} filas purgadas")
        except Exception as e:
            log.append(f"  !! error purgando {csv_path.name}: {e}")

    # 4. Rebuild de los MP4 previews desde los refined
    for csv_refined, mp4_out in ((CSV_SHORT_REFINED, MP4_SHORT), (CSV_LONG_REFINED, MP4_LONG)):
        if not csv_refined.exists():
            continue
        try:
            df = pd.read_csv(csv_refined, dtype=str, keep_default_na=False)
            if len(df) == 0:
                if mp4_out.exists():
                    try:
                        mp4_out.unlink()
                        log.append(f"  {mp4_out.name}: borrado (guion vacío)")
                    except Exception:
                        pass
                continue
            run_step(
                [sys.executable, str(PIPELINE / "build_video.py"),
                 "--input", str(csv_refined), "--output", str(mp4_out)],
                log,
            )
        except Exception as e:
            log.append(f"  !! error rebuilding {mp4_out.name}: {e}")

    return log


def _video_path_or_none(p: Path) -> str | None:
    return str(p) if p.exists() else None


def _post_delete_outputs(log_lines: list[str]):
    """Outputs del wiring de grid_crudos.select: refresca todo lo que pudo cambiar."""
    df_short = refresh_row_numbers(load_csv(CSV_SHORT_REFINED))
    df_long = refresh_row_numbers(load_csv(CSV_LONG_REFINED))
    return (
        "\n".join(log_lines),                         # ingest_log
        crudos_status_line(),                         # crudos_status
        crudos_status_df(),                           # grid_crudos
        build_transcript_doc(),                       # transcript_doc
        build_leitmotiv_panel(),                      # leitmotiv_panel
        df_short,                                     # grid_short_edit
        _video_path_or_none(MP4_SHORT),               # video_short_edit
        _video_path_or_none(XML_SHORT_PREMIERE),      # xml_short_prem_f
        _video_path_or_none(XML_SHORT_FCPXML),        # xml_short_fcpxml_f
        df_long,                                      # grid_long_edit
        _video_path_or_none(MP4_LONG),                # video_long_edit
        _video_path_or_none(XML_LONG_PREMIERE),       # xml_long_prem_f
        _video_path_or_none(XML_LONG_FCPXML),         # xml_long_fcpxml_f
    )


def on_delete_crudo(evt: gr.SelectData, df: pd.DataFrame):
    """Click en la celda '🗑' de la grilla de crudos → borra ese crudo en cascada.
    Clicks en otras columnas son no-op."""
    try:
        row_idx = int(evt.index[0])
        col_idx = int(evt.index[1])
    except Exception:
        return _post_delete_outputs([])
    columns = list(df.columns) if isinstance(df, pd.DataFrame) else []
    if col_idx < 0 or col_idx >= len(columns) or columns[col_idx] != "🗑":
        return _post_delete_outputs([])
    try:
        crudo_name = str(df.iloc[row_idx]["Crudo"])
    except Exception:
        return _post_delete_outputs(["No pude leer la fila seleccionada."])
    if not crudo_name or crudo_name == "(vacío)":
        return _post_delete_outputs([])
    stem = _strip_video_ext(crudo_name)
    log = [f"🗑 Borrando crudo '{crudo_name}' (stem='{stem}')..."]
    log += delete_crudo(stem)
    log.append("Listo.")
    return _post_delete_outputs(log)


def on_features():
    log = []
    run_step([sys.executable, str(PIPELINE / "features.py")], log)
    return "\n".join(log), crudos_status_df()


def _refine_and_build_versions(log: list[str]):
    """Refine TCs + build video para short+long a partir de los CSVs ya
    existentes. NO llama al LLM. Reutilizable por on_analyze y on_rebuild."""
    for vname, csv_v, mp4_v in (("short", CSV_SHORT, MP4_SHORT), ("long", CSV_LONG, MP4_LONG)):
        if csv_v.exists():
            refined_path = ROOT / f"guion_{vname}_refined.csv"
            run_step([sys.executable, str(PIPELINE / "refine_tcs.py"),
                      "--input", str(csv_v), "--output", str(refined_path)], log)
            run_step([sys.executable, str(PIPELINE / "build_video.py"),
                      "--input", str(refined_path), "--output", str(mp4_v)], log)


def _post_analyze_outputs(log: list[str]):
    """Outputs comunes después de analyze/rebuild: log, panel leitmotiv, ambas grillas refinadas,
    ambos MP4s, ambos XMLs, y el doc de transcripción (para refrescar highlights)."""
    df_short = refresh_row_numbers(load_csv(CSV_SHORT_REFINED))
    df_long = refresh_row_numbers(load_csv(CSV_LONG_REFINED))
    mp4_s = str(MP4_SHORT) if MP4_SHORT.exists() else None
    mp4_l = str(MP4_LONG) if MP4_LONG.exists() else None
    xml_sp = str(XML_SHORT_PREMIERE) if XML_SHORT_PREMIERE.exists() else None
    xml_sf = str(XML_SHORT_FCPXML) if XML_SHORT_FCPXML.exists() else None
    xml_lp = str(XML_LONG_PREMIERE) if XML_LONG_PREMIERE.exists() else None
    xml_lf = str(XML_LONG_FCPXML) if XML_LONG_FCPXML.exists() else None
    return (
        "\n".join(log),
        build_leitmotiv_panel(),
        df_short, mp4_s, xml_sp, xml_sf,
        df_long, mp4_l, xml_lp, xml_lf,
        build_transcript_doc(),
    )


# ============================================================
# Historial de runs (E4)
# ============================================================

HISTORY_DIR = ANALYSIS_DIR / "history"


def list_history_runs() -> list[tuple[str, str]]:
    """Devuelve [(label, value), ...] donde value es el filename y label incluye timestamp+leitmotiv."""
    if not HISTORY_DIR.exists():
        return []
    out = []
    for p in sorted(HISTORY_DIR.glob("highlights_*.json"), reverse=True)[:20]:
        ts = p.stem.replace("highlights_", "")
        # formato YYYYMMDD_HHMMSS → 2026-04-20 14:32
        try:
            date_fmt = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}"
        except Exception:
            date_fmt = ts
        leitmotiv = ""
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            leitmotiv = (d.get("leitmotiv") or "")[:60]
        except Exception:
            pass
        label = f"{date_fmt} — {leitmotiv}" if leitmotiv else date_fmt
        out.append((label, p.name))
    return out


def on_restore_run(run_filename: str):
    """Carga highlights.json histórico + regenera CSVs y videos."""
    log = []
    if not run_filename:
        log.append("Seleccioná un run del dropdown.")
        return _post_analyze_outputs(log)
    src = HISTORY_DIR / run_filename
    if not src.exists():
        log.append(f"Run no encontrado: {run_filename}")
        return _post_analyze_outputs(log)
    # copiar a highlights.json actual
    shutil.copy2(src, ANALYSIS_DIR / "highlights.json")
    log.append(f"Restaurado: {run_filename}")
    # regenerar CSVs desde el highlights.json restaurado (sin LLM)
    d = json.loads(src.read_text(encoding="utf-8"))
    highlights = d.get("highlights", [])
    versions = d.get("versions", {})
    by_id = {h.get("id"): h for h in highlights}
    for vname in ("short", "long"):
        v = versions.get(vname)
        if not v:
            continue
        csv_path = ROOT / f"guion_{vname}.csv"
        # escribir CSV con el mismo formato que write_csv_version
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            import csv as _csv
            w = _csv.DictWriter(f, fieldnames=["#", "CRUDO", "TC", "FRASE", "COMENTARIOS"])
            w.writeheader()
            for cid in v.get("clip_ids", []):
                h = by_id.get(cid)
                if not h:
                    continue
                crudo = str(h.get("crudo", "")).strip()
                for ext in (".mov", ".MOV", ".mp4", ".MP4", ".m4v", ".M4V"):
                    if crudo.endswith(ext):
                        crudo = crudo[:-len(ext)]
                        break
                start = float(h.get("start", 0))
                end = float(h.get("end", 0))
                mm_s, ss_s = int(start // 60), start - int(start // 60) * 60
                mm_e, ss_e = int(end // 60), end - int(end // 60) * 60
                tc = f"{mm_s}:{ss_s:05.2f}".rstrip("0").rstrip(".") + " a " + f"{mm_e}:{ss_e:05.2f}".rstrip("0").rstrip(".")
                w.writerow({
                    "#": "",
                    "CRUDO": crudo,
                    "TC": tc,
                    "FRASE": f'"{h.get("text", "")}"',
                    "COMENTARIOS": f'score={h.get("score", 0):.2f} · {h.get("reason", "")}',
                })
    log.append("CSVs regenerados.")
    _refine_and_build_versions(log)
    _build_xmls_for_both(log)
    return _post_analyze_outputs(log)


def on_clear_history():
    """Borra todos los runs del historial."""
    log = []
    if not HISTORY_DIR.exists():
        log.append("Historial vacío.")
        return log
    removed = 0
    for p in HISTORY_DIR.glob("highlights_*.json"):
        try:
            p.unlink()
            removed += 1
        except Exception:
            pass
    log.append(f"Borrados {removed} runs del historial.")
    return "\n".join(log)


# ============================================================
# Q-A tree para la UI (D5)
# ============================================================

def build_qa_tree_html() -> str:
    """Renderiza el Q-A tree de cada crudo como HTML interactivo (no editable en esta versión —
    solo visual). Los checkboxes editables se implementan con gr.Checkbox en la UI directamente."""
    if not TRANSCRIPTS_DIR.exists() or not any(TRANSCRIPTS_DIR.glob("*.json")):
        return "<em>Sin transcripts aún.</em>"
    try:
        sys.path.insert(0, str(ROOT))
        from pipeline.analyze import (
            load_all_transcripts as _load,
            detect_clean_question_crudos,
            _seg_is_interrogative,
        )
    except Exception as e:
        return f"<em>Error cargando transcripts: {e}</em>"
    transcripts = _load()
    hook_cands = detect_clean_question_crudos(transcripts)

    # Leer los leitmotiv_qids actuales si existen
    current_qids: dict[str, list[int]] = {}
    hj = ANALYSIS_DIR / "highlights.json"
    if hj.exists():
        try:
            d = json.loads(hj.read_text(encoding="utf-8"))
            for k, v in (d.get("leitmotiv_qids_by_crudo") or {}).items():
                current_qids[str(k)] = [int(x) for x in v]
        except Exception:
            pass

    parts = [
        '<div style="font-family:system-ui,sans-serif;max-height:500px;overflow-y:auto;'
        'padding:10px;background:#fafafa;border-radius:8px;border:1px solid #e5e5e5;color:#222;">',
        '<p style="margin:0 0 10px 0;color:#555;font-size:12px;">'
        'Los Q#s marcados como leitmotiv por el LLM están en <b>verde</b>. '
        '(Para editarlos usá los checkboxes de más abajo y apretá Re-validar.)</p>',
    ]
    for crudo in sorted(transcripts):
        t = transcripts[crudo]
        segments = t.get("segments", [])
        cands = current_qids.get(crudo, [])
        hook_tag = " 🎙 hook-limpio" if crudo in hook_cands else ""
        parts.append(
            f'<h4 style="margin:12px 0 4px 0;color:#222;">📹 {crudo} '
            f'({t.get("duration", 0):.1f}s){hook_tag}</h4>'
        )
        i = 0
        cluster_num = 0
        while i < len(segments):
            q_cluster = []
            while i < len(segments) and _seg_is_interrogative(segments[i]):
                q_cluster.append(segments[i])
                i += 1
            if q_cluster:
                cluster_num += 1
                is_leitmotiv = cluster_num in cands
                bg = "#c8e6c9" if is_leitmotiv else "#eee"
                flag = "✓ leitmotiv" if is_leitmotiv else "otro tema"
                q_text = " · ".join(s["text"].strip() for s in q_cluster)
                parts.append(
                    f'<div style="margin:4px 0;padding:4px 8px;background:{bg};border-radius:4px;'
                    f'font-size:13px;color:#222;"><b>Q#{cluster_num}</b> <span style="color:#555;font-size:11px;">({flag})</span>: {q_text[:200]}</div>'
                )
            # skip answers (no los mostramos todos para no saturar)
            while i < len(segments) and not _seg_is_interrogative(segments[i]):
                i += 1
    parts.append("</div>")
    return "".join(parts)


def get_clip_choices(version: str) -> list[tuple[str, str]]:
    """Lista (label, value) con los clip_ids actuales de una versión para el CheckboxGroup de congelados."""
    hj = ANALYSIS_DIR / "highlights.json"
    if not hj.exists():
        return []
    try:
        d = json.loads(hj.read_text(encoding="utf-8"))
    except Exception:
        return []
    ids = d.get("versions", {}).get(version, {}).get("clip_ids", [])
    by_id = {h.get("id"): h for h in d.get("highlights", [])}
    out = []
    for cid in ids:
        h = by_id.get(cid, {})
        text = (h.get("text") or "")[:60]
        out.append((f"{cid} · {text}", cid))
    return out


def _provider_model_from_pick(llm_pick: str) -> tuple[str, str]:
    """Separa el string del dropdown (ej: 'claude-code · Claude Pro') en (provider, model).
    Para claude_code no hay 'model' — se devuelve vacío.
    Para gemini-xxx → provider gemini, model es el valor completo."""
    pick = (llm_pick or "").strip()
    if pick.startswith("claude-code") or pick == "Claude Code":
        return "claude_code", ""
    # los otros: provider según prefijo, model = valor completo
    if pick.startswith("claude-") or pick.startswith("anthropic"):
        return "claude", pick
    if pick.startswith("gemini"):
        return "gemini", pick
    # default
    return "gemini", pick or "gemini-2.5-flash"


def _build_analyze_cmd(llm_pick: str, extra_args: list[str] | None = None) -> list[str]:
    """Construye el cmd base para invocar analyze.py con provider y model."""
    provider, model = _provider_model_from_pick(llm_pick)
    cmd = [sys.executable, str(PIPELINE / "analyze.py"), "--provider", provider]
    if model:
        cmd += ["--model", model]
    if extra_args:
        cmd += extra_args
    return cmd


def _check_api_keys(provider: str) -> str | None:
    """Devuelve un mensaje de error si falta la key necesaria. None si todo OK."""
    if provider == "gemini":
        if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
            return "Falta GOOGLE_API_KEY / GEMINI_API_KEY. Pegá la key en Configuración."
    elif provider == "claude":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return "Falta ANTHROPIC_API_KEY. Pegá la key en Configuración."
    elif provider == "claude_code":
        # chequeo: busca claude en PATH y en ubicaciones comunes (Windows/Mac)
        try:
            sys.path.insert(0, str(ROOT))
            from pipeline.analyze import find_claude_cli
        except ImportError:
            import shutil as _sh
            if not _sh.which("claude"):
                return "Claude Code CLI no encontrado. Instalá desde https://claude.com/claude-code."
            return None
        path = find_claude_cli()
        if not path:
            return (
                "Claude Code CLI no encontrado. Opciones: (1) instalá desde https://claude.com/claude-code "
                "y hacé `claude login`, o (2) si ya está instalado, seteá CLAUDE_CLI_PATH en Configuración "
                "con la ruta absoluta al ejecutable claude.exe."
            )
    return None


def _build_editor_spec(context: str, q_primary: str, q_secondary: str) -> list[str]:
    """Convierte inputs de texto libre del editor en flags CLI para analyze.py."""
    out: list[str] = []
    if context and context.strip():
        out += ["--editor-context", context.strip()]
    if q_primary and q_primary.strip():
        out += ["--editor-q-primary", q_primary.strip()]
    if q_secondary and q_secondary.strip():
        out += ["--editor-q-secondary", q_secondary.strip()]
    return out


def on_analyze(llm_pick: str = "", frozen_short: list[str] | None = None, frozen_long: list[str] | None = None,
               editor_context: str = "", editor_q_primary: str = "", editor_q_secondary: str = ""):
    """GASTA CRÉDITOS. Llama al LLM: identifica leitmotiv, elige hook y arma short+long.
    Después refina + buildea ambos videos + xmls."""
    log = []
    provider, _ = _provider_model_from_pick(llm_pick)
    err = _check_api_keys(provider)
    if err:
        log.append(err)
        return _post_analyze_outputs(log)
    extra: list[str] = []
    frozen_spec = _build_frozen_spec(frozen_short, frozen_long)
    if frozen_spec:
        extra += ["--frozen-clips", frozen_spec]
    extra += _build_editor_spec(editor_context, editor_q_primary, editor_q_secondary)
    cmd = _build_analyze_cmd(llm_pick, extra)
    ok = run_step(cmd, log)
    if not ok:
        return _post_analyze_outputs(log)
    _refine_and_build_versions(log)
    _build_xmls_for_both(log)
    return _post_analyze_outputs(log)


def on_analyze_refined(llm_pick: str = "", frozen_short: list[str] | None = None, frozen_long: list[str] | None = None,
                       editor_context: str = "", editor_q_primary: str = "", editor_q_secondary: str = ""):
    """GASTA 2x CRÉDITOS. Doble pasada: draft + critique. Más consistencia."""
    log = []
    provider, _ = _provider_model_from_pick(llm_pick)
    err = _check_api_keys(provider)
    if err:
        log.append(err)
        return _post_analyze_outputs(log)
    extra = ["--refinement-pass"]
    frozen_spec = _build_frozen_spec(frozen_short, frozen_long)
    if frozen_spec:
        extra += ["--frozen-clips", frozen_spec]
    extra += _build_editor_spec(editor_context, editor_q_primary, editor_q_secondary)
    cmd = _build_analyze_cmd(llm_pick, extra)
    ok = run_step(cmd, log)
    if not ok:
        return _post_analyze_outputs(log)
    _refine_and_build_versions(log)
    _build_xmls_for_both(log)
    return _post_analyze_outputs(log)


def on_reorder_only(llm_pick: str = "", frozen_short: list[str] | None = None, frozen_long: list[str] | None = None):
    """Reusa el pool de highlights.json existente. Llamada LLM corta."""
    log = []
    if not (ANALYSIS_DIR / "highlights.json").exists():
        log.append("No hay highlights.json previo. Primero apretá Analizar.")
        return _post_analyze_outputs(log)
    provider, _ = _provider_model_from_pick(llm_pick)
    err = _check_api_keys(provider)
    if err:
        log.append(err)
        return _post_analyze_outputs(log)
    extra = ["--reorder-only"]
    frozen_spec = _build_frozen_spec(frozen_short, frozen_long)
    if frozen_spec:
        extra += ["--frozen-clips", frozen_spec]
    cmd = _build_analyze_cmd(llm_pick, extra)
    ok = run_step(cmd, log)
    if not ok:
        return _post_analyze_outputs(log)
    _refine_and_build_versions(log)
    _build_xmls_for_both(log)
    return _post_analyze_outputs(log)


def _build_frozen_spec(frozen_short: list[str] | None, frozen_long: list[str] | None) -> str:
    """Convierte listas de clip_ids congelados en el formato CLI: 'short:h01,h07;long:h01,h12'."""
    parts = []
    if frozen_short:
        parts.append("short:" + ",".join(frozen_short))
    if frozen_long:
        parts.append("long:" + ",".join(frozen_long))
    return ";".join(parts)


def on_revalidate_qids(qids_override: dict[str, list[int]] | None = None,
                       frozen_short: list[str] | None = None,
                       frozen_long: list[str] | None = None):
    """NO gasta créditos. Reusa highlights.json y aplica overrides de Q# + clips congelados."""
    log = []
    if not (ANALYSIS_DIR / "highlights.json").exists():
        log.append("No hay highlights.json previo. Primero apretá Analizar.")
        return _post_analyze_outputs(log)
    extra = ["--revalidate-only"]
    if qids_override:
        spec = ";".join(f"{k}:{','.join(str(q) for q in v)}" for k, v in qids_override.items() if v)
        if spec:
            extra += ["--use-qids", spec]
    frozen_spec = _build_frozen_spec(frozen_short, frozen_long)
    if frozen_spec:
        extra += ["--frozen-clips", frozen_spec]
    cmd = _build_analyze_cmd("", extra)
    ok = run_step(cmd, log)
    if not ok:
        return _post_analyze_outputs(log)
    _refine_and_build_versions(log)
    _build_xmls_for_both(log)
    return _post_analyze_outputs(log)


def on_rebuild_only():
    """NO gasta créditos. Usa los CSVs existentes → refine + build ambos MP4s + XMLs."""
    log = []
    if not (CSV_SHORT.exists() or CSV_LONG.exists()):
        log.append("No hay guiones previos. Primero apretá 'Analizar con Gemini'.")
        return _post_analyze_outputs(log)
    _refine_and_build_versions(log)
    _build_xmls_for_both(log)
    return _post_analyze_outputs(log)


def _build_xmls_for_both(log: list[str]):
    for vname, csv_ref, xml_p, xml_f in (
        ("short", CSV_SHORT_REFINED, XML_SHORT_PREMIERE, XML_SHORT_FCPXML),
        ("long", CSV_LONG_REFINED, XML_LONG_PREMIERE, XML_LONG_FCPXML),
    ):
        if csv_ref.exists():
            run_step(
                [sys.executable, str(PIPELINE / "build_xml.py"),
                 "--input", str(csv_ref), "--format", "both",
                 "--output-premiere", str(xml_p),
                 "--output-fcpxml", str(xml_f)],
                log,
            )


def on_use_version(version: str):
    """Copy guion_<version>.csv to guion_grilla.csv so the Guion tab edits it."""
    src = CSV_SHORT if version == "short" else CSV_LONG
    if not src.exists():
        return f"No existe {src.name}", load_csv(CSV_MAIN)
    shutil.copy2(src, CSV_MAIN)
    return f"Copiado {src.name} → guion_grilla.csv. Andá al tab Guion.", load_csv(CSV_MAIN)


def regenerate_from_grid(df: pd.DataFrame, do_refine: bool, rebuild_video: bool):
    log = []
    try:
        n = save_csv(df, CSV_MAIN)
        log.append(f"Guardadas {n} filas en {CSV_MAIN.name}")
    except Exception as e:
        return None, None, None, None, f"Error guardando CSV: {e}"

    if do_refine:
        if not any(TRANSCRIPTS_DIR.glob("*.json")):
            log.append("No hay transcripts. Corré transcribe primero.")
        else:
            run_step([sys.executable, str(PIPELINE / "refine_tcs.py")], log)

    ok = run_step([sys.executable, str(PIPELINE / "build_xml.py"), "--format", "both"], log)
    if ok and rebuild_video:
        run_step([sys.executable, str(PIPELINE / "build_video.py")], log)

    video = str(MP4_MAIN) if MP4_MAIN.exists() else None
    xml_premiere = str(XML_PREMIERE) if XML_PREMIERE.exists() else None
    xml_fcpxml = str(XML_FCPXML) if XML_FCPXML.exists() else None
    refined = str(CSV_REFINED) if CSV_REFINED.exists() else None
    return video, xml_premiere, xml_fcpxml, refined, "\n".join(log)


def _blank_row():
    return {"#": "", "CRUDO": "", "TC": "", "FRASE": "", "COMENTARIOS": ""}


def refresh_row_numbers(df: pd.DataFrame, selected_idx: int = -1) -> pd.DataFrame:
    """Auto-rewrite the '#' column: '1', '2', ... '► N' for the selected row.
    El marcador '►' hace visible qué fila está seleccionada."""
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return df
    df = df.copy()
    df["#"] = [f"► {i+1}" if i == selected_idx else str(i + 1) for i in range(len(df))]
    return df


def _raw_insert(df: pd.DataFrame, idx: int, where: str) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(columns=["#", "CRUDO", "TC", "FRASE", "COMENTARIOS"])
    n = len(df)
    if idx is None or idx < 0 or idx >= n:
        return pd.concat([df, pd.DataFrame([_blank_row()])], ignore_index=True)
    target = idx if where == "above" else idx + 1
    top = df.iloc[:target].copy()
    bot = df.iloc[target:].copy()
    return pd.concat([top, pd.DataFrame([_blank_row()]), bot], ignore_index=True)


def _raw_delete(df: pd.DataFrame, idx: int) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return df
    if idx is None or idx < 0 or idx >= len(df):
        return df
    return df.drop(df.index[idx]).reset_index(drop=True)


# ---------- undo stack helpers ----------

UNDO_MAX = 30


def _push_undo(stack, df):
    """Append a snapshot of df to stack, capped at UNDO_MAX."""
    stack = list(stack) if stack else []
    stack.append(df.copy() if df is not None else pd.DataFrame())
    if len(stack) > UNDO_MAX:
        stack = stack[-UNDO_MAX:]
    return stack


# ---------- handlers used by the UI buttons ----------


def on_cell_select(df: pd.DataFrame, evt: gr.SelectData):
    """Click en una celda → selecciona la fila entera y la marca visualmente.
    Gradio detecta gr.SelectData y pasa el evento automáticamente."""
    try:
        idx = int(evt.index[0])
    except Exception:
        idx = -1
    if idx < 0 or df is None or len(df) == 0:
        return -1, "*Fila seleccionada: ninguna*", df
    return idx, f"*Fila seleccionada: **{idx + 1}***", refresh_row_numbers(df, idx)


def do_insert_row(df, idx, where, stack):
    new_stack = _push_undo(stack, df)
    new_df = refresh_row_numbers(_raw_insert(df, idx, where))
    return new_df, new_stack, -1, "*Fila seleccionada: ninguna*"


def do_delete_row(df, idx, stack):
    new_stack = _push_undo(stack, df)
    new_df = refresh_row_numbers(_raw_delete(df, idx))
    return new_df, new_stack, -1, "*Fila seleccionada: ninguna*"


def do_append_row(df, stack):
    new_stack = _push_undo(stack, df)
    new_df = refresh_row_numbers(_raw_insert(df, None, "below"))
    return new_df, new_stack, -1, "*Fila seleccionada: ninguna*"


def do_undo(df, stack):
    """Pop last snapshot; si está vacío no cambia nada."""
    if not stack:
        return df, stack, "*Nada para deshacer*"
    new_stack = list(stack)
    prev = new_stack.pop()
    return refresh_row_numbers(prev), new_stack, f"*Deshecho. Quedan {len(new_stack)} pasos en historial.*"


def regenerate_version(df: pd.DataFrame, version: str):
    """Save grid → refinar silenciosamente → build XMLs + MP4 para 'short' o 'long'.

    La grilla muestra TCs word-exact del transcript. El padding (0.10s antes /
    0.20s después) se aplica internamente en build_video y build_xml, invisible
    al usuario. El refine silencioso ancla los TCs a word-boundaries sin
    avisar al usuario.
    """
    assert version in ("short", "long")
    csv_refined = CSV_SHORT_REFINED if version == "short" else CSV_LONG_REFINED
    mp4_out = MP4_SHORT if version == "short" else MP4_LONG
    xml_premiere_out = XML_SHORT_PREMIERE if version == "short" else XML_LONG_PREMIERE
    xml_fcpxml_out = XML_SHORT_FCPXML if version == "short" else XML_LONG_FCPXML

    log = []
    try:
        n = save_csv(df, csv_refined)
        log.append(f"Guardadas {n} filas.")
    except Exception as e:
        return df, None, None, None, f"Error guardando: {e}"

    # Refine silencioso (ancla a word boundaries, sin padding).
    if any(TRANSCRIPTS_DIR.glob("*.json")):
        run_step(
            [sys.executable, str(PIPELINE / "refine_tcs.py"),
             "--input", str(csv_refined), "--output", str(csv_refined)],
            log,
        )

    run_step(
        [sys.executable, str(PIPELINE / "build_xml.py"),
         "--input", str(csv_refined), "--format", "both",
         "--output-premiere", str(xml_premiere_out),
         "--output-fcpxml", str(xml_fcpxml_out)],
        log,
    )
    run_step(
        [sys.executable, str(PIPELINE / "build_video.py"),
         "--input", str(csv_refined), "--output", str(mp4_out)],
        log,
    )

    updated_df = refresh_row_numbers(load_csv(csv_refined))
    video = str(mp4_out) if mp4_out.exists() else None
    xmlp = str(xml_premiere_out) if xml_premiere_out.exists() else None
    xmlf = str(xml_fcpxml_out) if xml_fcpxml_out.exists() else None
    return updated_df, video, xmlp, xmlf, "\n".join(log)


def load_preset(name: str) -> str:
    f = PRESETS_DIR / f"{name}.json"
    if not f.exists():
        return "{}"
    return f.read_text(encoding="utf-8")


def save_preset(name: str, content: str) -> str:
    try:
        json.loads(content)  # validate
    except Exception as e:
        return f"JSON inválido: {e}"
    (PRESETS_DIR / f"{name}.json").write_text(content, encoding="utf-8")
    return f"Guardado preset {name}"


def list_references() -> list[str]:
    if not REFERENCES_DIR.exists():
        return []
    return [p.name for p in sorted(REFERENCES_DIR.glob("*.json"))]


def on_upload_reference(name: str, phrases: str):
    if not name.strip():
        return "Ponle un nombre al reel de referencia.", list_references_df()
    REFERENCES_DIR.mkdir(exist_ok=True)
    data = {
        "name": name.strip(),
        "picked_phrases": [line.strip() for line in phrases.splitlines() if line.strip()],
    }
    out = REFERENCES_DIR / f"{name.strip().replace(' ', '_')}.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"Guardado {out.name} con {len(data['picked_phrases'])} frases.", list_references_df()


def on_fetch_reference_url(url: str, name: str, model: str):
    if not url.strip():
        return "Pegá una URL (Instagram / TikTok / YouTube Shorts).", list_references_df()
    try:
        from pipeline.fetch_reference import fetch_reference
    except ImportError:
        # cuando se corre como script, "pipeline" no es paquete
        sys.path.insert(0, str(ROOT))
        from pipeline.fetch_reference import fetch_reference
    try:
        data = fetch_reference(url.strip(), name=name.strip() or None, model=model)
    except Exception as e:
        return f"Falló: {e}", list_references_df()
    dur = data.get("source_duration") or 0
    return (
        f"✓ {data['source_platform']} · {data.get('source_title', '?')} · "
        f"{dur}s · {len(data['picked_phrases'])} frases → {slugify_for_display(data['name'])}.json",
        list_references_df(),
    )


def slugify_for_display(s: str) -> str:
    return re.sub(r"[^\w-]", "_", s)[:60]


def list_references_df() -> pd.DataFrame:
    if not REFERENCES_DIR.exists():
        return pd.DataFrame([{"Archivo": "(ninguna)", "Nombre": "", "Origen": "", "Frases": ""}])
    rows = []
    for j in sorted(REFERENCES_DIR.glob("*.json")):
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
            rows.append({
                "Archivo": j.name,
                "Nombre": d.get("name", ""),
                "Origen": d.get("source_platform", d.get("source_url", "")) or "",
                "Frases": len(d.get("picked_phrases", [])),
            })
        except Exception:
            rows.append({"Archivo": j.name, "Nombre": "(ilegible)", "Origen": "", "Frases": ""})
    return pd.DataFrame(rows) if rows else pd.DataFrame([{"Archivo": "(ninguna)", "Nombre": "", "Origen": "", "Frases": ""}])


EMPTY_GUION = pd.DataFrame(columns=["#", "CRUDO", "TC", "FRASE", "COMENTARIOS"])


def reset_files(also_raws: bool, also_references: bool) -> list[str]:
    """Delete generated artifacts. Returns list of removed items."""
    removed = []
    dirs = [TRANSCRIPTS_DIR, FEATURES_DIR, ANALYSIS_DIR, PROXIES_DIR]
    if also_references:
        dirs.append(REFERENCES_DIR)
    for d in dirs:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name + "/")
    files = [
        CSV_MAIN, CSV_REFINED, CSV_SHORT, CSV_LONG,
        CSV_SHORT_REFINED, CSV_LONG_REFINED,
        XML_PREMIERE, XML_FCPXML,
        XML_SHORT_PREMIERE, XML_SHORT_FCPXML,
        XML_LONG_PREMIERE, XML_LONG_FCPXML,
        MP4_MAIN, MP4_SHORT, MP4_LONG,
        # archivos medium de corridas previas (ya no se generan, los limpiamos si existen)
        ROOT / "guion_medium.csv", ROOT / "guion_medium_refined.csv",
        ROOT / "primer_corte_medium.mp4",
        ROOT / "reel_medium_premiere.xml", ROOT / "reel_medium.fcpxml",
    ]
    for f in files:
        if f.exists():
            try:
                f.unlink()
                removed.append(f.name)
            except Exception:
                pass
    if also_raws:
        for pat in ("*.mov", "*.MOV", "*.mp4", "*.MP4", "*.m4v", "*.M4V"):
            for p in ROOT.glob(pat):
                if any(s in p.name for s in SKIP_PATTERNS):
                    continue
                try:
                    p.unlink()
                    removed.append(p.name)
                except Exception:
                    pass
    return removed


def reset_all(also_raws: bool, also_references: bool):
    """Delete files AND clear every visual UI component so the user starts from zero."""
    removed = reset_files(also_raws, also_references)
    log_msg = (
        f"Borrados {len(removed)} items:\n  " + "\n  ".join(sorted(removed))
        if removed else "Nada que borrar."
    )
    return (
        log_msg,                          # reset_log
        crudos_status_line(),             # crudos_status (markdown, one-line)
        crudos_status_df(),               # grid_crudos
        "",                               # ingest_log
        build_transcript_doc(),           # transcript_doc
        list_references_df(),             # ref_list
        "",                               # ref_status
        "",                               # analyze_log
        build_leitmotiv_panel(),          # leitmotiv_panel
        EMPTY_GUION,                      # grid_short_edit
        "",                               # regen_short_log
        None,                             # video_short_edit
        None, None,                       # xml_short_prem_f, xml_short_fcpxml_f
        EMPTY_GUION,                      # grid_long_edit
        "",                               # regen_long_log
        None,                             # video_long_edit
        None, None,                       # xml_long_prem_f, xml_long_fcpxml_f
    )


def save_api_key(provider: str, key: str) -> str:
    if not key.strip():
        return "Pegá una key."
    if not ENV_FILE.exists():
        ENV_FILE.touch()
    env_var = "GOOGLE_API_KEY" if provider == "Gemini" else "ANTHROPIC_API_KEY"
    set_key(str(ENV_FILE), env_var, key.strip())
    os.environ[env_var] = key.strip()
    return f"{env_var} guardada en .env"


def list_transcripts() -> list[str]:
    return sorted(p.stem for p in TRANSCRIPTS_DIR.glob("*.json"))


def show_transcript(name: str) -> str:
    if not name:
        return "Elegí un crudo."
    f = TRANSCRIPTS_DIR / f"{name}.json"
    if not f.exists():
        return f"No existe {f.name}"
    data = json.loads(f.read_text(encoding="utf-8"))
    out = [f"# {name}.mov — {data['duration']:.1f}s — {len(data['words'])} palabras\n"]
    for seg in data["segments"]:
        out.append(f"[{seg['start']:6.2f} → {seg['end']:6.2f}]  {seg['text']}")
    return "\n".join(out)


# ============================================================
# UI
# ============================================================

def build_ui():
    with gr.Blocks(title="Reel Calle Pipeline") as demo:
        gr.Markdown("# 🎬 Reel Calle — Pipeline asistido por Claude")
        gr.Markdown(f"`{ROOT}`")

        # ----------------------- TRANSCRIBIR -----------------------
        with gr.Tab("📼 Transcribir"):
            gr.Markdown(
                "Tu lista de crudos del proyecto. **Agregá** arrastrando al recuadro de abajo, "
                "**borrá** clickeando el 🗑 de cada fila, y apretá **Transcribir** para procesar "
                "los que falten. Borrar un crudo también limpia automáticamente los guiones y "
                "previews que lo referenciaban (sin llamar al LLM)."
            )
            with gr.Row():
                w_model = gr.Dropdown(
                    ["tiny", "base", "small", "medium", "large-v3"],
                    value="small",
                    label="Modelo Whisper",
                    scale=3,
                )
                transcribe_btn = gr.Button("▶ Transcribir", variant="primary", scale=1)
            grid_crudos = gr.Dataframe(
                value=crudos_status_df(),
                headers=CRUDOS_DF_COLUMNS,
                datatype=["str"] * len(CRUDOS_DF_COLUMNS),
                row_count=(1, "dynamic"),
                col_count=(len(CRUDOS_DF_COLUMNS), "fixed"),
                interactive=False,
                wrap=True,
                label="Crudos del proyecto",
            )
            upload = gr.File(
                file_count="multiple",
                label="+ Arrastrá acá para sumar crudos",
                file_types=["video"],
            )
            crudos_status = gr.Markdown(crudos_status_line())
            ingest_log = gr.Textbox(label="Log", lines=6, max_lines=20, interactive=False)

            gr.Markdown("---")
            gr.Markdown("### 📝 Guía de transcripción")
            gr.Markdown(
                "_Todo lo que se dijo en los crudos. Útil para rescatar frases que "
                "no entraron al video final. Se actualiza después de **Transcribir** y de **Analizar**._"
            )
            transcript_doc = gr.HTML(build_transcript_doc())

            upload.upload(
                on_ingest_files, [upload],
                [ingest_log, crudos_status, transcript_doc, grid_crudos],
            )
            transcribe_btn.click(
                on_transcribe, [w_model],
                [ingest_log, crudos_status, transcript_doc, grid_crudos],
            )

        # -------------------- GUION + GENERAR ---------------------
        with gr.Tab("🎬 Guion + Generar"):
            gr.Markdown(
                "Gemini analiza los transcripts, identifica el **leitmotiv** del reel y arma dos versiones: "
                "**Short** (~60s) y **Long** (~120s). Elegí cuál ver con el selector, editá la grilla y apretá "
                "Regenerar para rehacer el video + XML con tus cambios (sin gastar créditos)."
            )

            # Panel del leitmotiv detectado (read-only, se actualiza después de Analizar)
            leitmotiv_panel = gr.Markdown(build_leitmotiv_panel())

            with gr.Accordion("✏️ Declaraciones del editor (opcional — mejora precisión del análisis)", open=False):
                gr.Markdown(
                    "_Si declarás contexto + preguntas, el LLM **NO infiere el leitmotiv** — lo usa directo. "
                    "Baja el riesgo de que elija clips que no responden a la pregunta o se vaya por la tangente. "
                    "Dejá vacío para modo automático (legacy)._"
                )
                editor_context = gr.Textbox(
                    label="Contexto del video",
                    placeholder='Ej: "entrevistas en la puerta de la facultad a estudiantes universitarios sobre cómo consumen noticias"',
                    lines=2,
                )
                editor_q_primary = gr.Textbox(
                    label="Pregunta principal (eje del SHORT, arranque de ambas versiones)",
                    placeholder='Ej: "¿cómo se informan los jóvenes hoy?"',
                    lines=1,
                )
                editor_q_secondary = gr.Textbox(
                    label="Pregunta/s secundaria/s (ocupan 35-50% del LONG, no aparecen en SHORT)",
                    placeholder='Una por línea. Ej:\n"¿sabés detectar fake news?"\n"¿usás TV o solo redes?"',
                    lines=3,
                )

            with gr.Row():
                llm_model_pick = gr.Dropdown(
                    [
                        "claude-code",
                        "gemini-2.5-flash",
                        "gemini-2.5-flash-lite",
                        "gemini-2.0-flash-lite",
                        "gemini-2.0-flash",
                        "gemini-1.5-flash",
                        "gemini-1.5-flash-8b",
                        "claude-sonnet-4-5-20251022",
                        "claude-haiku-4-5",
                    ],
                    value="gemini-2.5-flash",
                    allow_custom_value=True,
                    label="Modelo / Provider",
                    scale=3,
                )
                analyze_btn = gr.Button(
                    "🤖 Analizar",
                    variant="primary", scale=1,
                )
            with gr.Row():
                analyze_refined_btn = gr.Button(
                    "🔬 Analizar con refinamiento extra (2× costo)",
                    variant="secondary", scale=1,
                )
                reorder_btn = gr.Button(
                    "🔀 Reordenar versiones (reusa pool, bajo costo)",
                    variant="secondary", scale=1,
                )
            rebuild_btn = gr.Button(
                "🔁 Regenerar ambos videos (sin gastar créditos)",
                variant="secondary",
            )
            gr.Markdown(
                "💡 *`claude-code` usa la sesión Claude Pro/Max del server (sin API). "
                "Los demás Gemini/Claude necesitan API key en Configuración.*"
            )
            analyze_log = gr.Textbox(label="Log", lines=8, interactive=False)

            gr.Markdown("---")
            version_pick = gr.Dropdown(
                ["Short (~60s)", "Long (~90s)"],
                value="Short (~60s)",
                label="Versión a ver / editar",
            )
            gr.Markdown(
                "💡 *Click cualquier celda para seleccionar la fila — vas a ver `► N` al lado del número. "
                "Los TCs son los word-boundaries exactos del transcript; el padding para que no se corten "
                "consonantes se aplica solo al buildear.*"
            )

            # ============ SHORT block (visible por default) ============
            with gr.Column(visible=True) as short_block:
                grid_short_edit = gr.Dataframe(
                    value=refresh_row_numbers(load_csv(CSV_SHORT_REFINED)),
                    headers=["#", "CRUDO", "TC", "FRASE", "COMENTARIOS"],
                    datatype=["str"] * 5,
                    row_count=(1, "dynamic"),
                    col_count=(5, "fixed"),
                    interactive=True, wrap=True,
                    label="Guion Short",
                )
                sel_row_short = gr.State(value=-1)
                undo_stack_short = gr.State(value=[])
                sel_row_short_lbl = gr.Markdown("*Fila seleccionada: ninguna*")
                with gr.Row():
                    ins_above_short = gr.Button("⬆ Insertar arriba", size="sm")
                    ins_below_short = gr.Button("⬇ Insertar abajo", size="sm")
                    del_row_short = gr.Button("🗑 Borrar fila", size="sm", variant="stop")
                    append_short = gr.Button("＋ Agregar al final", size="sm")
                    undo_short_btn = gr.Button("↶ Deshacer", size="sm")
                regen_short_btn = gr.Button(
                    "▶ Regenerar video + XML (Short)", variant="primary",
                )
                regen_short_log = gr.Textbox(label="Log", lines=4, interactive=False)
                with gr.Row():
                    with gr.Column(scale=1, min_width=320):
                        video_short_edit = gr.Video(
                            value=str(MP4_SHORT) if MP4_SHORT.exists() else None,
                            label="Preview Short", interactive=False,
                            height=500,
                        )
                    with gr.Column(scale=2):
                        pass  # espaciado para que el video quede a la izquierda
                with gr.Row():
                    xml_short_prem_f = gr.File(label="XML Premiere")
                    xml_short_fcpxml_f = gr.File(label="FCPXML (DaVinci)")
                with gr.Accordion("🔒 Clips congelados — short (avanzado)", open=False):
                    frozen_short_pick = gr.CheckboxGroup(
                        choices=get_clip_choices("short"), value=[],
                        label="Marcá clips que querés preservar al re-Analizar / Reordenar",
                    )
                    refresh_frozen_short = gr.Button("🔄 Refrescar lista", size="sm")
                    gr.Markdown(
                        "_Los clips marcados se pasan al LLM como obligatorios en el próximo Analizar/Reordenar._"
                    )

            # ============ LONG block (hidden por default) ============
            with gr.Column(visible=False) as long_block:
                grid_long_edit = gr.Dataframe(
                    value=refresh_row_numbers(load_csv(CSV_LONG_REFINED)),
                    headers=["#", "CRUDO", "TC", "FRASE", "COMENTARIOS"],
                    datatype=["str"] * 5,
                    row_count=(1, "dynamic"),
                    col_count=(5, "fixed"),
                    interactive=True, wrap=True,
                    label="Guion Long",
                )
                sel_row_long = gr.State(value=-1)
                undo_stack_long = gr.State(value=[])
                sel_row_long_lbl = gr.Markdown("*Fila seleccionada: ninguna*")
                with gr.Row():
                    ins_above_long = gr.Button("⬆ Insertar arriba", size="sm")
                    ins_below_long = gr.Button("⬇ Insertar abajo", size="sm")
                    del_row_long = gr.Button("🗑 Borrar fila", size="sm", variant="stop")
                    append_long = gr.Button("＋ Agregar al final", size="sm")
                    undo_long_btn = gr.Button("↶ Deshacer", size="sm")
                regen_long_btn = gr.Button(
                    "▶ Regenerar video + XML (Long)", variant="primary",
                )
                regen_long_log = gr.Textbox(label="Log", lines=4, interactive=False)
                with gr.Row():
                    with gr.Column(scale=1, min_width=320):
                        video_long_edit = gr.Video(
                            value=str(MP4_LONG) if MP4_LONG.exists() else None,
                            label="Preview Long", interactive=False,
                            height=500,
                        )
                    with gr.Column(scale=2):
                        pass
                with gr.Row():
                    xml_long_prem_f = gr.File(label="XML Premiere")
                    xml_long_fcpxml_f = gr.File(label="FCPXML (DaVinci)")
                with gr.Accordion("🔒 Clips congelados — long (avanzado)", open=False):
                    frozen_long_pick = gr.CheckboxGroup(
                        choices=get_clip_choices("long"), value=[],
                        label="Marcá clips que querés preservar al re-Analizar / Reordenar",
                    )
                    refresh_frozen_long = gr.Button("🔄 Refrescar lista", size="sm")
                    gr.Markdown(
                        "_Los clips marcados se pasan al LLM como obligatorios en el próximo Analizar/Reordenar._"
                    )

            # ============ Accordion compartido: Q-A tree + override qids ============
            with gr.Accordion("🔍 Q-A tree + leitmotiv_qids (avanzado · no gasta LLM)", open=False):
                gr.Markdown(
                    "Este panel muestra qué Q#s de cada crudo marcó el LLM como leitmotiv "
                    "(en verde). Si viste un clip mal descartado o faltante, podés overridear "
                    "los Q#s manualmente y re-validar sin llamar al LLM."
                )
                qa_tree_html = gr.HTML(build_qa_tree_html())
                qids_override_txt = gr.Textbox(
                    label="leitmotiv_qids override (formato: '1:1,2,3;7:1,2,3,4')",
                    placeholder="Vacío = usar los Q#s que declaró el LLM",
                    lines=2,
                )
                revalidate_btn = gr.Button(
                    "🔁 Re-validar con mis Q#s (no gasta LLM)",
                    variant="secondary",
                )
                revalidate_log = gr.Textbox(label="Log", lines=3, interactive=False)

            # toggle visibility via dropdown
            version_pick.change(
                lambda v: (
                    gr.update(visible="Short" in v),
                    gr.update(visible="Long" in v),
                ),
                [version_pick], [short_block, long_block],
            )

            # --- regenerate wiring ---
            regen_short_btn.click(
                lambda df: regenerate_version(df, "short"),
                [grid_short_edit],
                [grid_short_edit, video_short_edit, xml_short_prem_f, xml_short_fcpxml_f, regen_short_log],
            )
            regen_long_btn.click(
                lambda df: regenerate_version(df, "long"),
                [grid_long_edit],
                [grid_long_edit, video_long_edit, xml_long_prem_f, xml_long_fcpxml_f, regen_long_log],
            )

            # --- row-manipulation wiring (short) ---
            grid_short_edit.select(
                on_cell_select, [grid_short_edit],
                [sel_row_short, sel_row_short_lbl, grid_short_edit],
            )
            ins_above_short.click(
                lambda df, i, s: do_insert_row(df, i, "above", s),
                [grid_short_edit, sel_row_short, undo_stack_short],
                [grid_short_edit, undo_stack_short, sel_row_short, sel_row_short_lbl],
            )
            ins_below_short.click(
                lambda df, i, s: do_insert_row(df, i, "below", s),
                [grid_short_edit, sel_row_short, undo_stack_short],
                [grid_short_edit, undo_stack_short, sel_row_short, sel_row_short_lbl],
            )
            del_row_short.click(
                do_delete_row,
                [grid_short_edit, sel_row_short, undo_stack_short],
                [grid_short_edit, undo_stack_short, sel_row_short, sel_row_short_lbl],
            )
            append_short.click(
                do_append_row,
                [grid_short_edit, undo_stack_short],
                [grid_short_edit, undo_stack_short, sel_row_short, sel_row_short_lbl],
            )
            undo_short_btn.click(
                do_undo,
                [grid_short_edit, undo_stack_short],
                [grid_short_edit, undo_stack_short, sel_row_short_lbl],
            )

            # --- row-manipulation wiring (long) ---
            grid_long_edit.select(
                on_cell_select, [grid_long_edit],
                [sel_row_long, sel_row_long_lbl, grid_long_edit],
            )
            ins_above_long.click(
                lambda df, i, s: do_insert_row(df, i, "above", s),
                [grid_long_edit, sel_row_long, undo_stack_long],
                [grid_long_edit, undo_stack_long, sel_row_long, sel_row_long_lbl],
            )
            ins_below_long.click(
                lambda df, i, s: do_insert_row(df, i, "below", s),
                [grid_long_edit, sel_row_long, undo_stack_long],
                [grid_long_edit, undo_stack_long, sel_row_long, sel_row_long_lbl],
            )
            del_row_long.click(
                do_delete_row,
                [grid_long_edit, sel_row_long, undo_stack_long],
                [grid_long_edit, undo_stack_long, sel_row_long, sel_row_long_lbl],
            )
            append_long.click(
                do_append_row,
                [grid_long_edit, undo_stack_long],
                [grid_long_edit, undo_stack_long, sel_row_long, sel_row_long_lbl],
            )
            undo_long_btn.click(
                do_undo,
                [grid_long_edit, undo_stack_long],
                [grid_long_edit, undo_stack_long, sel_row_long_lbl],
            )

        # ---------------------- REFERENCIAS -----------------------
        with gr.Tab("🎞️ Referencias"):
            gr.Markdown(
                "Pegá el **link de un reel** (Instagram, TikTok, YouTube Shorts) que te haya gustado. "
                "El sistema lo descarga, transcribe y usa como ejemplo de estilo cuando armás el guion. "
                "Cuantas más referencias cargues, más parecido al estilo que te gusta va a proponer el LLM."
            )

            with gr.Row():
                ref_url = gr.Textbox(
                    label="URL del reel",
                    placeholder="https://www.instagram.com/reel/... · https://www.tiktok.com/@... · https://youtube.com/shorts/...",
                    scale=4,
                )
                ref_name_in = gr.Textbox(label="Nombre (opcional)", placeholder="auto del título", scale=2)
                ref_model = gr.Dropdown(["tiny", "base", "small"], value="small", label="Whisper", scale=1)
            fetch_btn = gr.Button("⬇ Descargar + transcribir", variant="primary")
            ref_status = gr.Textbox(label="Estado", interactive=False)
            ref_list = gr.Dataframe(
                list_references_df(),
                interactive=False,
                label="Referencias cargadas",
                wrap=True,
            )

            with gr.Accordion("O pegá frases manualmente (modo avanzado)", open=False):
                ref_name_manual = gr.Textbox(label="Nombre", placeholder="mi_reel")
                ref_phrases = gr.Textbox(
                    label="Frases (una por línea)",
                    lines=6,
                    placeholder='Solo por Instagram\nYouTube quizás\n...',
                )
                save_ref_btn = gr.Button("💾 Guardar manual")

            fetch_btn.click(
                on_fetch_reference_url,
                [ref_url, ref_name_in, ref_model],
                [ref_status, ref_list],
            )
            save_ref_btn.click(
                on_upload_reference,
                [ref_name_manual, ref_phrases],
                [ref_status, ref_list],
            )

        # --------------------- CONFIGURACIÓN ----------------------
        with gr.Tab("⚙️ Configuración"):
            gr.Markdown("### API Key del LLM")
            gemini_ok = "✓" if (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")) else "—"
            claude_ok = "✓" if os.environ.get("ANTHROPIC_API_KEY") else "—"
            gr.Markdown(
                f"Gemini: **{gemini_ok}** · Claude: **{claude_ok}**\n\n"
                "Key Gemini gratis: https://aistudio.google.com/apikey"
            )
            provider_pick = gr.Dropdown(["Gemini", "Claude"], value="Gemini", label="Proveedor")
            api_key_in = gr.Textbox(label="API key", type="password", placeholder="AIza... o sk-ant-...")
            save_key_btn = gr.Button("💾 Guardar en .env", variant="primary")
            key_status = gr.Textbox(label="Estado", interactive=False)
            save_key_btn.click(save_api_key, [provider_pick, api_key_in], [key_status])

            gr.Markdown("---")
            gr.Markdown("### 🗂 Historial de runs")
            gr.Markdown(
                "Cada vez que apretás Analizar, se guarda una copia de `highlights.json`. "
                "Acá podés restaurar un run previo sin volver a analizar."
            )
            with gr.Row():
                history_pick = gr.Dropdown(
                    choices=list_history_runs(),
                    label="Runs guardados (últimos 20)",
                    scale=4,
                    allow_custom_value=False,
                )
                refresh_history_btn = gr.Button("🔄 Refrescar", size="sm", scale=1)
            with gr.Row():
                restore_run_btn = gr.Button("🔁 Restaurar este run", variant="primary", scale=2)
                clear_history_btn = gr.Button("🗑 Limpiar historial", variant="stop", scale=1)
            history_log = gr.Textbox(label="Log", lines=3, interactive=False)

            gr.Markdown("---")
            gr.Markdown("### 🗑️ Reset del proyecto")
            gr.Markdown(
                "Borra transcripts, features, análisis, proxies, guiones y previews. "
                "Útil antes de arrancar un proyecto nuevo."
            )
            with gr.Row():
                reset_raws = gr.Checkbox(False, label="También borrar los videos crudos (.mov/.mp4)")
                reset_refs = gr.Checkbox(False, label="También borrar referencias")
            reset_btn = gr.Button("🗑️ Resetear proyecto", variant="stop")
            reset_log = gr.Textbox(label="Log", lines=8, interactive=False)

        # ========== Wiring global (al final para ver todos los componentes) ==========

        # Outputs de on_analyze / on_rebuild_only — ver _post_analyze_outputs()
        _analyze_outputs = [
            analyze_log,
            leitmotiv_panel,
            grid_short_edit, video_short_edit, xml_short_prem_f, xml_short_fcpxml_f,
            grid_long_edit,  video_long_edit,  xml_long_prem_f,  xml_long_fcpxml_f,
            transcript_doc,
        ]
        analyze_btn.click(
            on_analyze,
            [llm_model_pick, frozen_short_pick, frozen_long_pick,
             editor_context, editor_q_primary, editor_q_secondary],
            _analyze_outputs,
        )
        analyze_refined_btn.click(
            on_analyze_refined,
            [llm_model_pick, frozen_short_pick, frozen_long_pick,
             editor_context, editor_q_primary, editor_q_secondary],
            _analyze_outputs,
        )
        reorder_btn.click(
            on_reorder_only,
            [llm_model_pick, frozen_short_pick, frozen_long_pick],
            _analyze_outputs,
        )
        rebuild_btn.click(on_rebuild_only, [], _analyze_outputs)

        # Refrescar listas de congelados (toma los clip_ids actuales de highlights.json)
        refresh_frozen_short.click(
            lambda: gr.update(choices=get_clip_choices("short"), value=[]),
            [], [frozen_short_pick],
        )
        refresh_frozen_long.click(
            lambda: gr.update(choices=get_clip_choices("long"), value=[]),
            [], [frozen_long_pick],
        )

        # Historial de runs
        refresh_history_btn.click(
            lambda: gr.update(choices=list_history_runs()),
            [], [history_pick],
        )
        restore_run_btn.click(on_restore_run, [history_pick], _analyze_outputs)
        clear_history_btn.click(on_clear_history, [], [history_log])

        # Re-validar con Q#s override (sin LLM)
        def _on_revalidate_with_qids(qids_text, frozen_s, frozen_l):
            from pipeline.analyze import _parse_use_qids
            qids = _parse_use_qids(qids_text or "")
            return on_revalidate_qids(
                qids_override=qids,
                frozen_short=frozen_s or None,
                frozen_long=frozen_l or None,
            )
        revalidate_btn.click(
            _on_revalidate_with_qids,
            [qids_override_txt, frozen_short_pick, frozen_long_pick],
            _analyze_outputs,
        )
        # Mostrar también en su propio log
        revalidate_btn.click(
            lambda: "Re-validación iniciada (sin LLM).",
            [], [revalidate_log],
        )

        # Reset wiring
        reset_btn.click(
            reset_all,
            inputs=[reset_raws, reset_refs],
            outputs=[
                reset_log,
                crudos_status, grid_crudos, ingest_log, transcript_doc,
                ref_list, ref_status,
                analyze_log,
                leitmotiv_panel,
                grid_short_edit, regen_short_log, video_short_edit,
                xml_short_prem_f, xml_short_fcpxml_f,
                grid_long_edit, regen_long_log, video_long_edit,
                xml_long_prem_f, xml_long_fcpxml_f,
            ],
        )

        # Borrado de crudos desde la grilla del tab Transcribir
        grid_crudos.select(
            on_delete_crudo,
            inputs=[grid_crudos],
            outputs=[
                ingest_log,
                crudos_status,
                grid_crudos,
                transcript_doc,
                leitmotiv_panel,
                grid_short_edit, video_short_edit, xml_short_prem_f, xml_short_fcpxml_f,
                grid_long_edit,  video_long_edit,  xml_long_prem_f,  xml_long_fcpxml_f,
            ],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)

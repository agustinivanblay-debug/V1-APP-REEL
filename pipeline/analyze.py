"""
Llama a Claude Sonnet 4.5 con:
  - todos los transcripts (word-level → colapsados a segmentos)
  - features por crudo (pausas, word count, etc.)
  - referencias opcionales (reels previos del usuario, tab "Referencias")
  - preset (CALLE.json)

Claude devuelve un JSON con un pool de highlights + dos versiones (short / long).

Output:
  analysis/highlights.json       — pool completo con score + razón
  guion_short.csv                — versión 60s lista para editar
  guion_long.csv                 — versión 120s lista para editar

Usage:
    python pipeline/analyze.py [--preset CALLE] [--model claude-sonnet-4-5]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = ROOT / "transcripts"
FEATURES_DIR = ROOT / "features"
PRESETS_DIR = ROOT / "pipeline" / "presets"
REFERENCES_DIR = ROOT / "references"
ANALYSIS_DIR = ROOT / "analysis"


def load_preset(name: str) -> dict:
    f = PRESETS_DIR / f"{name}.json"
    if not f.exists():
        raise SystemExit(f"Preset no encontrado: {f}")
    return json.loads(f.read_text(encoding="utf-8"))


def load_all_transcripts() -> dict:
    out = {}
    for j in TRANSCRIPTS_DIR.glob("*.json"):
        out[j.stem] = json.loads(j.read_text(encoding="utf-8"))
    return out


def load_all_features() -> dict:
    out = {}
    if FEATURES_DIR.exists():
        for j in FEATURES_DIR.glob("*.json"):
            out[j.stem] = json.loads(j.read_text(encoding="utf-8"))
    return out


def load_references() -> list[dict]:
    """Optional. Each ref is a {transcript, picked_phrases} JSON file in references/."""
    refs = []
    if REFERENCES_DIR.exists():
        for j in sorted(REFERENCES_DIR.glob("*.json")):
            try:
                refs.append(json.loads(j.read_text(encoding="utf-8")))
            except Exception as e:
                print(f"[warn] ref {j.name} ilegible: {e}", file=sys.stderr)
    return refs


def extract_questions(transcripts: dict, min_duration: float = 1.2) -> list[dict]:
    """Detecta segmentos interrogativos en todos los transcripts.
    Heurística: termina en '?' o arranca con '¿', y dura al menos `min_duration`s
    (filtro anti-muletilla tipo '¿Estoy?', '¿Por ejemplo?'). Ordenada por (crudo, start)."""
    out = []
    for crudo, t in transcripts.items():
        for seg in t.get("segments", []):
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            start, end = float(seg["start"]), float(seg["end"])
            if (end - start) < min_duration:
                continue
            if text.endswith("?") or text.startswith("¿"):
                out.append({
                    "crudo": crudo,
                    "start": start,
                    "end": end,
                    "text": text,
                })
    out.sort(key=lambda q: (q["crudo"], q["start"]))
    return out


def parse_question_spec(s: str) -> dict | None:
    """Parse 'crudo|start|end' → dict. None si malformado o vacío."""
    if not s:
        return None
    parts = s.split("|")
    if len(parts) != 3:
        return None
    try:
        return {"crudo": parts[0], "start": float(parts[1]), "end": float(parts[2])}
    except ValueError:
        return None


def resolve_question(spec: dict | None, all_qs: list[dict], tol: float = 0.5) -> dict | None:
    """Busca el question dict completo (con text) en all_qs que matchee el spec."""
    if not spec:
        return None
    for q in all_qs:
        if (q["crudo"] == spec["crudo"]
                and abs(q["start"] - spec["start"]) < tol
                and abs(q["end"] - spec["end"]) < tol):
            return q
    return None


def _sanitize_crudo_for_id(crudo: str) -> str:
    """Crudo name → ID-safe string. '1' → '1', 'CLIP A' → 'CLIP_A'."""
    import re as _re
    return _re.sub(r"[^A-Za-z0-9]+", "_", crudo).strip("_")


def _segment_id(crudo: str, idx: int) -> str:
    """Formato estable de ID de segmento: 's<crudo>_<idx>' con idx zero-padded a 3 dígitos."""
    return f"s{_sanitize_crudo_for_id(crudo)}_{idx:03d}"


def build_segment_index(transcripts: dict) -> dict[str, dict]:
    """Construye {segment_id: {crudo, idx, start, end, text}} para todos los segmentos.
    Usado para resolver segment_ids que devuelve el LLM en los highlights."""
    index = {}
    for crudo, t in transcripts.items():
        for i, seg in enumerate(t.get("segments", [])):
            sid = _segment_id(crudo, i)
            index[sid] = {
                "crudo": crudo,
                "idx": i,
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "text": (seg.get("text") or "").strip(),
            }
    return index


def _seg_is_interrogative(seg: dict) -> bool:
    """Heurística: el segmento es pregunta del entrevistador."""
    t = (seg.get("text") or "").strip()
    return t.startswith("¿") or t.endswith("?")


def detect_clean_question_crudos(transcripts: dict,
                                  max_duration: float = 60.0,
                                  min_q_count: int = 2) -> set[str]:
    """Identifica crudos 'hook-candidatos': cortos (<60s) con al menos 2 preguntas
    del entrevistador. Típicamente el entrevistador está ensayando la pregunta ideal
    o grabando la intro del reel — tienen las versiones más limpias y cortas.
    Se le avisa al LLM para que priorice ese crudo al elegir el hook."""
    out = set()
    for crudo, t in transcripts.items():
        segs = t.get("segments", [])
        if not segs:
            continue
        duration = float(t.get("duration", 0))
        if duration == 0 or duration > max_duration:
            continue
        n_interrogative = sum(1 for s in segs if _seg_is_interrogative(s))
        if n_interrogative >= min_q_count:
            out.add(crudo)
    return out


def build_qa_map(transcripts: dict) -> dict[str, dict[int, int]]:
    """Por cada crudo, devuelve {idx_segmento → Q#N}.
    Q#N es el número de cluster de preguntas (empieza en 1). Todas las respuestas que
    siguen a un cluster comparten ese Q#. Los mismos segmentos de preguntas también
    mapean a su propio Q# (son parte del cluster). Segmentos al principio sin pregunta
    previa (arranque-intro) quedan con Q# = 0."""
    out = {}
    for crudo, t in transcripts.items():
        segments = t.get("segments", [])
        mapping = {}
        current_q = 0
        prev_was_q = False
        for i, seg in enumerate(segments):
            is_q = _seg_is_interrogative(seg)
            if is_q and not prev_was_q:
                # arranque de nuevo cluster
                current_q += 1
            mapping[i] = current_q
            prev_was_q = is_q
        out[crudo] = mapping
    return out


def render_crudo_qa_tree(crudo_name: str, transcript: dict, features: dict,
                          is_hook_candidate: bool = False) -> list[str]:
    """Renderiza un crudo en formato Q-A tree: preguntas del entrevistador con sus
    respuestas agrupadas debajo. Hace EXPLÍCITA la relación Q→A para que el LLM no
    confunda a qué pregunta responde cada answer.

    Si `is_hook_candidate=True`, el header muestra un tag '🎙 candidato hook-limpio'.
    Los 'answers' de crudos hook-limpio son típicamente TOMAS FALSAS del entrevistador
    armando el set ('Va, dale', 'Miro así para acá', etc.) — NO son respuestas del
    entrevistado. Por eso, en crudos hook-limpio NO renderizamos los A; solo las
    preguntas + un aviso. Las opciones de hook ya están listadas en la sección
    destacada al principio del prompt."""
    segments = transcript.get("segments", [])
    feat_segs = {(s["start"], s["end"]): s for s in features.get("segments", [])}
    lines = []
    duration = transcript.get("duration", 0)
    header = f"### CRUDO: {crudo_name}  (duración {duration:.1f}s"
    if is_hook_candidate and segments:
        n_interr = sum(1 for s in segments if _seg_is_interrogative(s))
        ratio_pct = int(round(100 * n_interr / len(segments)))
        header += f" · {ratio_pct}% preguntas · 🎙 candidato hook-limpio"
    header += ")"
    lines.append(header)

    if is_hook_candidate:
        lines.append("  ⚠️ Este crudo es hook-limpio: el entrevistador ensayando. Sus 'answers'")
        lines.append("     son tomas falsas del set (no son respuestas del entrevistado). NO los")
        lines.append("     uses como answers. Las preguntas y framings útiles ya están listadas")
        lines.append("     en la sección '🎙 CRUDOS HOOK-LIMPIO' al principio — usá esas.")
        return lines

    i = 0
    cluster_num = 0
    while i < len(segments):
        # juntar cluster de preguntas consecutivas (interviewer a veces encadena 2-3)
        q_cluster = []
        while i < len(segments) and _seg_is_interrogative(segments[i]):
            q_cluster.append((i, segments[i]))
            i += 1

        if q_cluster:
            cluster_num += 1
            lines.append(f"  ─── pregunta #{cluster_num}:")
            for idx, seg in q_cluster:
                sid = _segment_id(crudo_name, idx)
                lines.append(f"    [{sid}] (Q)  {seg['text'].strip()}")

        # juntar respuestas que vienen después, hasta la siguiente pregunta
        a_cluster = []
        while i < len(segments) and not _seg_is_interrogative(segments[i]):
            a_cluster.append((i, segments[i]))
            i += 1

        if a_cluster:
            tag = f"(A→Q#{cluster_num})" if cluster_num > 0 else "(A-intro, sin Q previa)"
            for idx, seg in a_cluster:
                sid = _segment_id(crudo_name, idx)
                feat = feat_segs.get((seg["start"], seg["end"]), {})
                flags = []
                if feat.get("is_short_phrase"):
                    flags.append("short")
                if feat.get("pause_before_s", 0) > 0.8:
                    flags.append(f"pause-before={feat['pause_before_s']:.1f}s")
                if feat.get("pause_after_s", 0) > 0.8:
                    flags.append(f"pause-after={feat['pause_after_s']:.1f}s")
                flag_str = f"  ({', '.join(flags)})" if flags else ""
                lines.append(f"      → [{sid}] {tag}  {seg['text'].strip()}{flag_str}")
    return lines


_STOPWORDS_ES = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a",
    "en", "y", "o", "u", "e", "que", "como", "donde", "cuando", "por", "para",
    "con", "sin", "sobre", "entre", "tras", "desde", "hasta", "hacia",
    "es", "son", "soy", "eres", "sos", "esta", "estan", "ser", "estar", "se",
    "me", "te", "le", "les", "nos", "os", "vos", "tu", "mi", "mis", "tus", "sus",
    "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas",
    "ustedes", "nosotros", "vosotros", "el", "ella", "ellos", "ellas", "yo",
    "si", "no", "lo", "da", "bueno", "ah", "eh", "ya", "hay", "pero", "muy",
    "mas", "menos", "tambien", "solo", "fue", "va", "van", "ver", "viste",
}


def _normalize_text(s: str) -> str:
    import unicodedata
    if not s:
        return ""
    t = s.lower()
    t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    for ch in "¿?¡!,.:;\"'()[]{}—–-":
        t = t.replace(ch, " ")
    return t


def _tokenize_question(text: str) -> set[str]:
    """Tokens significativos (lowercase, sin acentos, sin puntuación, sin stopwords)
    con stemming trivial de sufijos de conjugación ES para capturar variantes
    ('consumen'→'consum', 'informar'→'inform')."""
    t = _normalize_text(text)
    words = t.split()
    out: set[str] = set()
    for w in words:
        if not w or w in _STOPWORDS_ES or len(w) <= 2:
            continue
        # stem muy conservador: recortar sufijos verbales comunes
        stem = w
        for suf in ("arse", "erse", "irse", "amos", "emos", "imos",
                    "ando", "endo", "ados", "idos", "aron", "ieron",
                    "aste", "iste", "aria", "eria", "iria",
                    "aba", "ia", "abas", "ias",
                    "ar", "er", "ir", "as", "an", "es", "en", "os", "as", "a", "o", "e"):
            if stem.endswith(suf) and len(stem) - len(suf) >= 4:
                stem = stem[: -len(suf)]
                break
        out.add(stem)
    return out


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def find_hook_candidates_for_editor_question(
    editor_q_primary: str,
    transcripts: dict,
    hook_candidates: set[str],
    top_n: int = 8,
) -> list[dict]:
    """Preguntas del entrevistador más similares textualmente a la declarada por el editor.
    Ordenadas por similitud + bonus de crudos hook-limpio."""
    q = (editor_q_primary or "").strip()
    if not q:
        return []
    target_tokens = _tokenize_question(q)
    if not target_tokens:
        return []
    # Framings son candidatos válidos aunque el transcript no tenga "?" — Whisper a veces omite.
    FRAMING_KWS = ("estamos preguntando", "nos vinimos", "les preguntamos",
                   "vamos a preguntar", "les vamos a preguntar", "preguntarles")
    matches = []
    for name, t in transcripts.items():
        is_hook_clean = name in hook_candidates
        segs = t.get("segments", [])
        for i, s in enumerate(segs):
            text = (s.get("text") or "").strip()
            if not text:
                continue
            is_q = _seg_is_interrogative(s)
            is_framing = (not is_q) and any(k in text.lower() for k in FRAMING_KWS)
            if not (is_q or is_framing):
                continue
            sim = _jaccard(target_tokens, _tokenize_question(text))
            if sim <= 0:
                continue
            dur = float(s.get("end", 0)) - float(s.get("start", 0))
            matches.append({
                "crudo": name,
                "seg_idx": i,
                "segment_id": _segment_id(name, i),
                "text": text,
                "duration": dur,
                "sim": sim,
                "is_hook_clean": is_hook_clean,
                "is_framing": is_framing,
            })
    matches.sort(key=lambda m: (-(m["sim"] + (0.25 if m["is_hook_clean"] else 0)),
                                 m["duration"]))
    return matches[:top_n]


def build_user_prompt(
    transcripts: dict,
    features: dict,
    references: list[dict],
    preset: dict,
    primary: dict | None = None,
    secondaries: list[dict] | None = None,
    editor_context: str = "",
    editor_q_primary: str = "",
    editor_q_secondary: str = "",
) -> str:
    """Compact summary of material for the LLM."""
    secondaries = secondaries or []
    lines = []
    lines.append("=" * 60)
    lines.append(f"PRESET: {preset['name']} — {preset['description']}")
    lines.append("=" * 60)
    lines.append("")
    lines.append("## Versiones a producir")
    for vname, v in preset["versions"].items():
        lines.append(f"- {vname}: target {v['duration_target_s']}s (rango {v['duration_min_s']}-{v['duration_max_s']}s), ~{v['clips_target']} clips. {v['description']}")
    lines.append("")
    lines.append("Las reglas duras, el proceso de razonamiento de 5 pasos y el schema JSON están en el system prompt. Respetalos.")
    lines.append("")

    # Declaraciones del editor (override directo, no se infiere)
    editor_q_secondaries = [q.strip() for q in (editor_q_secondary or "").splitlines() if q.strip()]
    if editor_context.strip() or editor_q_primary.strip() or editor_q_secondaries:
        lines.append("=" * 60)
        lines.append("## ⚠️ DECLARACIONES DEL EDITOR (USAR DIRECTO — NO INFERIR LEITMOTIV)")
        lines.append("=" * 60)
        lines.append("")
        if editor_context.strip():
            lines.append(f"**CONTEXTO DEL VIDEO**: {editor_context.strip()}")
            lines.append("")
        if editor_q_primary.strip():
            lines.append(f"**PREGUNTA PRINCIPAL** (eje del SHORT, arranque de AMBAS versiones):")
            lines.append(f"  → {editor_q_primary.strip()}")
            lines.append("")
        if editor_q_secondaries:
            lines.append("**PREGUNTAS SECUNDARIAS** (ocupan 35-50% del LONG, NO aparecen en SHORT):")
            for q in editor_q_secondaries:
                lines.append(f"  → {q}")
            lines.append("")
        lines.append("Estas declaraciones son input del productor. USALAS DIRECTO:")
        lines.append("- El campo `leitmotiv` del JSON debe reflejar el CONTEXTO DEL VIDEO, no una versión abstracta/filosófica.")
        lines.append("- El SHORT gira alrededor de la PREGUNTA PRINCIPAL: hook + answers que respondan esa pregunta + close. Nada de preguntas secundarias en el short.")
        lines.append("- El LONG arranca con la PREGUNTA PRINCIPAL (50-65% del tiempo) y dedica 35-50% a las SECUNDARIAS en la segunda mitad.")
        lines.append("- Cada answer debe responder DIRECTAMENTE a una de estas preguntas declaradas. Si un clip temáticamente encaja pero no responde a ninguna de estas preguntas, afuera.")
        lines.append("- En `leitmotiv_qids_by_crudo`, marcá los Q# de cada crudo que respondan a la pregunta principal o secundarias declaradas acá — no a una interpretación tuya del tema.")
        lines.append("")

    if references:
        lines.append("## Referencias (SOLO para tono, duración de respuestas y estilo de cierre)")
        lines.append("NO modifica la estructura del reel ni qué preguntas incluir.")
        for i, ref in enumerate(references, 1):
            lines.append(f"### Referencia {i}: {ref.get('name', 'sin nombre')}")
            for p in ref.get("picked_phrases", []):
                lines.append(f"  · \"{p}\"")
        lines.append("")

    hook_candidates = detect_clean_question_crudos(transcripts)

    # Si el editor declaró pregunta principal, listar matches textuales priorizados.
    if editor_q_primary.strip():
        hook_matches = find_hook_candidates_for_editor_question(
            editor_q_primary.strip(), transcripts, hook_candidates, top_n=8
        )
        if hook_matches:
            lines.append("=" * 60)
            lines.append("## 🎯 CANDIDATOS DE HOOK — MATCHES DE LA PREGUNTA PRINCIPAL DECLARADA")
            lines.append("=" * 60)
            lines.append("")
            lines.append(f"El editor declaró: \"{editor_q_primary.strip()}\"")
            lines.append("")
            lines.append("Estas son las preguntas del entrevistador más cercanas (textualmente).")
            lines.append("**El hook debe salir de esta lista O de un equivalente semántico del transcript.**")
            lines.append("Prioridad: 🎙 hook-limpio > normal. Dentro del mismo tipo: más corto y directo > más largo.")
            lines.append("")
            for m in hook_matches:
                tag = "🎙 HOOK-LIMPIO" if m["is_hook_clean"] else "             "
                lines.append(f"  - [{m['segment_id']}] {tag}  ({m['duration']:.1f}s · sim={m['sim']:.2f})  \"{m['text']}\"")
            lines.append("")
            lines.append("**Si ninguna calza literal, buscá EQUIVALENTES SEMÁNTICOS en el Q-A tree de abajo.**")
            lines.append("Ejemplos de equivalencia: \"consumir noticias\" ≈ \"informarse\" ≈ \"seguir noticias\" ≈ \"mirar noticias\".")
            lines.append("\"¿hacés X?\" ≈ \"¿sos de X?\" ≈ \"¿solés X?\".")
            lines.append("La pregunta del editor define la INTENCIÓN, no las palabras exactas.")
            lines.append("")

    # Sección destacada AL PRINCIPIO listando las preguntas-hook disponibles en
    # crudos hook-limpio. El LLM tiende a ignorar el tag enterrado en el medio
    # del prompt — acá le damos las opciones concretas en bandeja.
    if hook_candidates:
        lines.append("=" * 60)
        lines.append("## 🎙 CRUDOS HOOK-LIMPIO (USAR PARA ELEGIR EL HOOK)")
        lines.append("=" * 60)
        lines.append("")
        lines.append("Estos crudos son CORTOS con el entrevistador ensayando la pregunta ideal.")
        lines.append("Son la PRIMERA ELECCIÓN para el hook — tienen audio limpio, preguntas pulidas.")
        lines.append("")
        for name in sorted(hook_candidates):
            t = transcripts[name]
            segs = t.get("segments", [])
            lines.append(f"### Crudo {name} ({t.get('duration', 0):.1f}s)")
            q_options = []
            framing_options = []
            for i, s in enumerate(segs):
                text = (s.get("text") or "").strip()
                if not text:
                    continue
                dur = float(s.get("end", 0)) - float(s.get("start", 0))
                sid = _segment_id(name, i)
                if _seg_is_interrogative(s):
                    q_options.append(f"  - [{sid}] ({dur:.1f}s) \"{text}\"")
                elif any(kw in text.lower() for kw in ("estamos preguntando", "nos vinimos", "les preguntamos", "vamos a preguntar", "les vamos a preguntar", "preguntarles")):
                    framing_options.append(f"  - [{sid}] ({dur:.1f}s) \"{text}\"")
            if q_options:
                lines.append("  Preguntas disponibles (candidatas a hook short <3s):")
                lines.extend(q_options)
            if framing_options:
                lines.append("  Frases de framing (candidatas a hook long con setup):")
                lines.extend(framing_options)
            lines.append("")
        lines.append("")

    lines.append("## Material crudo — formato Q-A tree")
    lines.append("")
    lines.append("Cada crudo muestra sus segmentos AGRUPADOS por pares pregunta-respuesta:")
    lines.append("  `─── pregunta #N:` abre un cluster de preguntas del entrevistador (Q)")
    lines.append("  `  → [sX_NNN] (A→Q#N)` son respuestas que responden a esa pregunta")
    lines.append("")
    lines.append("Los crudos con tag `🎙 candidato hook-limpio` arriba fueron detallados en la sección")
    lines.append("anterior. El resto son crudos con entrevistas reales — de ahí salen los answers y close.")
    lines.append("")
    lines.append("Al armar highlights devolvé `segment_ids: [\"sX_NNN\", ...]`. NO inventes start/end numéricos.")
    lines.append("Los flags entre paréntesis (pause-before, pause-after, short) son features de audio auxiliares.")
    lines.append("")
    # Orden: hook-candidates primero, después el resto. Así el LLM siempre ve primero
    # el crudo del cual saca el hook.
    crudos_ordered = sorted(hook_candidates) + [c for c in sorted(transcripts) if c not in hook_candidates]
    for name in crudos_ordered:
        lines.extend(render_crudo_qa_tree(
            name, transcripts[name], features.get(name, {}),
            is_hook_candidate=(name in hook_candidates),
        ))
        lines.append("")

    if primary:
        lines.append("=" * 60)
        lines.append("## ⚠️ PREGUNTA PRINCIPAL FORZADA POR EL USUARIO (override del análisis automático)")
        lines.append("")
        lines.append("El usuario ya eligió qué clip debe ser el hook. Usá EXACTAMENTE este clip:")
        lines.append(f"  CRUDO: {primary['crudo']}")
        lines.append(f"  TC: [{primary['start']:.2f} → {primary['end']:.2f}]")
        lines.append(f"  TEXTO: \"{primary['text']}\"")
        lines.append("")
        lines.append("En hook_rationale aclarar que el hook fue seleccionado manualmente.")
        if secondaries:
            lines.append("")
            lines.append("Preguntas secundarias (solo en long):")
            for i, sec in enumerate(secondaries, start=2):
                lines.append(f"  CRUDO {sec['crudo']}, [{sec['start']:.2f} → {sec['end']:.2f}] \"{sec['text']}\"")
        lines.append("")
        lines.append("=" * 60)
    lines.append("Ahora armá el JSON siguiendo los 5 pasos del system prompt: triage → Q#s del leitmotiv → clips de oro → orden por ritmo → self-review.")
    lines.append("Respondé SOLO el JSON, sin texto adicional, sin markdown fences.")
    return "\n".join(lines)


# fallback chain: orden de intento si el primero se queda sin cuota (429)
GEMINI_FALLBACK_CHAIN = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-flash-8b",
]


def is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "resource_exhausted" in msg or "quota" in msg or "rate" in msg


def is_transient_error(exc: Exception) -> bool:
    """503 UNAVAILABLE, 500, overloaded, high demand — no es cuota, es servidor saturado."""
    msg = str(exc).lower()
    return (
        "503" in msg or "500" in msg or "502" in msg or "504" in msg
        or "unavailable" in msg or "overloaded" in msg
        or "high demand" in msg or "temporarily" in msg
        or "internal" in msg
    )


def call_llm(preset: dict, user_prompt: str, model: str) -> dict:
    import time as _time
    provider = preset.get("llm_provider", "gemini").lower()
    if provider == "gemini":
        # cadena: modelo pedido + resto como fallback
        models = [model] + [m for m in GEMINI_FALLBACK_CHAIN if m != model]
        last_err = None
        for i, m in enumerate(models):
            # reintento corto sobre 503 ANTES de saltar al siguiente modelo
            for attempt in range(3):
                try:
                    if i > 0 and attempt == 0:
                        print(f"[analyze] fallback → {m}")
                    elif attempt > 0:
                        print(f"[analyze] {m}: reintento {attempt}/2 tras error transitorio...")
                    return _call_gemini(preset, user_prompt, m)
                except Exception as e:
                    last_err = e
                    if is_quota_error(e):
                        print(f"[analyze] {m}: cuota agotada, salto al siguiente modelo")
                        break  # romper reintentos, ir al siguiente modelo
                    if is_transient_error(e):
                        if attempt < 2:
                            _time.sleep(2 + attempt * 3)  # 2s, 5s
                            continue
                        print(f"[analyze] {m}: servidor saturado tras 3 intentos, salto al siguiente modelo")
                        break
                    raise  # otros errores: subir
        raise SystemExit(
            f"Todos los modelos Gemini fallaron (cuota o 503). "
            f"Esperá unos minutos y volvé a probar. Último error: {last_err}"
        )
    elif provider in ("claude", "anthropic"):
        return _call_claude(preset, user_prompt, model)
    elif provider in ("claude_code", "claude-code", "cc"):
        return _call_claude_code(preset, user_prompt)
    else:
        raise SystemExit(f"llm_provider no soportado: {provider}")


def _repair_truncated_json(text: str) -> str | None:
    """
    If the LLM output got cut off mid-object, try to trim to the last
    fully-closed element of the highlights array and close the structure.
    Returns a repaired string or None if it couldn't reconstruct.
    """
    # look for highlights array opening
    hl_idx = text.find('"highlights"')
    if hl_idx < 0:
        return None
    arr_start = text.find("[", hl_idx)
    if arr_start < 0:
        return None

    # walk to find last fully-closed `{...}` inside the array
    depth_brace = 0
    last_closed = -1
    in_str = False
    escape = False
    for i in range(arr_start + 1, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
            if depth_brace == 0:
                last_closed = i
    if last_closed < 0:
        return None

    # truncate after the last fully-closed highlight, close array + object
    repaired = text[: last_closed + 1] + "\n  ]\n}"
    return repaired


def _parse_json_response(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        # first, try to repair truncated output
        repaired = _repair_truncated_json(text)
        if repaired:
            try:
                data = json.loads(repaired)
                print("[analyze] JSON truncado; reparado recortando al último highlight completo.")
                # mark that versions are missing/empty — caller still uses highlights pool
                if "versions" not in data:
                    data["versions"] = {"short": {"clip_ids": [], "duration_s": 0},
                                        "long": {"clip_ids": [], "duration_s": 0}}
                return data
            except json.JSONDecodeError:
                pass
        debug = ANALYSIS_DIR / "last_llm_response.txt"
        ANALYSIS_DIR.mkdir(exist_ok=True)
        debug.write_text(text, encoding="utf-8")
        raise SystemExit(f"LLM no devolvió JSON válido: {e}. Texto en {debug}")


def _call_gemini(preset: dict, user_prompt: str, model: str) -> dict:
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GOOGLE_API_KEY no configurada. Pegala en .env o en la UI (tab Configuración).")

    client = genai.Client(api_key=api_key)
    print(f"[analyze] calling Gemini {model}...")
    resp = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=preset["llm_system_prompt"],
            response_mime_type="application/json",
            max_output_tokens=32768,
            temperature=0.3,
        ),
    )
    text = resp.text or ""
    return _parse_json_response(text)


def _call_claude(preset: dict, user_prompt: str, model: str) -> dict:
    from anthropic import Anthropic
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY no configurada.")
    client = Anthropic()
    system = [{
        "type": "text",
        "text": preset["llm_system_prompt"],
        "cache_control": {"type": "ephemeral"},
    }]
    print(f"[analyze] calling Claude {model}...")
    resp = client.messages.create(
        model=model,
        max_tokens=8000,
        system=system,
        messages=[{"role": "user", "content": user_prompt}],
    )
    text = "".join(b.text for b in resp.content if hasattr(b, "text"))
    return _parse_json_response(text)


def find_claude_cli() -> str | None:
    """Busca el ejecutable `claude` probando (en orden):
    1. Env var CLAUDE_CLI_PATH (override manual).
    2. Ubicaciones conocidas — installer oficial primero, extensión VSCode al final.
    3. PATH del sistema (shutil.which) como fallback.

    Devuelve el path absoluto o None si no se encuentra."""
    import shutil as _sh
    import glob as _glob
    # 1. Env var override
    env_path = os.environ.get("CLAUDE_CLI_PATH")
    if env_path and Path(env_path).is_file():
        return env_path
    # 2. Ubicaciones conocidas — ORDEN DE PRIORIDAD
    home = str(Path.home())

    def _find_installer_official() -> str | None:
        """Installer oficial de Windows: AppData/Roaming/Claude/claude-code/<version>/claude.exe.
        Usamos os.listdir en vez de glob porque glob a veces falla con junctions en Windows."""
        base = os.path.join(home, "AppData", "Roaming", "Claude", "claude-code")
        if not os.path.isdir(base):
            return None
        candidates = []
        try:
            for entry in os.listdir(base):
                candidate = os.path.join(base, entry, "claude.exe")
                if os.path.isfile(candidate):
                    candidates.append(candidate)
        except OSError:
            return None
        if not candidates:
            return None
        # el más reciente por mtime
        candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return candidates[0]

    # 2a. Installer oficial
    found = _find_installer_official()
    if found:
        return found

    # 2b. Otros caminos específicos
    specific = [
        os.path.join(home, "AppData", "Local", "Programs", "claude-code", "claude.exe"),
        os.path.join(home, "AppData", "Local", "Programs", "Claude", "claude.exe"),
        os.path.join(home, "AppData", "Roaming", "npm", "claude.cmd"),
        os.path.join(home, "AppData", "Roaming", "npm", "claude.exe"),
        "/usr/local/bin/claude",
        "/opt/homebrew/bin/claude",
        os.path.join(home, ".local", "bin", "claude"),
    ]
    for p in specific:
        if os.path.isfile(p):
            return p

    # 2c. Extensión VSCode (fallback — puede tener sesión distinta)
    vscode_base = os.path.join(home, ".vscode", "extensions")
    if os.path.isdir(vscode_base):
        try:
            for entry in os.listdir(vscode_base):
                if entry.startswith("anthropic.claude-code-"):
                    candidate = os.path.join(vscode_base, entry, "resources", "native-binary", "claude.exe")
                    if os.path.isfile(candidate):
                        return candidate
        except OSError:
            pass

    # 3. Fallback final: PATH del sistema
    found = _sh.which("claude") or _sh.which("claude.cmd") or _sh.which("claude.exe")
    if found:
        return found
    return None


def _call_claude_code(preset: dict, user_prompt: str) -> dict:
    """Llama al Claude Code CLI (`claude -p`) como subprocess.
    Usa la sesión Claude Pro/Max del usuario autenticado — NO consume API credits.
    Útil para correr el pipeline en un servidor que comparta su suscripción Claude."""
    import subprocess
    claude_bin = find_claude_cli()
    if not claude_bin:
        raise SystemExit(
            "Claude Code CLI no está instalado o no se encontró en ubicaciones comunes. "
            "Opciones:\n"
            "  1. Instalá desde https://claude.com/claude-code y hacé `claude login`.\n"
            "  2. Si ya está instalado, seteá la env var CLAUDE_CLI_PATH con la ruta absoluta al ejecutable "
            "(ej: 'CLAUDE_CLI_PATH=C:/Users/XX/AppData/Roaming/Claude/claude-code/2.1.111/claude.exe')."
        )
    full_prompt = preset["llm_system_prompt"] + "\n\n" + user_prompt
    print(f"[analyze] calling Claude Code CLI ({claude_bin}) — usa sesión Max, sin API...")
    # One-shot completion (no agent loop). Flags clave:
    #   --system-prompt ""  → OVERRIDE del default system prompt de Claude Code (que contiene
    #                         "before proceeding, check skills available" y arranca tool-use loops).
    #                         Sin esto, con prompts grandes Sonnet entra en loop de skill-discovery
    #                         que no termina o emite placeholders. Nuestro preset va en stdin igual.
    #   --tools ""          → sin ninguna tool del agent loop.
    #   --effort low        → mínimo thinking budget. Default es high/max → 5× más latencia
    #                         sin calidad extra para este prompt bien estructurado.
    try:
        r = subprocess.run(
            [claude_bin, "-p",
             "--model", "sonnet",
             "--output-format", "text",
             "--system-prompt", "",
             "--tools", "",
             "--effort", "low",
             "--permission-mode", "bypassPermissions",
             "--disable-slash-commands",
             "--no-session-persistence"],
            input=full_prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        raise SystemExit(
            "Claude Code timeout (10min). El prompt es grande (~42KB con system+user). "
            "Probá de nuevo, o cerrá otras sesiones Claude activas de la misma cuenta."
        )
    if r.returncode != 0:
        raise SystemExit(
            f"Claude Code error (exit {r.returncode}). stderr: {r.stderr[:500]}"
        )
    if not r.stdout.strip():
        raise SystemExit(f"Claude Code devolvió stdout vacío. stderr: {r.stderr[:300]}")
    return _parse_json_response(r.stdout)


def fmt_tc(start: float, end: float) -> str:
    def fmt(v: float) -> str:
        mm = int(v // 60)
        ss = v - mm * 60
        if abs(ss - round(ss)) < 0.05:
            return f"{mm}:{int(round(ss)):02d}"
        return f"{mm}:{ss:05.2f}".rstrip("0").rstrip(".")
    return f"{fmt(start)} a {fmt(end)}"


def write_csv_version(highlights: list[dict], version: dict, out_path: Path, version_name: str):
    """Write guion_<version>.csv from the chosen clip_ids."""
    by_id = {h["id"]: h for h in highlights}
    rows = []
    for cid in version.get("clip_ids", []):
        h = by_id.get(cid)
        if not h:
            print(f"[warn] clip_id {cid} no está en highlights", file=sys.stderr)
            continue
        crudo_name = h["crudo"]
        # defensive: strip extension if LLM included one (.mov / .mp4 / .m4v)
        for ext in (".mov", ".MOV", ".mp4", ".MP4", ".m4v", ".M4V"):
            if crudo_name.endswith(ext):
                crudo_name = crudo_name[: -len(ext)]
                break
        rows.append({
            "#": "",
            "CRUDO": crudo_name,
            "TC": fmt_tc(h["start"], h["end"]),
            "FRASE": f"\"{h['text']}\"",
            "COMENTARIOS": f"score={h.get('score', 0):.2f} · {h.get('reason', '')}",
        })

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["#", "CRUDO", "TC", "FRASE", "COMENTARIOS"])
        w.writeheader()
        w.writerows(rows)
    real_dur = sum(
        float(by_id[cid].get("end", 0)) - float(by_id[cid].get("start", 0))
        for cid in version.get("clip_ids", []) if cid in by_id
    )
    print(f"[{version_name}] {len(rows)} clips → {out_path.name} ({real_dur:.1f}s real)")


def _match_highlight_to_question(q: dict, highlights: list[dict], tol: float = 0.5) -> dict | None:
    """Encuentra el highlight que matchea el TC de una pregunta obligatoria."""
    crudo_norm = q["crudo"]
    for h in highlights:
        h_crudo = h.get("crudo", "").strip()
        for ext in (".mov", ".MOV", ".mp4", ".MP4", ".m4v", ".M4V"):
            if h_crudo.endswith(ext):
                h_crudo = h_crudo[: -len(ext)]
                break
        if h_crudo != crudo_norm:
            continue
        if abs(float(h.get("start", 0)) - q["start"]) < tol and abs(float(h.get("end", 0)) - q["end"]) < tol:
            return h
    return None


def _inject_synthetic_question(q: dict, highlights: list[dict], block: int) -> dict:
    """Si el LLM no incluyó una pregunta obligatoria, la agregamos al pool."""
    i = 1
    while any(h.get("id") == f"hQ{i}" for h in highlights):
        i += 1
    synth = {
        "id": f"hQ{i}",
        "crudo": q["crudo"],
        "start": q["start"],
        "end": q["end"],
        "text": q["text"],
        "score": 0.99,
        "role_candidate": "question_intro",
        "block": block,
        "reason": "pregunta obligatoria inyectada por el usuario",
    }
    highlights.append(synth)
    return synth


LEADING_FILLERS = {"eh", "ehh", "este", "mm", "mmm", "ah", "uh", "em", "bueno", "digamos", "tipo"}

# Expresiones multi-palabra que funcionan como muletilla evasiva al INICIO de un clip.
# Cada entrada es una tupla de palabras ya normalizadas (lowercase, sin puntuación).
LEADING_PHRASES = [
    ("mas", "o", "menos"),
    ("a", "ver"),
    ("no", "se", "si"),
    ("no", "se"),
    ("o", "sea"),
    ("digamos", "que"),
    ("la", "verdad", "que"),
]


def _trim_leading_filler(highlights: list[dict], transcripts: dict) -> list[str]:
    """Para cada highlight con role answer/close, ajusta el `start` y el `text` saltando
    muletillas iniciales (single-word: eh, este, mm, bueno, digamos, tipo;
    multi-word: "más o menos", "a ver", "no sé si", "o sea", "la verdad que").

    Devuelve lista de log messages."""
    import re as _re
    log = []

    def _norm(w: str) -> str:
        # lowercase + ASCII-fold común del español (á→a, é→e, etc.) para matchear phrases
        s = "".join(c for c in w.lower() if c.isalpha() or c in "áéíóúüñ")
        s = (s.replace("á", "a").replace("é", "e").replace("í", "i")
              .replace("ó", "o").replace("ú", "u").replace("ü", "u").replace("ñ", "n"))
        return s

    for h in highlights:
        role = (h.get("role_candidate") or "").lower()
        if role not in ("answer", "close"):
            continue
        crudo = (h.get("crudo") or "").strip()
        for ext in (".mov", ".MOV", ".mp4", ".MP4", ".m4v", ".M4V"):
            if crudo.endswith(ext):
                crudo = crudo[:-len(ext)]
                break
        if crudo not in transcripts:
            continue
        words = transcripts[crudo].get("words", [])
        start = float(h.get("start", 0))
        end = float(h.get("end", 0))
        in_range = [w for w in words if w["start"] >= start - 0.2 and w["end"] <= end + 0.2]
        if len(in_range) < 2:
            continue

        first_kept_idx = 0
        # 1. Chequear multi-word phrases (preferir la más larga que matchee)
        normed = [_norm(w["word"]) for w in in_range[:6]]
        longest_match = 0
        for phrase in LEADING_PHRASES:
            n = len(phrase)
            if len(normed) >= n and tuple(normed[:n]) == phrase:
                longest_match = max(longest_match, n)
        if longest_match > 0:
            first_kept_idx = longest_match
        else:
            # 2. Single-word fillers (hasta 3 muletillas seguidas)
            for i, w in enumerate(in_range[:3]):
                if _norm(w["word"]) in LEADING_FILLERS:
                    first_kept_idx = i + 1
                else:
                    break

        if first_kept_idx == 0 or first_kept_idx >= len(in_range):
            continue

        new_start = float(in_range[first_kept_idx]["start"])
        old_start = float(h["start"])
        h["start"] = new_start
        trimmed_words = [in_range[i]["word"] for i in range(first_kept_idx)]
        old_text = h.get("text", "")
        new_text = old_text
        for tw in trimmed_words:
            pattern = r"^\s*" + _re.escape(tw) + r"[,\s]*"
            new_text = _re.sub(pattern, "", new_text, count=1, flags=_re.IGNORECASE)
        h["text"] = new_text.strip()
        log.append(
            f"{h.get('id', '?')} ({role}): trim muletilla '{' '.join(tw.strip(',') for tw in trimmed_words)}' "
            f"→ start {old_start:.2f} → {new_start:.2f}"
        )
    return log


def _parse_use_qids(s: str) -> dict[str, list[int]]:
    """Parse '1:1,2,3;7:1,2,3,4' → {'1': [1,2,3], '7': [1,2,3,4]}."""
    out: dict[str, list[int]] = {}
    if not s or not s.strip():
        return out
    for part in s.split(";"):
        part = part.strip()
        if not part or ":" not in part:
            continue
        crudo, qids_str = part.split(":", 1)
        try:
            qids = [int(x.strip()) for x in qids_str.split(",") if x.strip()]
        except ValueError:
            continue
        out[crudo.strip()] = qids
    return out


def _parse_frozen_clips(s: str) -> dict[str, list[str]]:
    """Parse 'short:h01,h07;long:h01,h12' → {'short': ['h01','h07'], 'long': [...]}."""
    out: dict[str, list[str]] = {}
    if not s or not s.strip():
        return out
    for part in s.split(";"):
        part = part.strip()
        if not part or ":" not in part:
            continue
        vname, ids_str = part.split(":", 1)
        ids = [x.strip() for x in ids_str.split(",") if x.strip()]
        if ids:
            out[vname.strip().lower()] = ids
    return out


def _render_frozen_instruction(frozen_clips: dict[str, list[str]]) -> str:
    """Texto a inyectar al final del user_prompt indicando clips a preservar."""
    if not frozen_clips:
        return ""
    lines = ["", "=" * 60, "## ⚠️ CLIPS CONGELADOS POR EL USUARIO (obligatorios)"]
    for vname, ids in frozen_clips.items():
        if ids:
            lines.append(f"  - {vname}: deben incluirse los clips {ids} en versions.{vname}.clip_ids.")
    lines.append("")
    lines.append("El usuario marcó estos clips como imprescindibles. Incluí los IDs exactos en el clip_ids de cada versión correspondiente. El resto de los clips lo decidís vos.")
    lines.append("=" * 60)
    return "\n".join(lines)


def _build_reorder_prompt(existing_result: dict, frozen_clips: dict[str, list[str]] | None = None) -> str:
    """Prompt reducido para el modo `--reorder-only`: reusa pool existente y pide solo nuevas versions."""
    lines = []
    lines.append("# MODO REORDENAR — reusá el pool de highlights existente")
    lines.append("")
    lines.append(f"## Leitmotiv existente: {existing_result.get('leitmotiv', '(sin leitmotiv)')}")
    lines.append("")
    lines.append("## Pool de highlights ya armado (NO re-generar, solo re-seleccionar):")
    lines.append("```json")
    pool = [
        {k: h[k] for k in ("id", "segment_ids", "score", "role_candidate", "typology", "gold_subtype", "reason", "crudo", "start", "end", "text")
         if k in h}
        for h in existing_result.get("highlights", [])
    ]
    lines.append(json.dumps(pool, ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("Con este pool ya curado, emití NUEVAS versions.short y versions.long con orden distinto o selección distinta.")
    lines.append("Respetá las reglas duras (caps, diversidad, hooks diferenciados short<3s / long con setup) y el arco de ritmo.")
    if frozen_clips:
        lines.append(_render_frozen_instruction(frozen_clips))
    lines.append("")
    lines.append("Respondé SOLO un JSON con la forma: {\"versions\": {\"short\": {...}, \"long\": {...}}}. No repitas highlights, solo clip_ids.")
    return "\n".join(lines)


def _refinement_pass(preset: dict, first_result: dict, user_prompt: str, model: str) -> dict:
    """Segunda pasada: pedirle al LLM que critique y mejore su propia propuesta."""
    critique_prompt = (
        "Acá tenés tu propia propuesta del reel:\n\n"
        "```json\n" + json.dumps(first_result, ensure_ascii=False, indent=2) + "\n```\n\n"
        "Revisala críticamente: ¿qué clips sacarías? ¿qué orden cambiarías? ¿el hook elegido es el más fuerte? "
        "¿el close cierra bien el tema? ¿hay repeticiones o falta variedad?\n\n"
        "Emití un JSON CORREGIDO con el mismo schema (leitmotiv, highlights, versions, etc). "
        "Si tu propuesta original era buena, devolvé algo equivalente. Si encontrás mejoras, aplicalas. "
        "Respondé SOLO el JSON corregido, sin markdown fences.\n\n"
        "--- material original ---\n"
        + user_prompt
    )
    print("[analyze] segunda pasada (refinement-pass)...")
    return call_llm(preset, critique_prompt, model)


def _save_history(result: dict, keep_last: int = 20) -> None:
    """Guarda una copia del highlights.json actual en analysis/history/ con timestamp.
    Rota: mantiene solo los últimos `keep_last` archivos."""
    import time as _time
    history_dir = ANALYSIS_DIR / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    ts = _time.strftime("%Y%m%d_%H%M%S")
    out_path = history_dir / f"highlights_{ts}.json"
    try:
        out_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as e:
        print(f"[history] warn: no se pudo guardar history: {e}")
        return
    # rotación: eliminar los más viejos si hay más que keep_last
    existing = sorted(history_dir.glob("highlights_*.json"))
    if len(existing) > keep_last:
        for old in existing[:-keep_last]:
            try:
                old.unlink()
            except Exception:
                pass
    print(f"[history] guardado: {out_path.name} ({len(existing)} runs en historial)")


def _apply_feature_bonus(highlights: list[dict], features: dict) -> None:
    """Calcula `feature_bonus` por highlight y lo agrega como campo separado.
    NO modifica `score` del LLM. Solo diagnóstico / tie-breaker interno si se necesita.

    Bonus:
      - pause_after > 1s → +0.05 (clip autoconclusivo)
      - pause_before > 1s → +0.03 (arranque limpio)
      - is_short_phrase → +0.02 (candidato a joya_quotable)"""
    for h in highlights:
        crudo = (h.get("crudo") or "").strip()
        for ext in (".mov", ".MOV", ".mp4", ".MP4", ".m4v", ".M4V"):
            if crudo.endswith(ext):
                crudo = crudo[:-len(ext)]
                break
        feat_segs = (features.get(crudo, {}) or {}).get("segments", [])
        if not feat_segs:
            h["feature_bonus"] = 0.0
            continue
        start = float(h.get("start", 0))
        end = float(h.get("end", 0))
        # buscar el feature segment más cercano al (start, end) del highlight
        best = None
        best_dist = 10.0
        for fs in feat_segs:
            d = abs(float(fs.get("start", 0)) - start) + abs(float(fs.get("end", 0)) - end)
            if d < best_dist:
                best_dist = d
                best = fs
        bonus = 0.0
        if best and best_dist < 2.0:
            if best.get("pause_after_s", 0) > 1.0:
                bonus += 0.05
            if best.get("pause_before_s", 0) > 1.0:
                bonus += 0.03
            if best.get("is_short_phrase"):
                bonus += 0.02
        h["feature_bonus"] = round(bonus, 3)


def _is_interrogative_text(text: str) -> bool:
    """Detecta voz del entrevistador (pregunta). Cubre dos casos:
    1. Signos explícitos (¿...?).
    2. Patrones de pregunta sin signos — Whisper a veces omite la puntuación.
       Ej: 'pero esos andamios para qué son' no tiene '?' pero es pregunta."""
    t = (text or "").strip()
    if t.startswith("¿") or t.endswith("?"):
        return True
    import re as _re
    tl = t.lower()
    patterns = [
        r'\bpara\s+qu[eé]\b',
        r'\bpor\s+qu[eé]\b',
        r'\bqu[eé]\s+(?:son|es|ser[áa]|hac[eé]s|opin[áa]s|pens[áa]s|dir[íi]as|pas[áa]|te\s+parece)\b',
        r'\bc[óo]mo\s+(?:es|fue|ser[áa]|te\s+va|te\s+sentiste|anda|andan|te\s+parece)\b',
        r'\bd[óo]nde\s+(?:est[áa]|vas|fuiste|qued[áa])\b',
        r'\bcu[áa]ndo\s+(?:es|fue|ser[áa])\b',
    ]
    for p in patterns:
        if _re.search(p, tl):
            return True
    return False


# caps por rol — previenen que el LLM concatene 5+ segmentos mezclando pregunta+respuesta
# answer subido a 3 (era 2): muchas ideas en crudos callejeros se extienden en 3 segments
# contiguos por cómo Whisper segmenta por pausas. Cap 2 cortaba ideas completas.
MAX_SEGMENTS_BY_ROLE = {"hook": 3, "answer": 3, "close": 4}
MAX_DURATION_BY_ROLE = {"hook": 8.0, "answer": 9.0, "close": 15.0}
MAX_DURATION_DEFAULT = 10.0


_VALID_ROLES = {"hook", "answer", "close", "question_intro"}


def _normalize_role_candidate(highlights: list[dict]) -> list[str]:
    """El LLM a veces usa roles inválidos (ej: 'gold', 'warm_up', 'opening_affirm') en
    role_candidate cuando esos valores pertenecen a typology. Mapeamos a roles válidos
    para que los guardrails posteriores (caps, scope, etc.) funcionen correctamente.
    Modifica highlights in-place. Devuelve log."""
    log: list[str] = []
    for h in highlights:
        role = (h.get("role_candidate") or "").lower().strip()
        if role in _VALID_ROLES:
            continue
        # Mapeo: roles que suenan a cierre → close; todo el resto → answer
        if role == "close":
            new_role = "close"
        elif role in ("hook", "question"):
            new_role = "hook"
        else:
            new_role = "answer"
        log.append(f"{h.get('id', '?')}: role_candidate '{role}' inválido → '{new_role}'")
        h["role_candidate"] = new_role
    return log


def _resolve_segment_ids(highlights: list[dict], seg_index: dict[str, dict]) -> tuple[list[dict], list[str]]:
    """Para cada highlight con campo `segment_ids`: resolver start/end/text desde el index.
    Aplica guardrails: filtra segmentos interrogativos en answer/close, capea cantidad
    de segmentos y duración por rol. Si el highlight usa el formato viejo (solo start/end
    sin IDs), lo deja tal cual. Devuelve (highlights_validos, log_mensajes).
    """
    log = []
    out = []
    for h in highlights:
        sids = h.get("segment_ids") or []
        if not sids:
            # formato viejo: confiar en start/end si están
            if h.get("start") is not None and h.get("end") is not None:
                out.append(h)
            else:
                log.append(f"{h.get('id', '?')}: sin segment_ids ni start/end — descartado")
            continue
        # resolver IDs
        segs = []
        missing = []
        for sid in sids:
            s = seg_index.get(sid)
            if s is None:
                missing.append(sid)
            else:
                segs.append(s)
        if missing:
            log.append(f"{h.get('id', '?')}: IDs inexistentes {missing} — descartado")
            continue
        if not segs:
            log.append(f"{h.get('id', '?')}: segment_ids vacío — descartado")
            continue
        # chequeo: todos los segmentos deben ser del mismo crudo
        crudos = {s["crudo"] for s in segs}
        if len(crudos) > 1:
            log.append(f"{h.get('id', '?')}: segment_ids de múltiples crudos {crudos} — descartado")
            continue
        # ordenar por idx
        segs.sort(key=lambda s: s["idx"])

        role = (h.get("role_candidate") or "").lower()

        # Guardrail 1: en answer/close, sacar segmentos interrogativos (voz del entrevistador).
        # Flag `allow_interrogative: true` en el highlight bypassa este filter — útil cuando
        # el editor quiere incluir una pregunta del entrevistador como parte de un clip
        # (ej: mini-diálogo de cierre, momentos de color del movilero).
        if role in ("answer", "close") and not h.get("allow_interrogative"):
            before = len(segs)
            kept = [s for s in segs if not _is_interrogative_text(s["text"])]
            if len(kept) != before:
                dropped_texts = [s["text"][:40] for s in segs if _is_interrogative_text(s["text"])]
                log.append(f"{h.get('id', '?')} ({role}): {before - len(kept)} segmento(s) "
                           f"interrogativos filtrados ({dropped_texts})")
            segs = kept
            if not segs:
                log.append(f"{h.get('id', '?')}: sin segmentos tras filtrar interrogativos — descartado")
                continue

        # Guardrail 2: cap de cantidad de segmentos por rol
        max_segs = MAX_SEGMENTS_BY_ROLE.get(role, 2)
        if len(segs) > max_segs:
            log.append(f"{h.get('id', '?')} ({role}): {len(segs)} segmentos excede cap {max_segs} — trunco a los primeros {max_segs}")
            segs = segs[:max_segs]

        # Guardrail 3: cap de duración (sacar segmentos trailing hasta caber)
        max_dur = MAX_DURATION_BY_ROLE.get(role, MAX_DURATION_DEFAULT)
        while len(segs) > 1 and (segs[-1]["end"] - segs[0]["start"]) > max_dur:
            log.append(f"{h.get('id', '?')} ({role}): duración "
                       f"{segs[-1]['end']-segs[0]['start']:.1f}s > cap {max_dur}s — quito último segmento")
            segs.pop()

        # Si hay gap >3s entre segments contiguos, cortamos ahí y descartamos los
        # trailing. Material no contiguo = clips Frankenstein donde el LLM pega dos
        # frases lejanas como si fueran una — rompe la coherencia del clip.
        filtered_segs = [segs[0]]
        for prev, cur in zip(segs, segs[1:]):
            gap = cur["start"] - prev["end"]
            if gap > 3.0:
                log.append(f"{h.get('id', '?')}: gap {gap:.1f}s entre "
                           f"{prev['crudo']}:{prev['idx']}→{cur['idx']} — corto segments trailing")
                break
            filtered_segs.append(cur)
        segs = filtered_segs

        h["crudo"] = segs[0]["crudo"]
        h["start"] = segs[0]["start"]
        h["end"] = segs[-1]["end"]
        h["text"] = " ".join(s["text"] for s in segs).strip()
        # guardar los segment_ids efectivamente usados (post-filtro/cap)
        h["segment_ids"] = [_segment_id(s["crudo"], s["idx"]) for s in segs]
        out.append(h)
    return out, log


_INCOMPLETE_CONJ = {
    # Conjunciones, preposiciones, artículos colgantes — lista conservadora.
    "pero", "que", "entonces", "cuando", "para", "de", "y", "o",
    "como", "porque", "aunque", "sino", "mientras", "si", "ni",
    "del", "al", "con", "por", "en", "una", "un", "el", "la",
    "los", "las", "lo", "le", "les",
    # Verbos conjugados 1ra persona muy comunes que casi siempre requieren
    # complemento directo (si la frase termina en uno de estos sin puntuación,
    # está cortada).
    "suelo", "tengo", "quiero", "necesito", "hago",
}
_FINAL_PUNCT = (".", "!", "?", "…", '."', '?"', '!"')


def _is_incomplete_text(text: str) -> bool:
    """Heurística CONSERVADORA: el texto no cierra idea SOLO si cumple alguna de:
      - termina con coma/punto-y-coma/dos-puntos (lista/aparte colgante).
      - última palabra es conjunción/preposición/artículo colgante.
    Si termina con puntuación final o con palabra 'normal' → completo (confiamos
    en el criterio del LLM; no forzamos extensión por longitud)."""
    t = (text or "").strip()
    if not t:
        return True
    if any(t.endswith(p) for p in _FINAL_PUNCT):
        return False
    if t.endswith((",", ";", ":")):
        return True
    parts = t.split()
    if not parts:
        return True
    last = parts[-1].lower().strip(",;:.!?\"'”’)]")
    return last in _INCOMPLETE_CONJ


def _extend_for_completeness(highlights: list[dict], seg_index: dict[str, dict]) -> list[str]:
    """Si un highlight (answer/close) tiene texto que no cierra idea, extiende
    `segment_ids` con el siguiente segment contiguo (gap <3s, mismo crudo, no
    interrogativo), respetando los caps por rol. Mutates in-place."""
    log: list[str] = []
    # Indexar seg_ids por crudo ordenados por idx
    by_crudo: dict[str, list[tuple[int, str, dict]]] = {}
    for sid, s in seg_index.items():
        by_crudo.setdefault(s["crudo"], []).append((s["idx"], sid, s))
    for c in by_crudo:
        by_crudo[c].sort()

    for h in highlights:
        role = (h.get("role_candidate") or "").lower()
        if role not in ("answer", "close"):
            continue
        if not _is_incomplete_text(h.get("text", "")):
            continue
        sids = list(h.get("segment_ids") or [])
        if not sids:
            continue
        crudo = h.get("crudo", "")
        arr = by_crudo.get(crudo)
        if not arr:
            continue
        # Posición del último sid en arr
        pos = next((i for i, (_, sid, _) in enumerate(arr) if sid == sids[-1]), None)
        if pos is None:
            continue
        max_segs = MAX_SEGMENTS_BY_ROLE.get(role, 2)
        max_dur = MAX_DURATION_BY_ROLE.get(role, MAX_DURATION_DEFAULT)
        start0 = seg_index[sids[0]]["start"]
        while pos + 1 < len(arr) and len(sids) < max_segs:
            _, next_sid, next_seg = arr[pos + 1]
            prev_seg = arr[pos][2]
            gap = next_seg["start"] - prev_seg["end"]
            if gap > 3.0:
                break
            if _is_interrogative_text(next_seg.get("text", "")):
                break
            new_dur = next_seg["end"] - start0
            if new_dur > max_dur:
                break
            sids.append(next_sid)
            h["end"] = next_seg["end"]
            h["text"] = (h.get("text", "") + " " + next_seg["text"]).strip()
            h["segment_ids"] = sids
            log.append(f"{h.get('id', '?')} ({role}): extendido con '{next_sid}' para cerrar idea")
            pos += 1
            if not _is_incomplete_text(h["text"]):
                break
    return log


def _strip_conjunction_prefix(highlights: list[dict], seg_index: dict[str, dict]) -> list[str]:
    """Caso quirúrgico: si el PRIMER segment de un highlight arranca con la conjunción
    copulativa 'y' o 'e' como primera palabra (solita, no parte de frase), ese segment
    refiere a una oración anterior que está fuera del clip. Lo quitamos si hay más
    segments; si es el único segment, descartamos el highlight.

    Nota: lista ultra-conservadora — solo 'y'/'e' porque otras conjunciones
    ('pero', 'entonces', 'porque') pueden iniciar ideas autónomas en rioplatense.
    Modifica highlights in-place; devuelve (kept, log) cuando el caller filtre."""
    import re as _re
    log: list[str] = []
    kept: list[dict] = []

    for h in highlights:
        sids = list(h.get("segment_ids") or [])
        if not sids:
            kept.append(h)
            continue
        first_seg = seg_index.get(sids[0])
        if not first_seg:
            kept.append(h)
            continue
        text = (first_seg.get("text") or "").strip()
        # Primera palabra (strip puntuación inicial)
        cleaned = _re.sub(r"^[¿¡!?.,:;\"'“”‘’()\-—\s]+", "", text.lower())
        first_word = cleaned.split(" ", 1)[0] if cleaned else ""
        if first_word not in ("y", "e"):
            kept.append(h)
            continue
        # Arranca con conjunción copulativa. Accionar.
        if len(sids) > 1:
            new_sids = sids[1:]
            new_segs = [seg_index[s] for s in new_sids if s in seg_index]
            if not new_segs:
                log.append(f"{h.get('id', '?')}: primer seg arranca con '{first_word}' pero no hay segments válidos — dropeado")
                continue
            h["segment_ids"] = new_sids
            h["crudo"] = new_segs[0]["crudo"]
            h["start"] = new_segs[0]["start"]
            h["end"] = new_segs[-1]["end"]
            h["text"] = " ".join(s["text"] for s in new_segs).strip()
            log.append(f"{h.get('id', '?')}: drop primer segment (arrancaba con '{first_word}...') — nuevo inicio: \"{h['text'][:50]}\"")
            kept.append(h)
        else:
            log.append(f"{h.get('id', '?')}: único segment arranca con '{first_word}...' (\"{text[:50]}\") — dropeado")
            # no kept → drop

    return kept, log


def _enforce_cap_per_crudo(result: dict, cap: int = 4) -> list[str]:
    """Enforcea la regla del prompt: máximo N clips del mismo crudo por versión.
    Si excede, drop clips trailing (mantiene los N primeros en orden del reel).
    Env var CAP_PER_CRUDO override el default (ej: CAP_PER_CRUDO=6 para long freestyle)."""
    log: list[str] = []
    cap_override = os.environ.get("CAP_PER_CRUDO", "").strip()
    if cap_override.isdigit():
        cap = int(cap_override)
    highlights = result.get("highlights", []) or []
    by_id = {h.get("id"): h for h in highlights if h.get("id")}
    versions = result.get("versions", {}) or {}
    for vname, v in versions.items():
        if not isinstance(v, dict):
            continue
        clip_ids = list(v.get("clip_ids", []) or [])
        counts: dict[str, int] = {}
        kept, dropped = [], []
        for cid in clip_ids:
            h = by_id.get(cid)
            if not h:
                kept.append(cid)
                continue
            crudo = str(h.get("crudo", "")).strip()
            if counts.get(crudo, 0) >= cap:
                dropped.append(cid)
                continue
            kept.append(cid)
            counts[crudo] = counts.get(crudo, 0) + 1
        if dropped:
            log.append(f"{vname}: cap {cap}/crudo → dropeados {dropped}")
            v["clip_ids"] = kept
    return log


def _enforce_single_hook(result: dict) -> list[str]:
    """El reel tiene UN solo hook al principio. Si hay ≥2 clips con role=hook
    en clip_ids de una versión, mantiene el primero y drop los otros hooks."""
    log: list[str] = []
    highlights = result.get("highlights", []) or []
    by_id = {h.get("id"): h for h in highlights if h.get("id")}
    versions = result.get("versions", {}) or {}
    for vname, v in versions.items():
        if not isinstance(v, dict):
            continue
        clip_ids = list(v.get("clip_ids", []) or [])
        seen_hook = False
        kept, dropped = [], []
        for cid in clip_ids:
            h = by_id.get(cid) or {}
            if (h.get("role_candidate") or "").lower() == "hook":
                if seen_hook:
                    dropped.append(cid)
                    continue
                seen_hook = True
            kept.append(cid)
        if dropped:
            log.append(f"{vname}: multi-hook → dropeados {dropped}")
            v["clip_ids"] = kept
    return log


def _swap_long_hook_for_short(result: dict, max_dur: float = 3.5) -> list[str]:
    """Si el primer clip del short es un hook que dura más de max_dur segundos Y
    existe OTRO highlight con role_candidate=hook que dura menos, swappear.

    Actúa solo si hay alternativa concreta — no drop. Es alinear a un criterio
    editorial claro (hook short <3s) cuando el LLM tiene mejor material disponible."""
    log: list[str] = []
    highlights = result.get("highlights", []) or []
    versions = result.get("versions", {}) or {}
    v = versions.get("short")
    if not isinstance(v, dict):
        return log
    clip_ids = v.get("clip_ids", []) or []
    if not clip_ids:
        return log
    by_id = {h.get("id"): h for h in highlights if h.get("id")}
    first_h = by_id.get(clip_ids[0])
    if not first_h:
        return log
    if (first_h.get("role_candidate") or "").lower() != "hook":
        return log
    dur = float(first_h.get("end", 0)) - float(first_h.get("start", 0))
    if dur <= max_dur:
        return log
    # Hook actual es largo. Buscar alternativa.
    candidates = []
    for h in highlights:
        if h.get("id") == first_h.get("id"):
            continue
        if (h.get("role_candidate") or "").lower() != "hook":
            continue
        h_dur = float(h.get("end", 0)) - float(h.get("start", 0))
        if h_dur <= max_dur:
            candidates.append((h, h_dur))
    if not candidates:
        log.append(f"short: hook '{first_h.get('id')}' dura {dur:.1f}s >{max_dur}s pero NO hay alternativa <={max_dur}s en el pool")
        return log
    # Elegir el de mayor score; desempate por menor duración
    candidates.sort(key=lambda x: (-float(x[0].get("score") or 0), x[1]))
    new_hook, new_dur = candidates[0]
    new_id = new_hook.get("id")
    new_clip_ids = [new_id] + [cid for cid in clip_ids[1:] if cid != new_id]
    v["clip_ids"] = new_clip_ids
    log.append(f"short: hook '{first_h.get('id')}' ({dur:.1f}s) → '{new_id}' ({new_dur:.1f}s) — swap por duración")
    return log


def _enforce_duration_bounds(result: dict, preset: dict, cap_per_crudo: int = 4) -> list[str]:
    """Asegura que la duración REAL (sum end-start) de cada versión caiga dentro
    de [duration_min_s, duration_max_s] del preset.

    - Si está por debajo del mínimo: extiende con highlights del pool no usados,
      priorizando crudos menos usados y mayor score. Inserta antes del close.
      Respeta cap_per_crudo y no mete hooks adicionales.
    - Si está por encima del máximo: recorta clips no-hook/no-close de menor score.
    - Actualiza `duration_s` de la versión con el valor REAL medido (el LLM emite
      valores inventados que no se condicen con la suma real).

    Env var SKIP_DUR_ENFORCE=1 omite el extend/recorte pero aún actualiza duration_s
    al valor real medido (útil para material freestyle donde el editor acepta
    duraciones fuera de rango).
    """
    logs: list[str] = []
    skip_enforce = os.environ.get("SKIP_DUR_ENFORCE", "").strip() in ("1", "true", "True")
    highlights = result.get("highlights", []) or []
    by_id = {h.get("id"): h for h in highlights if h.get("id")}
    versions = result.get("versions", {}) or {}
    cfgs = (preset.get("versions") or {})

    def _dur(h: dict) -> float:
        return float(h.get("end", 0)) - float(h.get("start", 0))

    def _role(h: dict) -> str:
        return (h.get("role_candidate") or "").lower()

    for vname, v in versions.items():
        if not isinstance(v, dict):
            continue
        cfg = cfgs.get(vname) or {}
        dmin = float(cfg.get("duration_min_s") or 0)
        dmax = float(cfg.get("duration_max_s") or 1e9)

        clip_ids = list(v.get("clip_ids") or [])
        used_ids = set(clip_ids)

        crudo_count: dict[str, int] = {}
        for cid in clip_ids:
            h = by_id.get(cid)
            if not h:
                continue
            c = str(h.get("crudo", "")).strip()
            crudo_count[c] = crudo_count.get(c, 0) + 1

        real = sum(_dur(by_id[cid]) for cid in clip_ids if cid in by_id)

        if skip_enforce:
            # Solo actualizamos duration_s, no tocamos clip_ids
            v["duration_s"] = round(real, 1)
            if real < dmin or real > dmax:
                logs.append(f"{vname}: dur {real:.1f}s fuera de [{dmin:.0f},{dmax:.0f}] — SKIP_DUR_ENFORCE=1, no se modifica")
            continue

        # ---- EXTENDER ----
        if real < dmin:
            pool = [h for h in highlights
                    if h.get("id") not in used_ids and _role(h) != "hook"]
            pool.sort(key=lambda h: (
                crudo_count.get(str(h.get("crudo", "")).strip(), 0),
                -float(h.get("score") or 0),
                -_dur(h),
            ))

            close_pos = len(clip_ids)
            for i, cid in enumerate(clip_ids):
                h = by_id.get(cid)
                if h and _role(h) == "close":
                    close_pos = i
                    break

            added: list[str] = []
            for h in pool:
                if real >= dmin:
                    break
                c = str(h.get("crudo", "")).strip()
                if crudo_count.get(c, 0) >= cap_per_crudo:
                    continue
                d = _dur(h)
                if d <= 0 or real + d > dmax:
                    continue
                hid = h.get("id")
                clip_ids.insert(close_pos, hid)
                close_pos += 1
                crudo_count[c] = crudo_count.get(c, 0) + 1
                real += d
                added.append(hid)

            if added:
                logs.append(f"{vname}: dur→{real:.1f}s (min {dmin:.0f}) +{len(added)} clips {added}")
            elif real < dmin:
                logs.append(f"{vname}: dur {real:.1f}s < min {dmin:.0f}s — pool insuficiente o capeado por crudo")

        # ---- RECORTAR ----
        elif real > dmax:
            droppable = [
                (float(by_id[cid].get("score") or 0), -_dur(by_id[cid]), cid)
                for cid in clip_ids
                if cid in by_id and _role(by_id[cid]) not in ("hook", "close")
            ]
            droppable.sort()
            removed: list[str] = []
            for _, _, cid in droppable:
                if real <= dmax:
                    break
                real -= _dur(by_id[cid])
                removed.append(cid)
            if removed:
                clip_ids = [cid for cid in clip_ids if cid not in removed]
                logs.append(f"{vname}: dur→{real:.1f}s (max {dmax:.0f}) -{len(removed)} clips {removed}")

        # Garantizar close al final (el LLM a veces deja clips después del close)
        closes = [cid for cid in clip_ids if cid in by_id and _role(by_id[cid]) == "close"]
        if closes:
            non_closes = [cid for cid in clip_ids if cid not in closes]
            new_order = non_closes + closes
            if new_order != clip_ids:
                logs.append(f"{vname}: close reubicado al final")
                clip_ids = new_order

        v["clip_ids"] = clip_ids
        v["duration_s"] = round(real, 1)

    return logs


_WARMUP_OPEN_WORDS = {
    "cómo", "como", "qué", "que", "dónde", "donde", "cuándo", "cuando",
    "cuál", "cual", "cuáles", "cuales", "cuánto", "cuanto",
    "cuántos", "cuantos", "cuánta", "cuanta", "cuántas", "cuantas",
    "quién", "quien", "quiénes", "quienes",
}
_WARMUP_BAD_STARTS = {"sí", "si", "no", "casi", "nunca", "jamás", "jamas", "tampoco", "nada"}


def _warmup_hook_is_open(text: str) -> bool:
    """True si el hook contiene una palabra-pregunta abierta INTERROGATIVA.
    Detecta dos patrones:
    1. Palabra interrogativa inmediatamente después de '¿' o al inicio (pregunta directa).
    2. Framing declarativo tipo 'preguntando cómo/qué/dónde...' (pregunta indirecta).
    Evita falsos positivos con 'que/como/donde' usados como conjunción pura
    ('sabías que...', 'al lado donde va a correr...')."""
    if not text:
        return False
    import re as _re
    t = text.lower()

    # 1. Pregunta directa: palabra interrogativa como primera palabra de cada fragmento post-¿
    if "¿" in t:
        fragments = t.split("¿")[1:]
    else:
        fragments = [t]
    for frag in fragments:
        f = frag.strip()
        for ch in "?!¡.,:;":
            f = f.replace(ch, " ")
        words = f.split()
        if not words:
            continue
        first = words[0]
        if first in _WARMUP_OPEN_WORDS:
            return True
        if first == "por" and len(words) > 1 and words[1] in ("qué", "que"):
            return True

    # 2. Framing declarativo: "preguntando/preguntarles/preguntar cómo/qué/dónde/..."
    interrogatives = "cómo|como|qué|dónde|donde|cuándo|cuando|por\\s+qué|cuál|cual|cuántos?|cuánt[ao]s?|quién|quien"
    framing_pattern = r'(?:pregunt\w+|quer(?:emos|íamos)|vamos\s+a\s+pregunt\w+|averiguar)\s+(?:' + interrogatives + r')\b'
    if _re.search(framing_pattern, t):
        return True

    return False


def _warmup_has_bad_start(text: str) -> bool:
    """True si el texto arranca con negación/afirmación binaria."""
    if not text:
        return False
    t = text.lstrip().lstrip("¿¡").lstrip()
    for ch in ",.:;":
        t = t.replace(ch, " ")
    words = t.lower().split()
    if not words:
        return False
    return words[0] in _WARMUP_BAD_STARTS


def _enforce_warmup_matches_hook_type(result: dict) -> list[str]:
    """Si el hook es pregunta ABIERTA (cómo/qué/dónde/...), el warm-up (primer clip
    post-hook) no puede arrancar con negación/afirmación binaria (sí/no/casi/nunca).
    Si detecta ese caso, busca un candidato válido en la misma versión y swappea.

    Universal — detecta tipo de hook por palabras textuales, no por tema."""
    logs: list[str] = []
    highlights = result.get("highlights", []) or []
    by_id = {h.get("id"): h for h in highlights if h.get("id")}
    versions = result.get("versions", {}) or {}

    for vname, v in versions.items():
        if not isinstance(v, dict):
            continue
        clip_ids = list(v.get("clip_ids") or [])
        if len(clip_ids) < 2:
            continue

        hook_idx = -1
        for i, cid in enumerate(clip_ids):
            h = by_id.get(cid)
            if h and (h.get("role_candidate") or "").lower() == "hook":
                hook_idx = i
        if hook_idx < 0 or hook_idx + 1 >= len(clip_ids):
            continue

        hook = by_id.get(clip_ids[hook_idx])
        warmup = by_id.get(clip_ids[hook_idx + 1])
        if not hook or not warmup:
            continue

        if not _warmup_hook_is_open(hook.get("text", "")):
            continue  # hook binario — sí/no es respuesta válida
        if not _warmup_has_bad_start(warmup.get("text", "")):
            continue  # warm-up OK

        warmup_id = warmup.get("id")
        later_ids = clip_ids[hook_idx + 2:]
        candidates = []
        for cid in later_ids:
            c = by_id.get(cid)
            if not c:
                continue
            role = (c.get("role_candidate") or "").lower()
            if role in ("hook", "close"):
                continue
            if _warmup_has_bad_start(c.get("text", "")):
                continue
            candidates.append(c)

        if not candidates:
            logs.append(f"{vname}: hook abierto + warm-up '{warmup_id}' arranca con negación, pero no hay reemplazo en la versión")
            continue

        candidates.sort(key=lambda c: -float(c.get("score") or 0))
        new_warmup = candidates[0]
        new_id = new_warmup.get("id")
        old_pos = hook_idx + 1
        new_pos = clip_ids.index(new_id)
        clip_ids[old_pos], clip_ids[new_pos] = clip_ids[new_pos], clip_ids[old_pos]
        v["clip_ids"] = clip_ids
        logs.append(f"{vname}: hook abierto → warm-up '{warmup_id}' (arrancaba '{warmup.get('text','')[:40]}...') swap con '{new_id}'")

    return logs


def _warn_hook_not_from_editor_match(result: dict, editor_q_primary: str, transcripts: dict) -> list[str]:
    """Warn si el editor declaró pregunta principal y el hook elegido NO viene de un crudo
    hook-limpio con match textual. No swappea — en general no hay highlight pregenerado con
    el seg_id correcto. Solo lo visibiliza para que el editor lo vea y re-analice si quiere."""
    logs: list[str] = []
    q = (editor_q_primary or "").strip()
    if not q:
        return logs
    hook_crudos = detect_clean_question_crudos(transcripts)
    matches = find_hook_candidates_for_editor_question(q, transcripts, hook_crudos, top_n=8)
    hook_clean_matches = [m for m in matches if m["is_hook_clean"]]
    if not hook_clean_matches:
        return logs
    highlights = result.get("highlights", []) or []
    by_id = {h.get("id"): h for h in highlights if h.get("id")}
    versions = result.get("versions", {}) or {}
    match_seg_ids = {m["segment_id"] for m in hook_clean_matches}
    for vname, v in versions.items():
        clip_ids = v.get("clip_ids") or []
        if not clip_ids:
            continue
        first_h = by_id.get(clip_ids[0])
        if not first_h:
            continue
        if (first_h.get("role_candidate") or "").lower() != "hook":
            continue
        first_segs = set(first_h.get("segment_ids", []) or [])
        if first_segs & match_seg_ids:
            continue
        best = hook_clean_matches[0]
        logs.append(
            f"{vname}: hook '{first_h.get('id')}' no es de crudo hook-limpio; "
            f"sugerido por match con pregunta declarada: [{best['segment_id']}] \"{best['text'][:60]}\""
        )
    return logs


def _override_leitmotiv_from_editor(result: dict, editor_context: str, editor_q_primary: str) -> list[str]:
    """Si el editor declaró CONTEXTO DEL VIDEO, sobreescribe el campo `leitmotiv`
    con ese texto literal. El LLM tiende a parafrasear/expandir incluso cuando se
    le pide copiar literal — esto honra la declaración del editor."""
    logs: list[str] = []
    ctx = (editor_context or "").strip()
    q = (editor_q_primary or "").strip()
    if not ctx and not q:
        return logs
    desired = ctx or q
    current = (result.get("leitmotiv") or "").strip()
    if current != desired:
        result["leitmotiv"] = desired
        logs.append(f"leitmotiv sobrescrito con declaración del editor (LLM había emitido: '{current[:80]}...')")
    return logs


def _check_joya_close_distinct(result: dict) -> list[str]:
    """Warn (no bloqueante) si narrative_arc.joya y narrative_arc.close apuntan al
    mismo highlight_id. Señal de que el LLM diluyó el cierre reutilizando el gold
    del cuerpo. No se corrige — solo se visibiliza en consola."""
    logs: list[str] = []
    arc = result.get("narrative_arc") or {}
    if not isinstance(arc, dict):
        return logs
    def _extract_id(s) -> str:
        if not isinstance(s, str) or not s.strip():
            return ""
        t = s.strip().split()[0]
        return t if (t.startswith("h") and t[1:].isdigit()) else ""
    jid = _extract_id(arc.get("joya") or "")
    cid = _extract_id(arc.get("close") or "")
    if jid and cid and jid == cid:
        logs.append(f"joya y close colapsaron al mismo clip ({jid}) — el cierre pierde punch; considerá separarlos")
    return logs


def _dedupe_highlights_by_text(highlights: list[dict]) -> tuple[list[dict], list[str]]:
    """Drop highlights duplicados por texto (bug típico de Gemini Flash-lite que
    replica el mismo clip con distintos IDs). Conserva el de mayor score."""
    log: list[str] = []
    by_text: dict[str, dict] = {}
    for h in highlights:
        t = (h.get("text") or "").strip().lower()
        if not t:
            continue
        prev = by_text.get(t)
        if not prev:
            by_text[t] = h
            continue
        # Keep mejor score
        if float(h.get("score") or 0) > float(prev.get("score") or 0):
            by_text[t] = h
    kept = list(by_text.values())
    dropped = len(highlights) - len(kept)
    if dropped > 0:
        log.append(f"dedup highlights por texto: {len(highlights)} → {len(kept)} (dropped {dropped} duplicados)")
    return kept, log


def _validate_contiguous_segments_by_index(highlights: list[dict], seg_index: dict) -> tuple[list[dict], list[str]]:
    """Chequeo post-resolve: los segment_ids de un highlight tienen que ser CONSECUTIVOS
    por índice (no solo contiguos por tiempo). Si hay índices faltantes entre medio
    que son preguntas del entrevistador, el highlight se recorta al primer grupo
    consecutivo sin saltos. Esto previene que un clip incluya interrupciones del
    entrevistador que quedan invisibles para el espectador del reel pero generan
    cortes raros en el video."""
    log: list[str] = []
    kept: list[dict] = []
    for h in highlights:
        sids = h.get("segment_ids") or []
        if len(sids) <= 1:
            kept.append(h)
            continue
        # parsear sX_NNN → (crudo, idx). Ej: s6_010 → (6, 10)
        parsed = []
        bad = False
        for sid in sids:
            try:
                crudo_part, idx_part = sid.split("_", 1)
                crudo = crudo_part[1:] if crudo_part.startswith("s") else crudo_part
                idx = int(idx_part)
                parsed.append((crudo, idx, sid))
            except Exception:
                bad = True
                break
        if bad:
            kept.append(h)
            continue
        # detectar primer salto de índice
        first_break = None
        for i in range(1, len(parsed)):
            if parsed[i][0] != parsed[0][0]:
                first_break = i
                break
            if parsed[i][1] != parsed[i - 1][1] + 1:
                first_break = i
                break
        if first_break is None:
            kept.append(h)
            continue
        # Hay salto — chequear si los índices saltados contienen una pregunta
        crudo = parsed[0][0]
        missing_range = range(parsed[first_break - 1][1] + 1, parsed[first_break][1])
        missing_has_question = False
        for missing_idx in missing_range:
            missing_sid = f"s{crudo}_{missing_idx:03d}"
            ms = seg_index.get(missing_sid)
            if not ms:
                continue
            txt = (ms.get("text") or "").strip()
            if txt.startswith("¿") or txt.endswith("?"):
                missing_has_question = True
                break
        if not missing_has_question:
            kept.append(h)
            continue
        # Truncar al primer grupo consecutivo
        kept_sids = [p[2] for p in parsed[:first_break]]
        new_segs = [seg_index[s] for s in kept_sids if s in seg_index]
        if not new_segs:
            log.append(f"{h.get('id', '?')}: segments no consecutivos con pregunta entremedio — dropeado (sin fallback)")
            continue
        h["segment_ids"] = kept_sids
        h["start"] = new_segs[0]["start"]
        h["end"] = new_segs[-1]["end"]
        h["text"] = " ".join(s["text"] for s in new_segs).strip()
        log.append(f"{h.get('id', '?')}: segments no consecutivos (índice faltante es pregunta del entrevistador) — truncado a {kept_sids} \"{h['text'][:50]}\"")
        kept.append(h)
    return kept, log


def _drop_repetitive_highlights(highlights: list[dict]) -> tuple[list[dict], list[str]]:
    """Drop highlights cuyo texto contiene una sub-frase ≥3 palabras literalmente
    duplicada (bug típico de Whisper con tartamudeos o re-transcripción)."""
    log: list[str] = []
    kept: list[dict] = []
    for h in highlights:
        text = (h.get("text") or "").strip().lower()
        if not text:
            kept.append(h)
            continue
        words = text.split()
        if len(words) < 6:
            kept.append(h)
            continue
        dup = None
        for ngram_len in (5, 4, 3):
            seen = set()
            for i in range(len(words) - ngram_len + 1):
                ng = tuple(words[i:i + ngram_len])
                if ng in seen:
                    dup = " ".join(ng)
                    break
                seen.add(ng)
            if dup:
                break
        if dup:
            log.append(f"{h.get('id', '?')}: repetición Whisper detectada ('{dup}') — dropeado")
            continue
        kept.append(h)
    return kept, log


def _validate_highlights_word_level(highlights: list[dict], transcripts: dict, min_score: int = 60) -> tuple[list[dict], list[str]]:
    """Safety net post-resolución: verifica que el texto de cada highlight realmente
    exista en el rango TC del transcript (fuzzy match contra words en ese rango).
    Si score < min_score, descartamos el highlight.
    """
    try:
        from rapidfuzz import fuzz
    except ImportError:
        return highlights, ["[warn] rapidfuzz no disponible, skip word-level validation"]

    def norm(s: str) -> str:
        import re as _re
        s = _re.sub(r"[¿¡!?.,:;\"'“”‘’()\-—]", " ", (s or "").lower())
        return _re.sub(r"\s+", " ", s).strip()

    log = []
    out = []
    for h in highlights:
        crudo = (h.get("crudo") or "").strip()
        # strip extensión si el LLM la metió
        for ext in (".mov", ".MOV", ".mp4", ".MP4", ".m4v", ".M4V"):
            if crudo.endswith(ext):
                crudo = crudo[: -len(ext)]
                break
        if crudo not in transcripts:
            log.append(f"{h.get('id', '?')}: crudo '{crudo}' no existe — descartado")
            continue
        words = transcripts[crudo].get("words", [])
        s, e = float(h.get("start", 0)), float(h.get("end", 0))
        # tolerancia de 0.3s en los bordes
        in_range = [w for w in words if w["start"] >= s - 0.3 and w["end"] <= e + 0.3]
        if not in_range:
            log.append(f"{h.get('id', '?')}: sin words en TC [{s:.2f}-{e:.2f}] — descartado")
            continue
        actual = norm(" ".join(w["word"] for w in in_range))
        expected = norm(h.get("text", ""))
        if not expected:
            out.append(h)
            continue
        score = fuzz.token_sort_ratio(expected, actual)
        if score < min_score:
            log.append(f"{h.get('id', '?')}: texto no matchea transcript en TC [{s:.2f}-{e:.2f}] "
                       f"(score={score}) — descartado. Esperaba: \"{expected[:60]}\" | Actual: \"{actual[:60]}\"")
            continue
        out.append(h)
    return out, log


def _validate_leitmotiv_scope(highlights: list[dict], versions: dict, qa_map: dict[str, dict[int, int]],
                               leitmotiv_qids: dict, seg_index: dict) -> tuple[list[dict], dict, list[str]]:
    """Filtra answers/close cuyo Q# no está en leitmotiv_qids_by_crudo declarado por el LLM.
    El hook se respeta siempre. Dedup de clip_ids también acá.
    """
    log = []
    if not leitmotiv_qids:
        log.append("sin leitmotiv_qids_by_crudo — skip validation de scope")
        # todavía hacemos dedupe
        for v in versions.values():
            seen = set()
            deduped = []
            for cid in v.get("clip_ids", []):
                if cid in seen:
                    continue
                seen.add(cid)
                deduped.append(cid)
            if len(deduped) != len(v.get("clip_ids", [])):
                log.append(f"dedupe clip_ids: {len(v['clip_ids'])} → {len(deduped)}")
            v["clip_ids"] = deduped
        return highlights, versions, log

    # normalizar leitmotiv_qids a {str_crudo: set[int]}
    allowed = {}
    for k, v in leitmotiv_qids.items():
        try:
            allowed[str(k)] = {int(q) for q in v}
        except (ValueError, TypeError):
            allowed[str(k)] = set()

    dropped_ids = set()
    for h in highlights:
        role = (h.get("role_candidate") or "").lower()
        if role == "hook":
            continue  # el hook se respeta siempre
        crudo = str(h.get("crudo", "")).strip()
        for ext in (".mov", ".MOV", ".mp4", ".MP4", ".m4v", ".M4V"):
            if crudo.endswith(ext):
                crudo = crudo[:-len(ext)]
                break
        if crudo not in qa_map:
            continue
        # Q# del primer segmento del highlight
        sids = h.get("segment_ids") or []
        if not sids:
            continue
        first_sid = sids[0]
        seg_info = seg_index.get(first_sid)
        if not seg_info:
            continue
        seg_q = qa_map[crudo].get(seg_info["idx"])
        if seg_q is None or seg_q == 0:
            continue  # no pudimos determinar Q# o es intro
        allowed_for_crudo = allowed.get(crudo, set())
        if allowed_for_crudo and seg_q not in allowed_for_crudo:
            log.append(f"{h.get('id', '?')} (crudo={crudo}, role={role}) → Q#{seg_q} "
                       f"NO está en leitmotiv_qids={sorted(allowed_for_crudo)} — descartado (clip responde a otra pregunta)")
            dropped_ids.add(h["id"])

    # filtrar highlights y clip_ids
    if dropped_ids:
        highlights = [h for h in highlights if h.get("id") not in dropped_ids]
    for vname, v in versions.items():
        orig = v.get("clip_ids", [])
        # filter dropped + dedupe preservando orden
        seen = set()
        deduped = []
        for cid in orig:
            if cid in dropped_ids:
                continue
            if cid in seen:
                continue
            seen.add(cid)
            deduped.append(cid)
        if len(deduped) != len(orig):
            log.append(f"{vname}: clip_ids {len(orig)} → {len(deduped)} (scope-drop + dedupe)")
        v["clip_ids"] = deduped

    return highlights, versions, log


def _is_hook_role(h: dict) -> bool:
    """Hook/pregunta. Acepta 'hook' (preset nuevo) y 'question_intro' (legacy)."""
    return h.get("role_candidate", "") in ("hook", "question_intro")


def _enforce_structure(result: dict, primary: dict | None, secondaries: list[dict]) -> dict:
    """Post-valida el output del LLM.

    Modo normal (primary=None): un solo leitmotiv/pregunta.
      - Hooks solo al principio de clip_ids (antes de cualquier answer/close).
      - Si el LLM puso más de una pregunta-hook, se conserva la primera y se descartan las demás.
      - Un hook intruso después de respuestas (re-pregunta) se descarta.

    Modo override manual (primary set vía CLI):
      - Fuerza el clip elegido por el usuario como primer hook.
      - Filtra cualquier otra pregunta-hook no listada.
      - En long, permite secundarias como nuevas preguntas (compat con modo viejo).
    """
    highlights = result.get("highlights", [])
    versions = result.get("versions", {})
    by_id = {h["id"]: h for h in highlights}

    # ---------------- MODO NORMAL ----------------
    if not primary:
        def clean_version(v_name: str):
            v = versions.get(v_name, {})
            clip_ids = v.get("clip_ids", [])
            new_ids = []
            dropped = []
            saw_answer_or_close = False
            kept_question_hook = False
            for cid in clip_ids:
                h = by_id.get(cid)
                if not h:
                    dropped.append(f"{cid}(no-en-pool)")
                    continue
                is_hook = _is_hook_role(h)
                text_is_question = (h.get("text", "").rstrip().endswith("?")
                                    or h.get("text", "").lstrip().startswith("¿"))
                if is_hook:
                    if saw_answer_or_close:
                        dropped.append(f"{cid}(hook-intruso-post-answer)")
                        continue
                    if text_is_question and kept_question_hook:
                        dropped.append(f"{cid}(segunda-pregunta-en-hook)")
                        continue
                    if text_is_question:
                        kept_question_hook = True
                    new_ids.append(cid)
                else:
                    saw_answer_or_close = True
                    new_ids.append(cid)
            if dropped:
                print(f"[enforce] {v_name}: descartados {len(dropped)} → {', '.join(dropped)}")
            v["clip_ids"] = new_ids
            versions[v_name] = v

        clean_version("short")
        clean_version("long")
        result["versions"] = versions
        return result

    # ---------------- MODO OVERRIDE MANUAL (primary vía CLI) ----------------
    primary_hl = _match_highlight_to_question(primary, highlights)
    if not primary_hl:
        primary_hl = _inject_synthetic_question(primary, highlights, block=1)
        by_id[primary_hl["id"]] = primary_hl
        print(f"[enforce] Primary no estaba en pool, inyectado como {primary_hl['id']}.")
    primary_hl["block"] = 1
    primary_hl["role_candidate"] = "hook"

    sec_hls = []
    for i, sec in enumerate(secondaries, start=2):
        hl = _match_highlight_to_question(sec, highlights)
        if not hl:
            hl = _inject_synthetic_question(sec, highlights, block=i)
            by_id[hl["id"]] = hl
            print(f"[enforce] Secundaria #{i-1} no estaba en pool, inyectada como {hl['id']}.")
        hl["block"] = i
        hl["role_candidate"] = "hook"
        sec_hls.append(hl)

    allowed_q_ids_long = {primary_hl["id"]} | {h["id"] for h in sec_hls}
    allowed_q_ids_short = {primary_hl["id"]}

    def filter_version(v_name: str):
        v = versions.get(v_name, {})
        clip_ids = v.get("clip_ids", [])
        # short usa solo primary; long permite secundarias (backward compat del CLI override)
        is_single_q = v_name == "short"
        allowed_qs = allowed_q_ids_short if is_single_q else allowed_q_ids_long
        new_ids = []
        dropped = []
        for cid in clip_ids:
            h = by_id.get(cid)
            if not h:
                dropped.append(f"{cid}(no-en-pool)")
                continue
            if _is_hook_role(h):
                if cid not in allowed_qs:
                    dropped.append(f"{cid}(hook-no-permitido)")
                    continue
            new_ids.append(cid)

        if primary_hl["id"] in new_ids:
            new_ids.remove(primary_hl["id"])
        new_ids.insert(0, primary_hl["id"])

        if dropped:
            print(f"[enforce] {v_name}: descartados {len(dropped)} → {', '.join(dropped)}")
        v["clip_ids"] = new_ids
        versions[v_name] = v

    filter_version("short")
    filter_version("long")
    result["versions"] = versions
    result["highlights"] = highlights
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="CALLE")
    ap.add_argument("--model", default=None, help="override preset.llm_model")
    ap.add_argument("--provider", default=None,
                    help="override preset.llm_provider: 'gemini', 'claude', 'claude_code'")
    ap.add_argument("--primary-question", default="",
                    help="pregunta principal: 'crudo|start|end' (del transcript)")
    ap.add_argument("--secondary-question", action="append", default=[],
                    help="pregunta secundaria: 'crudo|start|end' — repetir flag hasta 3 veces")
    ap.add_argument("--reorder-only", action="store_true",
                    help="Reusa pool existente, solo re-emite versions (llamada LLM corta)")
    ap.add_argument("--refinement-pass", action="store_true",
                    help="Doble pasada al LLM: draft + critique & refine. Cuesta 2x tokens.")
    ap.add_argument("--revalidate-only", action="store_true",
                    help="Sin llamada al LLM. Reusa highlights.json + aplica --use-qids / --frozen-clips.")
    ap.add_argument("--use-qids", default="",
                    help="Override leitmotiv_qids_by_crudo. Formato: '1:1,2,3;7:1,2,3,4'")
    ap.add_argument("--frozen-clips", default="",
                    help="Clips a preservar en cada versión. Formato: 'short:h01,h07;long:h01,h12'")
    ap.add_argument("--editor-context", default="",
                    help="Contexto de la entrevista declarado por el editor (texto libre)")
    ap.add_argument("--editor-q-primary", default="",
                    help="Pregunta principal declarada por el editor (eje del short, arranque de ambas versiones)")
    ap.add_argument("--editor-q-secondary", default="",
                    help="Preguntas secundarias (una por línea). Ocupan 35-50% del long, no aparecen en short.")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")

    preset = load_preset(args.preset)
    if args.provider:
        preset["llm_provider"] = args.provider  # override runtime, no persiste a disco
    model = args.model or preset.get("llm_model", "gemini-2.0-flash")

    transcripts = load_all_transcripts()
    features = load_all_features()
    references = load_references()

    if not transcripts:
        raise SystemExit("No hay transcripts. Corré transcribe primero.")

    # Parse flags de modos avanzados
    use_qids_override = _parse_use_qids(args.use_qids)
    frozen_clips = _parse_frozen_clips(args.frozen_clips)

    # ---------------- MODO: REVALIDATE-ONLY (sin LLM) ----------------
    if args.revalidate_only:
        existing_path = ANALYSIS_DIR / "highlights.json"
        if not existing_path.exists():
            raise SystemExit("No hay analysis/highlights.json previo para revalidar.")
        print(f"[analyze] MODO REVALIDATE-ONLY (sin llamada al LLM)")
        result = json.loads(existing_path.read_text(encoding="utf-8"))
        if use_qids_override:
            print(f"[analyze] override leitmotiv_qids: {use_qids_override}")
            result["leitmotiv_qids_by_crudo"] = use_qids_override
        highlights = result.get("highlights", [])
        versions = result.get("versions", {})
        seg_index = build_segment_index(transcripts)
        # Si highlights vienen sin start/end/text resueltos (caso: escritos por un LLM externo
        # que solo conoce los segment_ids), resolverlos ahora. Idempotente si ya están resueltos.
        needs_resolve = any(
            not isinstance(h.get("start"), (int, float)) or not isinstance(h.get("end"), (int, float))
            for h in highlights
        )
        if needs_resolve:
            print("[analyze] highlights sin TCs resueltos — corriendo resolve_segment_ids...")
            for m in _normalize_role_candidate(highlights):
                print(f"[roles] {m}")
            highlights, resolve_log = _resolve_segment_ids(highlights, seg_index)
            for m in resolve_log:
                print(f"[resolve] {m}")
            highlights, contig_log = _validate_contiguous_segments_by_index(highlights, seg_index)
            for m in contig_log:
                print(f"[contig] {m}")
            for m in _extend_for_completeness(highlights, seg_index):
                print(f"[extend] {m}")
            highlights, conj_log = _strip_conjunction_prefix(highlights, seg_index)
            for m in conj_log:
                print(f"[conj] {m}")
            highlights, rep_log = _drop_repetitive_highlights(highlights)
            for m in rep_log:
                print(f"[rep] {m}")
            # Reconstruir clip_ids sacando highlights dropeados
            valid_ids = {h["id"] for h in highlights if "id" in h}
            for v in versions.values():
                if isinstance(v, dict):
                    v["clip_ids"] = [cid for cid in v.get("clip_ids", []) if cid in valid_ids]
        qa_map = build_qa_map(transcripts)
        highlights, versions, scope_log = _validate_leitmotiv_scope(
            highlights, versions, qa_map, result.get("leitmotiv_qids_by_crudo", {}), seg_index,
        )
        for m in scope_log:
            print(f"[scope] {m}")
        # Aplicar clips congelados si hay
        if frozen_clips:
            for vname, fids in frozen_clips.items():
                v = versions.get(vname, {})
                cur = v.get("clip_ids", [])
                for fid in fids:
                    if fid not in cur:
                        cur.append(fid)
                        print(f"[frozen] {vname}: agregado {fid}")
                v["clip_ids"] = cur
        result["highlights"] = highlights
        result["versions"] = versions
        for m in _enforce_single_hook(result):
            print(f"[hook-one] {m}")
        for m in _enforce_cap_per_crudo(result):
            print(f"[cap] {m}")
        for m in _swap_long_hook_for_short(result):
            print(f"[hook-dur] {m}")
        for m in _enforce_duration_bounds(result, preset):
            print(f"[dur] {m}")
        for m in _enforce_warmup_matches_hook_type(result):
            print(f"[warm-up] {m}")
        for m in _check_joya_close_distinct(result):
            print(f"[arc-warn] {m}")
        versions = result["versions"]
        # Escribir + re-generar CSVs
        existing_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        _save_history(result)
        for vname in ("short", "long"):
            if vname in versions:
                write_csv_version(highlights, versions[vname], ROOT / f"guion_{vname}.csv", vname)
        print("[analyze] revalidate-only terminado. CSVs regenerados.")
        return

    # ---------------- MODO: REORDER-ONLY (LLM corto) ----------------
    if args.reorder_only:
        existing_path = ANALYSIS_DIR / "highlights.json"
        if not existing_path.exists():
            raise SystemExit("No hay analysis/highlights.json previo para reordenar.")
        print(f"[analyze] MODO REORDER-ONLY (LLM corto, reusa pool)")
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        reorder_prompt = _build_reorder_prompt(existing, frozen_clips)
        (ANALYSIS_DIR / "last_prompt.txt").write_text(reorder_prompt, encoding="utf-8")
        result_new = call_llm(preset, reorder_prompt, model)
        # Mantener pool original, solo actualizar versions
        existing["versions"] = result_new.get("versions", existing.get("versions", {}))
        result = existing
        # Re-validar scope con los qids originales
        highlights = result.get("highlights", [])
        seg_index = build_segment_index(transcripts)
        qa_map = build_qa_map(transcripts)
        highlights, versions, scope_log = _validate_leitmotiv_scope(
            highlights, result.get("versions", {}), qa_map,
            result.get("leitmotiv_qids_by_crudo", {}), seg_index,
        )
        for m in scope_log:
            print(f"[scope] {m}")
        result["highlights"] = highlights
        result["versions"] = versions
        for m in _enforce_single_hook(result):
            print(f"[hook-one] {m}")
        for m in _enforce_cap_per_crudo(result):
            print(f"[cap] {m}")
        for m in _swap_long_hook_for_short(result):
            print(f"[hook-dur] {m}")
        for m in _enforce_duration_bounds(result, preset):
            print(f"[dur] {m}")
        for m in _enforce_warmup_matches_hook_type(result):
            print(f"[warm-up] {m}")
        for m in _check_joya_close_distinct(result):
            print(f"[arc-warn] {m}")
        versions = result["versions"]
        existing_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        _save_history(result)
        for vname in ("short", "long"):
            if vname in versions:
                write_csv_version(highlights, versions[vname], ROOT / f"guion_{vname}.csv", vname)
        print("[analyze] reorder-only terminado.")
        return

    # Resolver preguntas obligatorias (si el usuario las seleccionó en la UI)
    all_qs = extract_questions(transcripts)
    primary = resolve_question(parse_question_spec(args.primary_question), all_qs)
    if args.primary_question and not primary:
        print(f"[analyze] ⚠ primary-question no matcheó transcript, se ignora: {args.primary_question}")
    secondaries: list[dict] = []
    for s in args.secondary_question[:3]:  # tope 3
        spec = parse_question_spec(s)
        hit = resolve_question(spec, all_qs)
        if hit:
            secondaries.append(hit)
        else:
            print(f"[analyze] ⚠ secondary-question no matcheó transcript, se ignora: {s}")

    print(f"[analyze] preset={preset['name']} model={model}  {len(transcripts)} crudos, {len(references)} refs")
    if primary:
        print(f"[analyze] pregunta principal: {primary['crudo']} [{primary['start']:.2f}→{primary['end']:.2f}] \"{primary['text'][:60]}\"")
        for i, s in enumerate(secondaries, 1):
            print(f"[analyze] secundaria #{i}: {s['crudo']} [{s['start']:.2f}→{s['end']:.2f}] \"{s['text'][:60]}\"")

    user_prompt = build_user_prompt(
        transcripts, features, references, preset, primary, secondaries,
        editor_context=args.editor_context,
        editor_q_primary=args.editor_q_primary,
        editor_q_secondary=args.editor_q_secondary,
    )
    # Inyectar clips congelados si hay (H3)
    if frozen_clips:
        user_prompt = user_prompt + _render_frozen_instruction(frozen_clips)
        print(f"[analyze] clips congelados: {frozen_clips}")

    ANALYSIS_DIR.mkdir(exist_ok=True)
    (ANALYSIS_DIR / "last_prompt.txt").write_text(user_prompt, encoding="utf-8")

    result = call_llm(preset, user_prompt, model)

    # Segunda pasada opcional (E2)
    if args.refinement_pass:
        result = _refinement_pass(preset, result, user_prompt, model)

    # Override directo: el LLM tiende a parafrasear el contexto del editor — sobreescribimos
    for m in _override_leitmotiv_from_editor(result, args.editor_context, args.editor_q_primary):
        print(f"[editor] {m}")
    for m in _warn_hook_not_from_editor_match(result, args.editor_q_primary, transcripts):
        print(f"[editor-hook] {m}")

    # Resolver segment_ids → TCs exactos (elimina alucinación de floats)
    seg_index = build_segment_index(transcripts)
    highlights = result.get("highlights", [])
    for m in _normalize_role_candidate(highlights):
        print(f"[roles] {m}")
    highlights, resolve_log = _resolve_segment_ids(highlights, seg_index)
    for m in resolve_log:
        print(f"[resolve] {m}")

    # Validar contigüidad POR ÍNDICE: si hay preguntas del entrevistador entre segments
    # del highlight, truncar al primer grupo consecutivo.
    highlights, contig_log = _validate_contiguous_segments_by_index(highlights, seg_index)
    for m in contig_log:
        print(f"[contig] {m}")

    # Extender segment_ids si el texto no cierra idea (termina en conjunción/sin punto)
    for m in _extend_for_completeness(highlights, seg_index):
        print(f"[extend] {m}")

    # Caso quirúrgico: clips que arrancan con 'y'/'e' (conjunción copulativa pura,
    # sin excepción refiere a oración anterior fuera del clip).
    highlights, conj_log = _strip_conjunction_prefix(highlights, seg_index)
    for m in conj_log:
        print(f"[conj] {m}")

    # Dedup highlights duplicados por texto idéntico (bug flash-lite)
    highlights, dedup_log = _dedupe_highlights_by_text(highlights)
    for m in dedup_log:
        print(f"[dedup] {m}")

    # Drop highlights con repetición Whisper (sub-frases duplicadas literal)
    highlights, rep_log = _drop_repetitive_highlights(highlights)
    for m in rep_log:
        print(f"[rep] {m}")

    # Validación de scope del leitmotiv: cada answer/close debe responder a un Q# declarado
    # por el LLM como parte del leitmotiv. Si Q# real del segmento NO está en la lista → drop.
    qa_map = build_qa_map(transcripts)
    leitmotiv_qids = result.get("leitmotiv_qids_by_crudo") or {}
    highlights, versions_tmp, scope_log = _validate_leitmotiv_scope(
        highlights, result.get("versions", {}), qa_map, leitmotiv_qids, seg_index,
    )
    result["versions"] = versions_tmp
    for m in scope_log:
        print(f"[scope] {m}")

    # Safety net: validar que el texto realmente exista en el TC resuelto
    highlights, validate_log = _validate_highlights_word_level(highlights, transcripts)
    for m in validate_log:
        print(f"[validate] {m}")

    # Reconstruir clip_ids sacando highlights descartados (word-level drops)
    valid_ids = {h["id"] for h in highlights if "id" in h}
    for v in result.get("versions", {}).values():
        orig = v.get("clip_ids", [])
        v["clip_ids"] = [cid for cid in orig if cid in valid_ids]
        dropped_from_v = [cid for cid in orig if cid not in valid_ids]
        if dropped_from_v:
            print(f"[validate] descartados de clip_ids: {dropped_from_v}")

    # Trim muletillas iniciales en answers/close (lista conservadora)
    trim_log = _trim_leading_filler(highlights, transcripts)
    for m in trim_log:
        print(f"[trim] {m}")

    # Feature bonus programático (criterio secundario de desempate, no altera score LLM)
    _apply_feature_bonus(highlights, features)

    result["highlights"] = highlights
    result = _enforce_structure(result, primary, secondaries)

    # Fallback: si el LLM se cortó y no generó versions, armamos versions desde el pool
    # (por score, distribuyendo crudos). Va ANTES del write_text para que el JSON
    # tenga las versiones correctas.
    versions = result.get("versions", {})
    if highlights and not versions.get("short", {}).get("clip_ids"):
        print("[analyze] Armando versions fallback desde el pool de highlights.")
        sorted_h = sorted(highlights, key=lambda h: -float(h.get("score") or 0))
        def fill(target_s: float, max_per_crudo: int = 2):
            out, acc, crudo_count = [], 0.0, {}
            for h in sorted_h:
                d = float(h.get("end", 0)) - float(h.get("start", 0))
                c = str(h.get("crudo", "")).strip()
                if crudo_count.get(c, 0) >= max_per_crudo:
                    continue
                if acc + d > target_s:
                    continue
                out.append(h["id"])
                crudo_count[c] = crudo_count.get(c, 0) + 1
                acc += d
                if acc >= target_s * 0.9:
                    break
            return {"duration_s": round(acc, 1), "clip_ids": out, "rationale": "auto-armado por fallback (mayor score, ≤2 por crudo)"}
        versions = {"short": fill(60), "long": fill(90)}
        result["versions"] = versions

    # Enforcement de reglas ya declaradas en el prompt (el LLM a veces las ignora).
    for m in _enforce_single_hook(result):
        print(f"[hook-one] {m}")
    for m in _enforce_cap_per_crudo(result):
        print(f"[cap] {m}")
    for m in _swap_long_hook_for_short(result):
        print(f"[hook-dur] {m}")
    for m in _enforce_duration_bounds(result, preset):
        print(f"[dur] {m}")
    for m in _enforce_warmup_matches_hook_type(result):
        print(f"[warm-up] {m}")
    for m in _check_joya_close_distinct(result):
        print(f"[arc-warn] {m}")

    (ANALYSIS_DIR / "highlights.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _save_history(result)

    highlights = result.get("highlights", [])
    versions = result.get("versions", {})

    print(f"\n{'='*60}")
    print(f"Análisis: {result.get('analysis', '')}")
    print(f"{'='*60}\n")

    for vname in ("short", "long"):
        if vname not in versions:
            print(f"[warn] falta versión {vname} en respuesta LLM")
            continue
        out_path = ROOT / f"guion_{vname}.csv"
        write_csv_version(highlights, versions[vname], out_path, vname)

    print(f"\nPool completo: {len(highlights)} highlights → analysis/highlights.json")


if __name__ == "__main__":
    main()

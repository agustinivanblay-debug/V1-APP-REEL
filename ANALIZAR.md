# Analizar reels callejeros — instrucciones para Claude Code

Sos el modelo que analiza los transcripts y arma short + long del reel.

El flujo viejo usaba `claude -p` como subprocess desde Gradio pero es demasiado lento por el overhead del CLI. Este flujo te da control completo usando el chat normal de Claude Code sobre esta carpeta.

---

## Qué hacer

### Paso 1 — Leer contexto

1. `pipeline/presets/CALLE.json` → el campo `llm_system_prompt` es tu guía editorial completa: persona del editor, workflow de 5 pasos, 5 reglas duras, schema JSON de salida. **Leelo completo antes de arrancar, respetá cada sección.**
2. Todos los archivos de `transcripts/*.json` → son los crudos con segmentos Whisper word-level. El nombre del archivo sin `.json` es el `crudo_id` (o `stem`) que usás en el JSON de salida.
3. (Opcional) `features/*.json` → flags `pause_after_s`, `pause_before_s`, `is_short_phrase` por segmento. Criterio secundario de desempate.
4. (Opcional) `references/*.json` → reels previos del usuario como few-shot de estilo. Si existen, tomalos en cuenta.

### Paso 2 — Razonar

Seguí el workflow de 5 pasos del preset, exactamente:

1. **Triage técnico** + `leitmotiv_qids_by_crudo` (qué Q#s de cada crudo son del leitmotiv).
2. **Clips de oro con tipología**: 3-5 clips. Al menos UNO con `role_candidate=close`.
3. **Ordenar por ritmo** + armar `narrative_arc` (hook / warm_up / extremos / respiro / joya / close). Respiro es opcional, los otros 5 obligatorios.
4. **Self-review** contra la checklist del paso 4 del preset.
5. **Emitir** el JSON final.

### Paso 3 — Escribir `analysis/highlights.json`

Schema exacto (ver también el ejemplo al final del `llm_system_prompt` del preset):

```json
{
  "leitmotiv": "…",
  "narrative_arc": {"hook": "…", "warm_up": "…", "extremos": "…", "respiro": "…", "joya": "…", "close": "…"},
  "context_crudo": {"id": "…", "reason": "…"} | null,
  "discarded_crudos": [{"id": "…", "reason": "…"}],
  "leitmotiv_qids_by_crudo": {"1": [1,2,3], "7": [1,2,3,4]},
  "hook_rationale": "…",
  "order_rationale": "…",
  "gold_clips": [{"highlight_id": "h05", "typology": "humor|surprise|quote|contrast|reflexive|ironic", "note": "…"}],
  "analysis": "…",
  "highlights": [
    {"id": "h01", "segment_ids": ["s7_000"], "score": 0.95,
     "role_candidate": "hook|answer|close",
     "typology": "hook|opening_affirm|gold|contrast_pair|pacing_filler|breath_beat|close",
     "gold_subtype": "humor|surprise|quote|contrast|reflexive|ironic" | null,
     "reason": "…"}
  ],
  "versions": {
    "short": {"duration_s": 58.3, "clip_ids": ["h01","h03","h08","h05","h14","h22"], "rationale": "…"},
    "long":  {"duration_s": 89.1, "clip_ids": ["h02","h03","h08","h11","h05","h14","h17","h22"], "rationale": "…"}
  }
}
```

**Importante:**
- **No inventes** `start`/`end`. Solo devolvé `segment_ids`. El pipeline los resuelve.
- **Cerrar ideas**: ningún highlight termina en conjunción colgante (`pero`, `que`, `entonces`, `para`, `de`, `y`). Si una idea se extiende en 2-3 segmentos contiguos del Q-A tree, metelos todos en `segment_ids`. Cap answer: 3 segments. Cap close: 4.
- **Repetición Whisper**: si dos segments contiguos repiten la misma frase (bug Whisper), usá SOLO la primera. No los combines.
- **Caps por rol**: hook ≤3 segs / 8 s. Answer ≤3 segs / 9 s. Close ≤4 segs / 15 s.
- **Diversidad**: cap absoluto 4 clips por crudo en cada versión.
- **Gold clips**: ≥1 incluido en `versions.short.clip_ids`, ≥2 en `versions.long.clip_ids`. Al menos 1 con `role_candidate=close` queda como último clip en ambas.
- **Interrogativos (texto con `?`/`¿`)**: solo en hook, nunca en answer/close.

### Paso 4 — Rebuildear videos

Una vez que `analysis/highlights.json` está escrito, corré:

```bash
python pipeline/rebuild_all.py
```

Ese script hace en orden:
1. `analyze.py --revalidate-only`: scope validation + resolve TCs + extend_for_completeness + drop_repetitive + escribe `guion_short.csv` y `guion_long.csv`.
2. `refine_tcs.py` por versión: ancla TCs a word boundaries exactos del transcript.
3. `build_video.py` por versión: MP4 preview (1080×1920 9:16).
4. `build_xml.py` por versión: XML Premiere + FCPXML DaVinci.

Si un paso falla, inspeccioná la salida, arreglá lo que corresponda (generalmente está en `analysis/highlights.json`) y volvé a correr `rebuild_all.py`.

### Paso 5 — Avisame

Cuando termine, avisale al usuario que vaya a http://127.0.0.1:7860, tab **Guion + Generar**. Va a ver los videos, grillas, y el panel de leitmotiv + narrative_arc actualizados.

Si algo no convence editorialmente, el usuario puede pedir cambios puntuales y volvés a editar `highlights.json` + `rebuild_all.py`. El análisis se guarda automáticamente en `analysis/history/` para rollback.

---

## Restricciones

- **No modifiques código del pipeline** a menos que el usuario lo pida explícitamente.
- **No toques** `proxies/`, `features/`, ni `transcripts/` — son inputs, no outputs.
- **Escribí solo** `analysis/highlights.json`. El resto de los archivos (CSVs, MP4s, XMLs) los genera `rebuild_all.py`.
- Si tenés dudas sobre alguna regla editorial, preguntá al usuario antes de emitir.

# Handoff — 2026-04-23

Pegar esto en un nuevo chat para retomar el trabajo donde lo dejamos.

---

## Qué es el proyecto

App local Gradio en `C:\Users\Admin\Desktop\AUTOMATIZAR REELS CALLE` que arma reels de entrevistas callejeras (short ~60s / long ~90s) para TikTok/IG desde crudos transcritos con Whisper. Un LLM (Gemini 2.5 Flash por default, Claude Sonnet via API o CLI opcional) detecta leitmotiv, elige highlights y los ordena. Pipeline final: MP4 preview 1080×1920 + XML para Premiere + FCPXML para DaVinci.

**Regla principal: la herramienta es UNIVERSAL**. Tiene que funcionar para cualquier tema (política, sueños, consumo, miedos, etc.), no solo para el material actual ("cómo se informan los jóvenes").

---

## Estado actual

Material de prueba: 8 crudos (10, 22, 33, 44, 55, 6, 77, 99). Tema del material: cómo se informan los jóvenes.

Último análisis (Gemini 2.5 Flash, single-pass):
- **Short** armado OK, hook corto 1.1s ("¿Vos mirás noticias en tu caso?" del crudo 55).
- **Long** armado PERO dura 45s (debería durar 80-105s).
- Leitmotiv emitido por el LLM: `"La información en la era digital: entre el algoritmo, la desinformación y la búsqueda de contenido relevante"` → **demasiado abstracto**, debería ser simple tipo "cómo se informan los jóvenes hoy".

---

## Lo que anduvo bien en esta sesión (ya mergeado)

### Gestión de crudos en UI
- Grid en la tab Transcribir con columnas `# / Crudo / Duración / Palabras / Estado / 🗑`.
- Click en 🗑 borra el crudo completo: `.mov`, transcript, features, proxy, purga de `analysis/highlights.json`, regenera CSVs + videos.
- Dropzone reubicada abajo del grid como "+ Arrastrá acá".
- Handler: `delete_crudo(stem)` + `on_delete_crudo(evt, df)` (Gradio `SelectData`).

### Hook-limpio detection mejorada
- `detect_clean_question_crudos(transcripts, max_duration=60.0, min_q_count=2)` — thresholds relajados para que crudo 55 (48.5s, 25% interrogativos) cuente como hook-limpio.
- Render del Q-A tree ahora **excluye answers de crudos hook-limpio** (son ensayos del entrevistador, no respuestas reales) y muestra un warning en su lugar.
- Prompt arranca con sección destacada "🎙 CRUDOS HOOK-LIMPIO" listando todas las preguntas y framings disponibles.

### Guardrails nuevos (post-LLM, defensivos)
- `_dedupe_highlights_by_text()` — flash-lite a veces devuelve duplicados.
- `_enforce_cap_per_crudo(cap=4)` — hace cumplir el cap del prompt.
- `_enforce_single_hook()` — un solo hook por versión.
- `_swap_long_hook_for_short(max_dur=3.5)` — swap de hook si es muy largo y hay alternativa corta.
- `_extend_for_completeness()` — extiende segmentos si el texto termina en conjunción.
- `_strip_conjunction_prefix()` — quirúrgico: solo drops "y"/"e" al inicio.
- `_drop_repetitive_highlights()` — filtra repeticiones de Whisper.
- `_trim_leading_filler()` — trimea muletillas iniciales ("eh", "este", "bueno", "más o menos", "a ver", etc.).

### Bug fixes
- Fallback versions ahora persiste en `result["versions"]` antes de escribir el JSON.
- `_normalize_role_candidate()` — mapea "gold"/"opening_affirm"/"warm_up" de vuelta a roles válidos.

### `rebuild_all.py`
- Script CLI: `analyze --revalidate-only → refine_tcs → build_video → build_xml` para cada versión, sin llamar al LLM. Útil para iterar rápido sobre `highlights.json`.

---

## Donde estamos TRABADOS

El usuario listó 6 problemas que persisten después de todas las iteraciones:

### 1. Leitmotiv demasiado abstracto
El LLM emite leitmotivs complejos ("La información en la era digital: entre el algoritmo, la desinformación..."). Debería ser simple, tipo una pregunta: "cómo se informan los jóvenes hoy".

**Propuesta del usuario (aprobada, pendiente implementar)**: agregar un campo de texto en la UI antes de Analizar donde el editor escribe el leitmotiv. Se inyecta al prompt como "LEITMOTIV FIJADO POR EL EDITOR: …" → el LLM no lo infiere, lo usa.

### 2. Long demasiado corto
Long sale 45s (menos que el target del short). Debería ser 80-105s. El fallback/guardrails no llegan al mínimo de duración.

**Idea**: si `sum(dur) < 80` en long, extender con clips del pool no usados antes de aceptar la versión.

### 3. Saltos entre clips del mismo crudo
El orden final a veces tiene `version[i].crudo == version[i+1].crudo`. Rompe ritmo y diversidad.

**Idea**: shuffler post-LLM. Si dos clips consecutivos son del mismo crudo, swap con el siguiente disponible de otro crudo. Prioridad: diversidad > orden original del LLM.

### 4. Respuesta no responde a la pregunta del hook
Ejemplo claro: hook "¿Cómo se informan los chicos hoy?" → primer clip post-hook "no, casi nada yo no veo nada de noticias" (= NO se informa → no responde al "cómo").

**Idea**: regla en prompt + validación programática: el warm-up debe tener su `qid` en el cluster de la pregunta del hook. Si no, swap por otro candidato del pool.

### 5. Respuestas largas que no llevan a nada
Falta ritmo. El LLM elige clips largos por contenido, no por punch.

### 6. Cierre débil + mala detección de gold clips
El close no es memorable. Los gold_clips emitidos no siempre son los mejores del pool.

---

## Plan propuesto (aprobado en principio, no implementado)

Orden de ataque, minimalista:

1. **Leitmotiv como input del editor** (fix para problema 1).
   - Campo de texto en UI antes de Analizar: "Tema central (una línea)".
   - Se inyecta al prompt.
2. **Primer clip post-hook responde al hook** (fix para problema 4).
   - Regla en prompt + validación programática usando `leitmotiv_qids_by_crudo`.
3. **Target duración long 80-105s** (fix para problema 2).
   - Post-proceso: si `sum(dur) < 80`, extender con clips del pool.
4. **No consecutivos del mismo crudo** (fix para problema 3).
   - Shuffler post-LLM.

Cierre débil + gold detection quedan para segunda tanda.

---

## Feedback fuerte del usuario (no olvidar)

- **"Cada vez peor"** — varias iteraciones trajeron retrocesos. Diminishing returns.
- **"No limitar a la LLM con barreras mecánicas o de prompt"** — el usuario prefiere reglas claras en el prompt y dejar al LLM razonar, en vez de guardrails que pisan decisiones editoriales. Se revirtieron: `_fix_leading_reference`, `_cleanup_dangling_refs`, `_enforce_editorial_caps`.
- **"Deja de mover el timeout"** — Claude Code CLI tarda mucho, no insistir con eso. Usar Gemini por default.
- **"Herramienta UNIVERSAL"** — no hardcodear nada específico del material actual en prompt ni en código.
- **Tono**: respuestas cortas, ir al grano, sin repreguntas innecesarias.

---

## Archivos clave

- `pipeline/presets/CALLE.json` — system prompt (~17KB). Contiene persona, workflow 5 pasos, 5 reglas duras, ejemplo canónico ficticio "no podés dormir".
- `pipeline/analyze.py` — ~1400 líneas. LLM call + todos los guardrails + modos CLI.
- `pipeline/app.py` — ~1900 líneas. UI Gradio completa.
- `pipeline/rebuild_all.py` — script de rebuildeo sin LLM.
- `ANALIZAR.md` — instrucciones para que Claude Code opere directamente sobre la carpeta (alternativa al subprocess).
- `analysis/highlights.json` — output del último análisis.
- `guion_short.csv` / `guion_long.csv` — guion LLM raw del último run.

---

## Arranque rápido para el próximo chat

```
Retomo el proyecto de reels callejeros. Está en C:\Users\Admin\Desktop\AUTOMATIZAR REELS CALLE.

Lee primero:
- HANDOFF.md (este archivo) para entender el estado
- SESSION_NOTES.md para detalle de todo el rework previo
- README.md para el panorama general

El siguiente paso aprobado es implementar el plan de 4 items: leitmotiv como input, warm-up responde al hook, target duración long, no consecutivos del mismo crudo. Arrancá por el item 1.

No leas analyze.py ni app.py completos de entrada — son grandes, leé las secciones que necesites cuando las necesites.
```

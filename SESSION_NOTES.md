# Session Notes — abril 2026

Notas para retomar el desarrollo en otro chat. Resume todo lo implementado en la sesión de brainstorm + refactor del preset CALLE y el pipeline.

> **Para retomar rápido**: leé `HANDOFF.md` primero. Es el resumen condensado del estado actual + plan pendiente. Este archivo tiene el detalle histórico de cada sesión.

---

## Contexto

El proyecto está funcional end-to-end: transcripts → LLM → guion → video. El foco de la última sesión fue **subir la calidad editorial del output del LLM** y **darle al usuario más control sin sobrecargar la UI**. Se hizo un brainstorm de 43 ideas organizadas en 8 categorías (A-H). 25 ideas fueron tomadas, 19 descartadas. Todo el trabajo aprobado quedó implementado.

---

## Cambios aplicados en esta sesión

### A. Preset `CALLE.json` — rework completo del `llm_system_prompt`

**Persona del editor (B1)**: intro reescrito con sesgo explícito ("arriesgado > seguro", "contraste > completitud", "punch > representatividad", "brevedad > contexto"). Tono rioplatense natural, sin sobre-actuar muletillas.

**Workflow reducido de 6 a 5 pasos** (se eliminaron el paso "3 cosas" por redundancia con tipologías, y el "arco narrativo" por inducir al LLM a mezclar preguntas distintas):
1. Triage técnico de crudos + `context_crudo` (incluye detección de "hook-limpio" F3).
2. Declarar `leitmotiv_qids_by_crudo`.
3. Clips de oro con tipología.
4. Orden por ritmo (con hooks diferenciados, cut on punchline, respiro opcional).
5. Self-review checklist.

**Tipología extendida (C4-curado)**: 7 categorías por clip (no solo los de oro): `hook`, `opening_affirm`, `gold`, `contrast_pair`, `pacing_filler`, `breath_beat`, `close`. Dentro de `gold`, un subcampo `gold_subtype` opcional: `humor | contrast | surprise | quote | reflexive | ironic`. La categoría `ironic` se agregó como tipo de cierre (B8).

**5 reglas duras condensadas** (antes 11):
1. Un leitmotiv, una pregunta solo en hook, todas las answers/close responden a Q# del leitmotiv.
2. Interrogativos solo en hook.
3. Caps por rol: hook ≤3 segs/8s · answer ≤2 segs/9s · close ≤4 segs/15s.
4. Diversidad por entrevistado: cap absoluto 4 clips por crudo, ideal 2 por entrevistado (B6b — el LLM detecta múltiples entrevistados en un crudo si hay señales textuales tipo "¿y vos?").
5. No inventar contenido · arrancar después de muletillas · no fragmentos huérfanos.

**Hooks diferenciados short vs long (B4)**: short usa variante directa (<3s), long usa variante con setup/contexto (<8s). Si el material tiene solo 1 variante fuerte, se usa la misma en ambos.

**Hook rompe-expectativa permitido solo en short (B7)**: setup+pregunta+respuesta corta fuerte al inicio (≤2s). El long mantiene el patrón clásico terminando en la pregunta.

**Primer clip post-hook afirmativo (B2-soft)**: guía suave de preferir respuestas netas ("sí, me informo" / "no, nada") sobre titubeantes, cuando haya candidatos de valor similar.

**Cut on punchline (B3-lite)**: preferir 1 segmento corto antes que combinar 2 cuando la idea ya está clara.

**Momento de respiro opcional (B5-soft)**: si hay un clip adecuado a la mitad del reel, meterlo como beat de respiro. Si no hay uno natural, preservar estructura sin forzar.

**Self-review (E1)**: checklist de 5 puntos al final del prompt que el LLM debe verificar antes de emitir.

**Señales de audio explicadas al LLM (C1 prompt-side)**: los flags `pause-after > 1s`, `pause-before > 1s`, `short` se presentan como "criterio secundario de desempate, nunca primario".

**JSON schema con ejemplos realistas (A4-refined)**: los valores dummy en el ejemplo del schema se reemplazaron por valores concretos plausibles ("Cómo se informan los jóvenes hoy" en vez de "frase corta con el tema central del reel"), reduciendo ambigüedad "¿esto es ejemplo o instrucción?".

**Campos eliminados del schema**: `narrative_arc` (A5), `answered_question` (A6 — la validación de scope programática lo reemplaza), `discarded_notable` (A7).

### B. `pipeline/analyze.py` — nuevos helpers y modos

**Provider `claude_code` (F6)**: nuevo branch en `call_llm` que invoca `claude -p` como subprocess, usando la sesión Claude Pro/Max del usuario sin consumir API credits. Flags para forzar one-shot (no agent loop): `--model sonnet`, `--disallowed-tools` (Bash/Edit/Write/Read/etc), `--permission-mode bypassPermissions`, `--disable-slash-commands`, `--no-session-persistence`.

**`find_claude_cli()`**: detección robusta del binario del CLI. Prioriza env var `CLAUDE_CLI_PATH`, luego installer oficial de Windows, luego npm global, luego extensión VSCode, luego macOS. Usa `os.listdir` en vez de `glob.glob` para evitar bugs con junctions en `AppData\Roaming`.

**`detect_clean_question_crudos` (F3)**: heurística que identifica crudos notablemente cortos (<30s) con alto porcentaje de interrogativos (>70%) — típicamente el entrevistador ensayó la pregunta ideal. Se tagean con `🎙 candidato hook-limpio` en el header del Q-A tree que ve el LLM.

**`_trim_leading_filler` (D1-safe)**: post-procesamiento que detecta muletillas iniciales conservadoras (`eh`, `este`, `mm`, `ah`, `uh`, `em`, `mmm`, `ehh`) en el primer segmento de cada `answer`/`close` y ajusta el `start` TC + texto para saltearlas. NO trimea "mirá", "o sea", "bueno" — son parte del tono rioplatense.

**`_apply_feature_bonus` (C1 código)**: calcula un `feature_bonus` por highlight (max +0.10) en base a `pause_after_s`, `pause_before_s`, `is_short_phrase`. Guardado como campo separado para diagnóstico/tie-breaker; NO modifica el `score` del LLM.

**`_save_history` (E4)**: cada Analizar escribe una copia de `highlights.json` en `analysis/history/highlights_<timestamp>.json`. Rotación automática: mantiene los últimos 20.

**`_validate_leitmotiv_scope`** (ya existía, se mantiene): valida que cada answer/close caiga bajo un Q# declarado como leitmotiv por el LLM en `leitmotiv_qids_by_crudo`. Si un clip no matchea, drop automático. También deduplica `clip_ids`.

**Nuevos CLI args**:
- `--provider`: override del provider en `CALLE.json` (gemini / claude / claude_code).
- `--refinement-pass` (E2): segunda pasada al LLM para críticar y mejorar su propia propuesta. Cuesta 2× tokens.
- `--reorder-only` (E3): reusa el pool existente y solo re-emite `versions`. Llamada LLM corta (~20% del costo).
- `--revalidate-only` (D5): no llama al LLM. Reusa `highlights.json` y aplica overrides.
- `--use-qids "1:1,2,3;7:1,2,3,4"`: override manual de `leitmotiv_qids_by_crudo` (para D5).
- `--frozen-clips "short:h01,h07;long:h01,h12"` (H3): clips que deben preservarse obligatoriamente en cada versión.

### C. `pipeline/app.py` — UI expandida

**Dropdown de modelo/provider**: incluye `claude-code`, Gemini (varios), Claude Sonnet/Haiku. La función `_provider_model_from_pick` separa en (provider, model) para pasar al subprocess.

**Botones nuevos en Guion+Generar**:
- **🔬 Analizar con refinamiento extra** (E2): doble pasada.
- **🔀 Reordenar versiones** (E3): reusa pool, LLM corto.

**Accordions colapsados por grilla**:
- **🔒 Clips congelados — short / long** (H3): `gr.CheckboxGroup` con los `clip_ids` actuales. Botón refresh manual. La selección se pasa al `--frozen-clips` en el próximo Analizar/Reordenar.
- **🔍 Q-A tree + leitmotiv_qids** (D5, compartido): render HTML del árbol Q-A de cada crudo (con colores: verde = Q# del leitmotiv, gris = otro tema) + textbox para override manual de qids + botón **🔁 Re-validar con mis Q#s (no gasta LLM)**.

**Tab Configuración — sección "🗂 Historial de runs" (E4)**:
- Dropdown con los últimos 20 runs (label: `fecha — leitmotiv`).
- Botón **🔁 Restaurar este run**: carga el `highlights.json` histórico + regenera CSVs y videos (sin LLM).
- Botón **🗑 Limpiar historial**.

**`build_leitmotiv_panel` adaptado al nuevo schema**: muestra `leitmotiv`, `hook_rationale`, `order_rationale`, `gold_clips` con emoji por tipología, `context_crudo`, `discarded_crudos`. Ya no muestra `narrative_arc` ni `discarded_notable` (eliminados).

**Handlers nuevos**: `on_analyze_refined`, `on_reorder_only`, `on_revalidate_qids`, `on_restore_run`, `on_clear_history`, `_on_revalidate_with_qids`. Todos construyen cmd del subprocess con los flags correspondientes.

---

## Ideas descartadas (para que al revisar más adelante no las re-propongamos)

- **A1** — mergear pasos 1+1B+2 del workflow (riesgo de diluir la criticidad del paso 1B).
- **B6** — balance de registros/perfiles (cubierto por B1 + C4).
- **C2** — `expected_pacing_s` en el output (riesgo de influir selección).
- **C3** — `first_punch_at_s` (mismo riesgo).
- **C5** — `tone` por clip (solapamiento con `gold_subtype` + `contrast_pair`).
- **D2** — validator de "respuesta vaga" (riesgo de matar joyas tipo "no, ni idea").
- **D3** — auto-ordenar por algoritmo (perderíamos la inteligencia editorial del LLM).
- **D4** — auto-ajuste de duración (similar).
- **D6** — re-chequeo word-level del close (cubierto por caps actuales).
- **F1** — LLM solo arma pool, código hace versions (radical, mismas razones que D3).
- **F2** — delegar close al humano (scope creep).
- **F4** — hook con texto sobreimpreso (cambio grande en build_video, bajo ROI).
- **F5** — slider de duración (conflicto con B4 y B5).
- **G1** — `response_schema` nativo de Gemini (F6 con claude_code lo vuelve secundario).
- **G2** — temperature baja + retry (conflicto con B1 — persona arriesgada).
- **G3** — few-shot inline con reel-oro (pendiente de que el usuario tenga un reel de referencia; por ahora queda A4-refined).
- **G4** — eliminar ejemplos CORRECTO/INCORRECTO del prompt (riesgo de regresión en Paso 1B).
- **H1** — preview de candidatos pre-Analizar (demasiada fricción para poco beneficio).
- **H2** — diff entre runs (E4 ya cubre parte).

---

## Estado actual

**Funciona:**
- Flujo end-to-end con Gemini (transcripts → análisis → guion editable → video MP4 + XML).
- UI completa con 4 tabs (Transcribir / Guion+Generar / Referencias / Configuración).
- Todos los botones nuevos wireados: Analizar, Analizar refinado, Reordenar, Re-validar con Q#s, Restaurar run, Regenerar videos.
- Accordions opcionales (clips congelados, Q-A tree) cargan datos correctamente.
- Historial automático de los últimos 20 runs.
- Guardrails programáticos (scope validation, word-level validation, trim muletillas, caps por rol, feature bonus).
- Preset CALLE reescrito con persona + workflow 5 pasos + 5 reglas duras + self-review.

**Listo para probar:**
- Provider `claude_code` con el installer oficial de Windows. Requiere que no haya otra sesión Claude Code activa en paralelo.

**Pendiente (lo que falta hacer):**

1. **Validación empírica del nuevo preset**. Correr un análisis completo con el preset nuevo (Gemini o claude_code) sobre el material de crudos existente y evaluar si:
   - Los hooks diferenciados short/long funcionan como esperado.
   - El cut-on-punchline reduce clips largos.
   - El primer clip post-hook efectivamente es afirmativo.
   - Los gold_clips con tipología (especialmente `ironic`) se eligen bien.
   - La regla de diversidad por entrevistado (cap 4, ideal 2) se respeta.
   - El workflow de 5 pasos produce self-review útil.

2. **Testear modos nuevos con LLM real**:
   - `--refinement-pass`: ¿mejora outputs vs pasada simple?
   - `--reorder-only`: ¿reordena bien reusando pool?
   - `--revalidate-only` + `--use-qids`: flujo de corrección manual sin LLM.
   - Frozen clips: verificar que el LLM respeta clips marcados como obligatorios.

3. **Setup de Cloudflare Tunnel** para acceso remoto multi-usuario (si se concreta el caso de uso). Sección listada en `README.md`. Requiere:
   - Cambiar `server_name="0.0.0.0"` en `app.py` (línea final).
   - Opción rápida: `cloudflared tunnel --url http://localhost:7860` (URL efímera gratis).
   - Opción estable: cuenta Cloudflare + dominio + `cloudflared tunnel create/route/run`.

4. **Posibles mejoras futuras (backlog, no urgente)**:
   - **G3** — few-shot inline: cuando el usuario tenga un reel "de oro" editado a mano que considere ejemplar, pegarlo como ejemplo en el prompt para calibrar calidad. Requiere un JSON de ejemplo completo.
   - Agregar tests unitarios reales (no solo smoke tests manuales) para los helpers nuevos (`detect_clean_question_crudos`, `_trim_leading_filler`, `_apply_feature_bonus`, `_parse_use_qids`, `_parse_frozen_clips`).
   - Una nota/indicación visual en la grilla del clip congelado (ej: 🔒 en la columna `#`) — hoy los congelados se marcan en el accordion pero no son visibles en la grilla principal.

---

## Archivos clave para retomar

- `pipeline/presets/CALLE.json` — preset con system_prompt reescrito (~11800 chars).
- `pipeline/analyze.py` — 1300 líneas, contiene toda la lógica del LLM + guardrails + modos CLI.
- `pipeline/app.py` — 1700 líneas, UI Gradio + handlers.
- `README.md` — panorama general del proyecto.
- `SESSION_NOTES.md` — este archivo, para desarrollo.

---

## Plan de desarrollo en el plan folder

El plan completo con el brainstorm + decisiones quedó guardado en:
`C:\Users\Admin\.claude\plans\necesito-que-me-ayudes-recursive-iverson.md`

Incluye las 43 ideas originales, cuáles se tomaron, cuáles se descartaron, y razones de cada decisión.

---

## Sesión 2026-04-23 — iteración de calidad editorial + gestión de crudos

Continuación del trabajo del big rework. Objetivo: subir calidad del output del LLM a partir del feedback empírico sobre resultados reales.

### UI — gestión de crudos individual

Antes solo se podía resetear todo el proyecto. Se agregó gestión granular:

- **Grid** en tab Transcribir con columnas `# / Crudo / Duración / Palabras / Estado / 🗑`.
- Click en 🗑 → `delete_crudo(stem)`: hard delete de `.mov`, transcript, features, proxy. Purga `analysis/highlights.json` (quita highlights del crudo, filtra `versions.short/long.clip_ids`, limpia `leitmotiv_qids_by_crudo`). Regenera CSVs + videos si la purga deja versiones vacías.
- **Dropzone** reubicada abajo del grid como "+ Arrastrá acá".
- Handler: `on_delete_crudo(evt, df)` con `gr.SelectData` sobre la columna 🗑.

### `rebuild_all.py` — rebuildeo sin LLM

Script nuevo. Ejecuta en orden para short + long:
1. `analyze.py --revalidate-only` (scope validation + resolve TCs + escribe CSVs).
2. `refine_tcs.py` (snap a word boundaries).
3. `build_video.py` (MP4 1080×1920).
4. `build_xml.py` (XML Premiere + FCPXML DaVinci).

Útil para iterar sobre `highlights.json` editado a mano sin gastar cuota LLM.

### `ANALIZAR.md` — instrucciones para Claude Code standalone

Doc para que Claude Code (chat/web/desktop) pueda operar directo sobre la carpeta en vez de via subprocess. Lee `presets/CALLE.json` + transcripts + features, razona el workflow de 5 pasos, escribe `analysis/highlights.json`, corre `rebuild_all.py`. Alternativa al provider `claude_code` del subprocess (que tenía timeouts).

### Hook-limpio detection — mejoras

Los "crudos hook-limpio" son tomas cortas donde el entrevistador ensaya varias veces la pregunta ideal. Se usan SOLO para extraer el hook, nunca answers.

**Thresholds relajados** (`detect_clean_question_crudos`):
- `max_duration=60.0` (antes 30.0) — ahora incluye crudo 55 de 48.5s.
- `min_q_count=2` absoluto (antes 70% relativo) — no discrimina por ratio.

**Render Q-A tree filtrado**: en crudos hook-limpio, la sección `answers` se reemplaza por un warning `⚠️ Crudo hook-limpio: no usar como respuesta (tomas de ensayo del entrevistador)`. Evita que el LLM use "miro así para acá" o similar como warm-up.

**Sección prominente en prompt**: al inicio del user_prompt aparece `🎙 CRUDOS HOOK-LIMPIO` listando todas las preguntas y framings de cada crudo hook-limpio. Los candidatos de hook aparecen primero en el Q-A tree.

### Guardrails nuevos (defensivos, post-LLM)

- `_dedupe_highlights_by_text()`: flash-lite a veces emite duplicados con mismo texto.
- `_enforce_cap_per_crudo(cap=4)`: hace cumplir el cap absoluto del prompt. Si el LLM emite más, prioriza por score.
- `_enforce_single_hook()`: un solo `role_candidate=hook` por versión. Si hay múltiples, deja el primero y dropea el resto (pasan a answer si aplica).
- `_swap_long_hook_for_short(max_dur=3.5)`: si el hook de la short supera 3.5s y hay alternativa corta en el pool, swap.
- `_extend_for_completeness()`: si el último segmento del highlight termina en conjunción, extiende con el siguiente segmento del mismo crudo.
- `_strip_conjunction_prefix()`: quirúrgico. Solo drops "y"/"e" al inicio (no "pero", "que", etc. — romperían sentido).
- `_drop_repetitive_highlights()`: detecta repeticiones de Whisper (mismo texto en segments contiguos).
- `_trim_leading_filler()`: extendido a "más o menos", "a ver", "no sé si", "la verdad que" además de los filler clásicos.

### Bug fixes

- **Fallback versions no persistía**: cuando el LLM devolvía pool pero versions vacías, el código armaba versions locales pero no las asignaba a `result["versions"]` antes del `write_text`. Quedaban CSVs vacíos. Fix: asignar antes del write.
- **`_normalize_role_candidate()`**: mapea variantes comunes del LLM (`"gold"`, `"opening_affirm"`, `"warm_up"`) de vuelta a roles válidos (`hook`/`answer`/`close`).

### Intentos reverted

- **Claude Code CLI**: timeouts persistentes (5-9 min). Debug: `--effort low` metía stubs, `--system-prompt ""` necesario para bypass. Conclusión: variance inaceptable. User dijo "deja de mover el timeout". Mantener `claude_code` como opción pero default seguir con Gemini.
- **`--refinement-pass` como default**: generaba 200-300 duplicates en flash-lite (pool confundía la critique prompt). Revertido a single-pass default.
- **`_fix_leading_reference`, `_cleanup_dangling_refs`, `_enforce_editorial_caps`**: user pidió no meter guardrails mecánicos que pisen al LLM — "reglas claras y dejarla brillar con su razonamiento". Revertidos.

### Feedback del usuario recurrente (importante para futuras iteraciones)

- **"Cada vez peor"** — diminishing returns después de la 3ra iteración. Señal para parar y replantear.
- **No pisar al LLM con guardrails mecánicos** — preferir reglas claras en prompt. Guardrails solo para cosas defensivas (dedupe, cap por regla ya declarada, cleanup de muletillas).
- **"Deja de mover el timeout"** — no insistir con Claude Code CLI.
- **Herramienta UNIVERSAL** — cero hardcoding del material actual. Ejemplos en prompt deben ser ficticios.
- **Respuestas cortas** — ir al grano, sin repreguntas innecesarias (también en auto-memory).

### Estado cerrando la sesión

Hook short funciona (1.1s directo del crudo 55). Hook long con framing del crudo 55. Short arma bien. Pero quedaron 6 problemas que el usuario identificó en el último review:

1. **Leitmotiv demasiado abstracto** (LLM emite "La información en la era digital: entre el algoritmo, la desinformación..." cuando debería ser "cómo se informan los jóvenes").
2. **Long dura 45s** (menos que el target del short).
3. **Saltos entre clips del mismo crudo** en el orden final.
4. **Respuesta no matchea hook** (hook "¿Cómo se informan?" → warm-up "no, casi nada" — niega que se informe, no responde cómo).
5. **Respuestas largas sin punch**.
6. **Cierre débil + mala detección de gold clips**.

### Plan aprobado (pendiente implementar)

Propuesta del usuario + mi refinamiento:

1. **Leitmotiv como input del editor** (fix 1). Campo de texto en UI antes de Analizar: "Tema central (una línea)". Se inyecta al prompt como "LEITMOTIV FIJADO POR EL EDITOR: …".
2. **Warm-up responde al hook** (fix 4). Regla en prompt + validación programática: `versions.short[1].qid` debe estar en el cluster de la pregunta del hook. Si no, swap por candidato del pool.
3. **Target duración long 80-105s** (fix 2). Post-proceso: si `sum(dur) < 80`, extender con clips no usados del pool.
4. **No consecutivos del mismo crudo** (fix 3). Shuffler post-LLM: si `version[i].crudo == version[i+1].crudo`, swap con el siguiente disponible de otro crudo.

Cierre y gold (5, 6) quedan para segunda tanda — primero validar que estos 4 muevan la aguja.

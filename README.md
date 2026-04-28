# Reel Calle — Pipeline asistido

App local (Gradio) que toma crudos de entrevistas callejeras, los transcribe con Whisper, arma dos versiones (~60s / ~90s) con un LLM (Gemini por default, opcional Claude Code CLI sin API), y exporta video preview + XML para DaVinci / Premiere.

---

## Arrancar

```bash
pip install -r requirements.txt
python pipeline/app.py
```

Abre <http://127.0.0.1:7860>.

Requisitos:

- Python 3.11+
- `ffmpeg` en el PATH
- API key de Gemini (gratis en <https://aistudio.google.com/apikey>) — se pega en el tab **Configuración** y queda guardada en `.env` local
- Opcional: Claude Code CLI instalado + logueado, para usar como provider sin API key (setear `CLAUDE_CLI_PATH` en `.env` si no se detecta automáticamente)

---

## Tabs de la UI

### 📼 Transcribir
- **Grid de crudos** (arriba) con columnas `# / Crudo / Duración / Palabras / Estado / 🗑`. Click en 🗑 borra el crudo completo: video, transcript, features, proxy, y purga referencias en `analysis/highlights.json` + regenera CSVs/videos.
- **Dropzone "+ Arrastrá acá"** (abajo) para agregar crudos nuevos (`.mov` / `.mp4` / `.m4v`).
- Selector de modelo Whisper (`small` por default).
- Botón **Transcribir** → transcribe los que faltan y auto-genera proxies 720p + features de audio (solo para los crudos que no los tengan).
- Estado en una línea (`✓ N/N` o `⚠ N/M · Faltan: ...`).
- Abajo: **doc scrolleable** con los transcripts. Amarillo = preguntas del entrevistador, verde = frases marcadas por el LLM como relevantes (pool completo, incluye las que no entraron al video).

### 🎬 Guion + Generar
- **Dropdown de modelo/provider**: `claude-code` (sin API) · `gemini-2.5-flash` (default) · `claude-sonnet-*` (API) · otros Gemini.
- **🤖 Analizar** — gasta cuota (Gemini) o sesión (Claude Code). Identifica leitmotiv, elige hook y arma short + long.
- **🔬 Analizar con refinamiento extra** — doble pasada (draft + crítica & mejora). Cuesta 2× pero más consistente.
- **🔀 Reordenar versiones** — reusa el pool existente, solo re-emite versions. Llamada LLM corta (más barato que re-analizar).
- **🔁 Regenerar ambos videos** — gratis, sin LLM. Rebuildea MP4 + XML desde los guiones existentes.
- Panel **🧠 Leitmotiv** read-only con el razonamiento del LLM: leitmotiv, hook_rationale, order_rationale, clips de oro con tipología (humor / contrast / surprise / quote / reflexive / ironic), crudos descartados.
- Dropdown **Short / Long** — muestra un bloque o el otro.
- Por bloque: grilla editable + botón Regenerar video + preview MP4 + descarga XML Premiere + FCPXML DaVinci.
- Accordion colapsado **🔒 Clips congelados** (por versión): checkbox para marcar clips que deben preservarse al re-Analizar o Reordenar.
- Accordion compartido **🔍 Q-A tree + leitmotiv_qids**: árbol de preguntas del entrevistador por crudo + override manual de Q#s del leitmotiv + botón "Re-validar" que re-filtra clips sin llamar al LLM.

### 🎞️ Referencias
- Pegás link de un reel (IG / TikTok / YouTube Shorts) que te guste.
- `yt-dlp` baja el audio + Whisper lo transcribe → queda un JSON en `references/`.
- Se cargan automáticamente en el próximo Analizar como **few-shot** del estilo a imitar.

### ⚙️ Configuración
- API key Gemini / Claude.
- **🗂 Historial de runs**: últimos 20 análisis guardados. Dropdown para restaurar cualquier run previo sin re-analizar (carga highlights.json histórico + regenera CSVs + videos).
- Reset del proyecto (borra transcripts, features, proxies, análisis, guiones, previews; crudos opcionales).

---

## Estructura del proyecto

```
AUTOMATIZAR REELS CALLE/
├── README.md
├── HANDOFF.md                      ← resumen condensado para retomar en otro chat
├── SESSION_NOTES.md                ← detalle histórico de cada sesión de desarrollo
├── ANALIZAR.md                     ← instrucciones para Claude Code standalone (chat/web)
├── .env                            ← API keys + CLAUDE_CLI_PATH (gitignored)
├── .env.example
├── .gitignore
├── requirements.txt
│
├── <crudos>.mov / .mp4             ← videos originales en la raíz
│
├── pipeline/
│   ├── app.py                      ← UI Gradio (punto de entrada)
│   ├── ingest.py                   ← copia crudos + proxies 720p
│   ├── transcribe.py               ← whisper word-level → transcripts/
│   ├── features.py                 ← silencios + volumen → features/
│   ├── fetch_reference.py          ← yt-dlp + whisper → references/
│   ├── analyze.py                  ← LLM → guion_{short,long}.csv + analysis/highlights.json
│   ├── refine_tcs.py               ← ancla TCs a word boundaries del transcript
│   ├── build_xml.py                ← FCP7 XML (Premiere) + FCPXML 1.8 (DaVinci)
│   ├── build_video.py              ← ffmpeg trim+concat filter → MP4 preview 1080x1920 9:16
│   ├── rebuild_all.py              ← revalidate → refine_tcs → build_video → build_xml (sin LLM)
│   └── presets/
│       └── CALLE.json              ← system prompt + reglas del LLM (editable a mano)
│
├── transcripts/                    ← <stem>.json word-level (cacheado por mtime)
├── features/                       ← <stem>.json silencios/volumen (cacheado)
├── proxies/                        ← <stem>_720p.mp4 (input de build_video)
├── references/                     ← JSONs de reels externos para few-shot
├── analysis/
│   ├── highlights.json             ← pool completo del último análisis
│   ├── last_prompt.txt             ← último prompt enviado (debug)
│   └── history/                    ← copias timestamped (últimos 20 runs)
│
├── guion_short.csv / guion_long.csv                ← guiones LLM raw
├── guion_short_refined.csv / guion_long_refined.csv ← TCs word-exact (lo que muestra la UI)
├── primer_corte_short.mp4 / primer_corte_long.mp4   ← MP4 previews
├── reel_short_premiere.xml / reel_long_premiere.xml ← timelines FCP7 para Premiere
└── reel_short.fcpxml / reel_long.fcpxml             ← timelines FCPXML 1.8 para DaVinci
```

---

## Flujo end-to-end

1. **Transcribir** convierte cada crudo en `transcripts/<stem>.json` (timestamps palabra por palabra). Proxies 720p + features se generan automáticamente para los que no los tengan.
2. **Analizar** manda un prompt armado con: preset CALLE + referencias + transcripts en formato Q-A tree + features de audio. El LLM devuelve un pool de highlights (15-25) con tipologías y 2 versions ordenadas (short / long).
3. **Guardrails programáticos** post-LLM: resuelven `segment_ids` → TCs exactos, filtran interrogativos de answers/close, capean segmentos y duración por rol, validan que cada clip responda a un Q# del leitmotiv declarado, y aplican dedupe.
4. `refine_tcs.py` snapea los TCs a los word-boundaries exactos de Whisper (fuzzy + anti-duplicado).
5. `build_xml.py` genera XML FCP7 y FCPXML 1.8 apuntando a los crudos 4K originales, a 29.97 fps nativo (30000/1001, NTSC).
6. `build_video.py` arma el MP4 preview en una sola invocación de ffmpeg (trim + concat filter), usando los proxies 720p como input. Resolución final 1080×1920 (9:16 portrait con letterbox).

**Padding**: 0.10 s antes y 0.20 s después de cada TC, aplicado silenciosamente por `build_video` y `build_xml` para no cortar consonantes. La grilla del UI muestra los TCs word-exact sin padding.

---

## Preset CALLE (resumen)

Vive en `pipeline/presets/CALLE.json`. Editable a mano.

**Persona del editor**: TikTok/IG 2026, audiencia 16-28, sesgo "arriesgado > seguro", "contraste > completitud", "punch > representatividad", "brevedad > contexto". Tono rioplatense natural, no sobre-actuado.

**Versions**: short ~60s (50-75s, 8 clips) / long ~90s (80-105s, 11 clips). **Hooks diferenciados**: short usa variante directa <3s (opcionalmente rompe-expectativa con setup+pregunta+respuesta corta fuerte); long usa variante con setup/contexto.

**Workflow de 5 pasos** que el LLM sigue:
1. Triage técnico de crudos + detección de `context_crudo` (incluye crudos "hook-limpios" cortos y con alto % de interrogativos).
2. Declarar `leitmotiv_qids_by_crudo` — qué Q#s de cada crudo son del leitmotiv.
3. Identificar clips de oro con tipología (humor / contrast / surprise / quote / reflexive / ironic).
4. Ordenar por ritmo (hook → warm-up → extremos → telegráfico → joya → cierre). Primer clip post-hook afirmativo. Cut on punchline. Momento de respiro opcional a la mitad.
5. Self-review antes de emitir.

**5 reglas duras**:
1. Un leitmotiv, una pregunta solo en el hook, todas las answers/close responden a Q# del leitmotiv.
2. Interrogativos solo en hook.
3. Caps por rol: hook ≤3 segs/8s · answer ≤2 segs/9s · close ≤4 segs/15s.
4. Diversidad por entrevistado: cap absoluto 4 clips por crudo, ideal 2 por entrevistado (si un crudo tiene múltiples entrevistados, se distinguen).
5. No inventar contenido · arrancar después de muletillas · no fragmentos huérfanos.

---

## Providers LLM

`CALLE.json` soporta 3 providers via `llm_provider`:
- `gemini` (default): Gemini 2.5 Flash + fallback chain. Gratis hasta cuota diaria. Key en `GOOGLE_API_KEY`.
- `claude`: Claude Sonnet/Opus via Anthropic API. Paga. Key en `ANTHROPIC_API_KEY`.
- `claude_code`: subprocess a `claude -p` (Claude Code CLI). Usa la sesión Claude Pro/Max autenticada — **sin API key, sin costo extra**. Path del binario auto-detectado o configurable via `CLAUDE_CLI_PATH` en `.env`.

Desde la UI, el dropdown **Modelo / Provider** permite elegir cualquier combinación. Fallback chain Gemini sigue activo si el modelo inicial falla por cuota/503.

---

## Cuellos de botella conocidos

- **Whisper en CPU con `small`**: ~3-5× realtime. Con GPU Nvidia: `--device cuda --compute-type float16` (10-20× más rápido).
- **Build del MP4** con proxies 720p + preset `ultrafast`: ~37s para ~11 clips.
- **Gemini free** tiene cuotas diarias bajas. Fallback chain ayuda.
- **Claude Code CLI**: la sesión Pro tiene límites de concurrencia — no recomendable correrlo en paralelo con otra sesión Claude activa de la misma cuenta.

---

## Scripts CLI (fuera del UI)

```bash
python pipeline/ingest.py --make-proxies
python pipeline/transcribe.py --model small --language es
python pipeline/features.py
python pipeline/analyze.py --preset CALLE --model gemini-2.5-flash
python pipeline/analyze.py --provider claude_code                     # usa sesión Claude Pro
python pipeline/analyze.py --refinement-pass                          # doble pasada
python pipeline/analyze.py --reorder-only                             # reusa pool existente
python pipeline/analyze.py --revalidate-only --use-qids "1:1,2,3"     # re-valida sin LLM
python pipeline/rebuild_all.py                                        # revalidate + refine + videos + XMLs
python pipeline/refine_tcs.py --input guion_short.csv --output guion_short_refined.csv
python pipeline/build_xml.py --input guion_short_refined.csv --format both \
    --output-premiere reel_short_premiere.xml --output-fcpxml reel_short.fcpxml
python pipeline/build_video.py --input guion_short_refined.csv --output primer_corte_short.mp4
python pipeline/fetch_reference.py --url "https://instagram.com/reel/..." --name "mi_ref"
```

**Flujo "Claude Code standalone"**: si preferís que Claude Code (chat / web / desktop) haga el análisis directo sobre la carpeta en vez de via subprocess, ver `ANALIZAR.md`. Resumen: Claude lee transcripts + preset, escribe `analysis/highlights.json`, y corrés `python pipeline/rebuild_all.py` para materializar videos + XMLs.

---

## Acceso remoto multi-usuario (opcional)

Para servir el Gradio a varios usuarios desde una PC server, con o sin Claude Code CLI compartido, ver la guía completa en `SESSION_NOTES.md` (sección "Cloudflare Tunnel").

Resumen: `cloudflared tunnel --url http://localhost:7860` te da una URL pública gratis y temporal; con cuenta + dominio podés tener URL permanente. Cambiar `server_name="0.0.0.0"` en `app.py` para que Gradio escuche en todas las interfaces.

---

## Estado actual

Ver `HANDOFF.md` para el resumen condensado del estado actual + próximos pasos aprobados.
Ver `SESSION_NOTES.md` para el detalle histórico de todas las sesiones de desarrollo (abril 2026).

**En pocas palabras**: pipeline end-to-end funcional. Foco actual: subir calidad editorial del output del LLM. 4 items aprobados pendientes de implementar:
1. Leitmotiv como input del editor (campo de texto en UI antes de Analizar).
2. Warm-up debe responder al hook (regla en prompt + validación programática).
3. Target duración long 80-105s (post-proceso extiende con pool si queda corto).
4. No consecutivos del mismo crudo (shuffler post-LLM).

"""
Read guion_grilla.csv, and for each row:
  1. Parse TC ("0:40.5 a 0:47") as approximate start/end in seconds.
  2. Load transcripts/<CRUDO>.json (word-level).
  3. Find the phrase in FRASE that best matches near the approximate TC.
  4. Replace TC with the exact word-level start/end (with small padding).

The refined CSV is written to guion_grilla_refined.csv by default. Run it
before build_xml.py / build_video.py so those consume the exact TCs.

Matching strategy:
  - Take the FRASE text, strip quotes / punctuation, lowercase.
  - Collect words from the transcript that fall within [approx_start - WINDOW,
    approx_end + WINDOW].
  - Slide a window of len(phrase_tokens) words over that range, score each
    window by fuzz.token_set_ratio, pick the best.
  - If match score is below THRESHOLD, keep the original TC and print a
    warning (human can override).
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from rapidfuzz import fuzz

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = ROOT / "transcripts"

# seconds of search slack around the user-provided TC
SEARCH_WINDOW = 2.5
# max shift allowed for the refined TC vs the approx midpoint. if the best
# match falls farther than this, refine keeps the original TC + padding —
# this is the guard against picking a duplicate phrase earlier/later in the
# transcript (e.g. "más de diez" que aparece dos veces).
MAX_SHIFT_S = 0.8
# NO padding here — el usuario quiere ver en la grilla los TCs exactos del
# transcript (word boundaries). El padding para no cortar consonantes se
# aplica internamente en build_video y build_xml, invisible al usuario.
PAD_START = 0.0
PAD_END = 0.0
# minimum fuzzy-match score to accept the refinement
MATCH_THRESHOLD = 55


def parse_tc(tc: str):
    """'0:40.5 a 0:47' -> (40.5, 47.0)"""
    m = re.match(r"\s*(\d+):(\d+(?:\.\d+)?)\s*a\s*(\d+):(\d+(?:\.\d+)?)\s*", tc)
    if not m:
        raise ValueError(f"TC no parseable: {tc!r}")
    m1, s1, m2, s2 = m.groups()
    return int(m1) * 60 + float(s1), int(m2) * 60 + float(s2)


def fmt_tc(start: float, end: float) -> str:
    def fmt(v: float) -> str:
        mm = int(v // 60)
        ss = v - mm * 60
        if abs(ss - round(ss)) < 0.05:
            return f"{mm}:{int(round(ss)):02d}"
        return f"{mm}:{ss:05.2f}".rstrip("0").rstrip(".")
    return f"{fmt(start)} a {fmt(end)}"


def normalize(s: str) -> str:
    s = re.sub(r"[¿¡!?.,:;\"'“”‘’()\-—]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def tokens(s: str):
    return normalize(s).split()


def find_best_window(transcript_words, phrase_tokens, approx_start, approx_end):
    """Return (start, end, score) of the best-matching contiguous word slice."""
    # collect candidates within the search window
    lo = approx_start - SEARCH_WINDOW
    hi = approx_end + SEARCH_WINDOW
    cand = [w for w in transcript_words if w["end"] >= lo and w["start"] <= hi]
    if not cand:
        return None
    phrase_text = " ".join(phrase_tokens)
    n = len(phrase_tokens)
    # IMPORTANTE: sólo ventanas ≥ n. Ventanas más cortas cortan la frase
    # antes de tiempo (p.ej. elegir 6 palabras cuando la frase tiene 8)
    # y token_set_ratio puede darles score alto aunque falten palabras.
    widths = sorted({n, n + 1, n + 2, n + 3, n + 4})
    approx_mid = (approx_start + approx_end) / 2
    best = (None, None, -1)
    for width in widths:
        for i in range(0, len(cand) - width + 1):
            slice_words = cand[i:i + width]
            slice_text = normalize(" ".join(w["word"] for w in slice_words))
            # token_sort_ratio es sensible a palabras faltantes/duplicadas
            # (token_set_ratio daría 100 tanto a la frase correcta como a
            # "mas de diez mas de diez" porque ignora duplicados).
            score = fuzz.token_sort_ratio(phrase_text, slice_text)
            mid = (slice_words[0]["start"] + slice_words[-1]["end"]) / 2
            shift = abs(mid - approx_mid)
            # HARD constraint: reject windows whose midpoint is > MAX_SHIFT_S
            # from the approximate midpoint. prevents picking duplicate phrases
            # that appear earlier/later in the transcript.
            if shift > MAX_SHIFT_S:
                continue
            # soft bias: prefer windows closer to the approx midpoint
            dist_penalty = shift / max(0.01, MAX_SHIFT_S) * 15
            adj = score - dist_penalty
            if adj > best[2]:
                best = (slice_words[0]["start"], slice_words[-1]["end"], score)
    return best if best[0] is not None else None


def refine_row(row, transcripts):
    crudo = row["CRUDO"].strip()
    if crudo not in transcripts:
        return row, f"[MISS] no transcript for {crudo}"
    try:
        approx_start, approx_end = parse_tc(row["TC"])
    except ValueError as e:
        return row, f"[SKIP] {e}"
    phrase_tokens = tokens(row["FRASE"])
    if not phrase_tokens:
        return row, "[SKIP] empty FRASE"
    result = find_best_window(
        transcripts[crudo]["words"], phrase_tokens, approx_start, approx_end
    )
    if not result:
        return row, f"[MISS] no candidate words near {row['TC']}"
    new_start, new_end, score = result
    if score < MATCH_THRESHOLD:
        return row, f"[LOW] {crudo} {row['TC']} score={score:.0f} (keeping original)"
    padded_start = max(0, new_start - PAD_START)
    padded_end = new_end + PAD_END
    old_tc = row["TC"]
    row["TC"] = fmt_tc(padded_start, padded_end)
    return row, f"[OK]   {crudo} {old_tc} -> {row['TC']} (score={score:.0f})"


def load_transcripts():
    data = {}
    for j in TRANSCRIPTS_DIR.glob("*.json"):
        data[j.stem] = json.loads(j.read_text(encoding="utf-8"))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "guion_grilla.csv"))
    ap.add_argument("--output", default=str(ROOT / "guion_grilla_refined.csv"))
    args = ap.parse_args()

    transcripts = load_transcripts()
    if not transcripts:
        print(f"No transcripts in {TRANSCRIPTS_DIR}. Run pipeline/transcribe.py first.")
        return

    with open(args.input, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    log_lines = []
    for row in rows:
        row, msg = refine_row(row, transcripts)
        log_lines.append(msg)

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print("\n".join(log_lines))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()

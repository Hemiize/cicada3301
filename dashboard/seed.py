"""Write the first progress.json (real runes and counts from the transcription).
Refuses to overwrite an existing file unless called with --force."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import lp
from solved import S
from words2 import word_spans2
OUT = os.path.join(HERE, "progress.json")
if os.path.exists(OUT) and "--force" not in sys.argv:
    sys.exit("progress.json exists; use --force")
old = {}
if os.path.exists(OUT):
    with open(OUT, encoding="utf-8") as f:
        old = json.load(f)
METHOD = {0: "Atbash", 1: "Vigenère, key DIVINITY", 2: "plain text", 3: "Atbash, then shift 3", 4: "plain text",
          5: "Vigenère, key FIRFUMFERENFE", 6: "plain text", 16: "prime stream φ(p) = p − 1", 17: "plain text"}
ECHO = {7: 5.19, 8: 2.73, 9: 6.19, 11: 6.10, 12: 4.76, 13: 3.73, 14: 5.20, 15: 4.80}
sections = []
for k in range(18):
    runes = [ch for ch in S[k] if ch in lp.RUNE_IDX]
    sections.append({"n": k, "runes": len(runes), "words": len(word_spans2(S[k])), "solved": k in METHOD,
                     "method": METHOD.get(k, "unknown"), "echo": ECHO.get(k)})
sample = []
for a, b in word_spans2(S[7])[:42]:
    rs = [ch for ch in S[7] if ch in lp.RUNE_IDX][a:b]
    sample.append("".join(rs))
now = time.time()
d = {
    "title": "Liber Primus", "subtitle": "Sections 7–15", "status": "unsolved",
    "status_text": "No plaintext yet. A solve is only claimed when code reproduces readable text from the raw runes.",
    "started": "2026-12-06",
    "now": old.get("now", {"text": "Setting up this dashboard.", "since": now}),
    "runes_total": sum(s["runes"] for s in sections if not s["solved"]), "runes_read": 0,
    "sample": sample, "sections": sections,
    "clues": [
        {"id": "doubles", "title": "Doubled runes are missing", "weight": 3, "weight_label": "certain",
         "text": "Two equal runes in a row occur 86 times where chance gives 447. No ordinary cipher does that by itself."},
        {"id": "echo", "title": "Five-apart echo inside words", "weight": 2, "weight_label": "strong",
         "text": "Inside one word a rune equals the rune five places later too often, and never across a word break. It fits five fresh alphabets per word, reused from the sixth rune on."},
        {"id": "flat", "title": "Perfectly flat rune counts", "weight": 3, "weight_label": "certain",
         "text": "All 29 runes are equally frequent. The key values must be spread evenly, so a key made of ordinary text letters is out."},
        {"id": "titles", "title": "Section titles show through", "weight": 2, "weight_label": "strong",
         "text": "Six of eight sections open with a short clause shaped like the titles of the solved pages (chance 0.0008). The word breaks are real."},
        {"id": "lengths", "title": "Too few two-rune words", "weight": 1, "weight_label": "moderate",
         "text": "15.5 % of the words have two runes against 24 % on the solved pages. About 10 % filler runes, or THE written as three runes, would explain it."},
    ],
    "charts": {
        "echo": [{"d": 2, "rate": 3.48, "z": 0.1, "pairs": 7247}, {"d": 3, "rate": 3.71, "z": 1.0, "pairs": 4882}, {"d": 4, "rate": 4.05, "z": 1.9, "pairs": 3237},
                 {"d": 5, "rate": 4.94, "z": 3.8, "pairs": 2105}, {"d": 6, "rate": 2.48, "z": -1.9, "pairs": 1290}, {"d": 7, "rate": 4.10, "z": 1.0, "pairs": 731},
                 {"d": 8, "rate": 2.58, "z": -0.9, "pairs": None}, {"d": 9, "rate": 2.49, "z": -0.7, "pairs": None}],
        "chance": 3.45,
        "doubles": {"found": 86, "expected": 447},
    },
    "rounds": [
        {"n": 1, "title": "Classic ciphers", "outcome": "Periodic keys, shifts, Atbash, simple running keys: nothing."},
        {"n": 2, "title": "Fingerprint of the cipher", "outcome": "Only a random-looking key with suppressed doubles matches the statistics."},
        {"n": 3, "title": "Attack on the fitted family", "outcome": "Number streams with a skip-on-repeat rule: no page opens."},
        {"n": 4, "title": "Autokeys with any table", "outcome": "Cipher-text and plain-text autokeys ruled out statistically."},
        {"n": 5, "title": "Aperiodic number streams", "outcome": "Base-29 digits of π, e, roots and 17 other streams: negative."},
        {"n": 6, "title": "Hash chains", "outcome": "672 hash streams from the book's own words and its page hash: negative."},
        {"n": 7, "title": "Structure of the text", "outcome": "No unencrypted runes; Emerson as key text gives only chance hits."},
        {"n": 8, "title": "Deep offsets and archive material", "outcome": "Keys running through the whole book, hidden image data, random generators: negative."},
        {"n": 9, "title": "Shift-invariant sweeps", "outcome": "36 streams with every constant shift; the doubles sit at random places."},
        {"n": 10, "title": "Generator families", "outcome": "Small modular generators, passphrases, tests free of any alphabet order: negative."},
        {"n": 11, "title": "Chain ciphers and reading orders", "outcome": "The cipher looks at the previous cipher rune, or never repeats and carries 10 % fillers."},
        {"n": 12, "title": "Titles and the five-apart echo", "outcome": "First positive structure since the doubles. Every simple source of the per-word alphabets excluded."},
        {"n": 13, "title": "One section at a time", "outcome": "Each section tested alone, neighbouring text and line starts checked. In progress."},
    ],
    "excluded": ["periodic keys 1–4,000", "number streams (1,700+)", "hash chains", "random generators", "autokeys", "Hill 2–5", "Quagmire I–III",
                 "affine from streams", "key from preceding cipher text", "key from neighbouring lines", "Emerson as key text", "the book as its own key",
                 "hidden image payloads", "5×5 square powers", "keys restarting per line, clause, page", "other reading orders"],
    "events": old.get("events", []),
    "updated": now,
}
with open(OUT, "w", encoding="utf-8", newline=chr(10)) as f:
    json.dump(d, f, ensure_ascii=False, indent=1)
print("written", OUT, d["runes_total"], "runes unread")

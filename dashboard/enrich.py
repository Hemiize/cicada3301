"""Add the detail fields of dashboard version 2 to progress.json (keeps events, rounds, now).
Computed from the transcription: per-section doubles, opening clause, word-length shares, headline
figures.  Hand-written: summary, tracks, run descriptions, the round-14 test ledger, clue texts.
Safe to run again: computed fields are refreshed, hand-written lists are only created if missing
(pass --force to rewrite those too)."""
import sys, os, json, re, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import lp
from solved import S
from words2 import word_spans2
P = os.path.join(HERE, "progress.json")
FORCE = "--force" in sys.argv
with open(P, encoding="utf-8") as f:
    d = json.load(f)

# ---------- computed ----------
plain = {}
try:
    with open(os.path.join(HERE, "..", "solved_plaintext.txt"), encoding="utf-8") as f:
        for block in f.read().split("=== section ")[1:]:
            head, _, body = block.partition("\n")
            n = int(head.split(":")[0]); plain[n] = {"recipe": head.split(":", 1)[1].strip(), "text": " ".join(body.split())}
except OSError:
    pass
NOTE = {9: "contains a literal 7", 10: "nine runes above a 4x4 number square (explained: Fibonacci prime spiral)", 14: "contains a numbered list 1-5",
        15: "ends with a block of 256 bytes written in base 60"}
tot = {"runes": 0, "words": 0, "dbl": 0, "dbl_in": 0, "dbl_x": 0, "pairs_in": 0, "pairs_x": 0}
wl = {"unsolved": [0] * 13, "solved": [0] * 13}
counts = [0] * 29
for s in d["sections"]:
    k = s["n"]; c = lp.idx(S[k]); spans = word_spans2(S[k])
    s["runes"] = len(c); s["words"] = len(spans)
    s["doubles"] = sum(1 for i in range(1, len(c)) if c[i] == c[i - 1])
    r = 0; first = None
    for ch in S[k]:
        if ch in lp.RUNE_IDX:
            r += 1
        elif ch == "." and r and first is None:
            first = r
    s["opening"] = [b - a for a, b in spans if first and b <= first][:8]
    s["note"] = NOTE.get(k, "")
    if k in plain:
        s["plain"] = plain[k]["text"]; s["recipe"] = plain[k]["recipe"]
    for a, b in spans:
        wl["solved" if s["solved"] else "unsolved"][min(b - a, 12)] += 1
    if not s["solved"]:
        inside = set()
        for a, b in spans:
            inside.update(range(a + 1, b))
        for i in range(1, len(c)):
            key = "in" if i in inside else "x"
            tot["pairs_" + key] += 1
            if c[i] == c[i - 1]:
                tot["dbl"] += 1; tot["dbl_" + key] += 1
        tot["runes"] += len(c); tot["words"] += len(spans)
        for x in c:
            counts[x] += 1
n = tot["runes"]
ioc = sum(x * (x - 1) for x in counts) / (n * (n - 1)) * 29
d["runes_total"] = n
d["charts"]["wordlen"] = {"labels": [str(i) for i in range(1, 12)] + ["12+"],
                          "unsolved": [round(100 * x / sum(wl["unsolved"]), 2) for x in wl["unsolved"][1:]],
                          "solved": [round(100 * x / sum(wl["solved"]), 2) for x in wl["solved"][1:]],
                          "n_unsolved": sum(wl["unsolved"]), "n_solved": sum(wl["solved"])}
d["charts"]["doubles"] = {"found": tot["dbl"], "expected": round((n - 9) / 29)}
d["charts"]["counts"] = {"labels": lp.LAT, "values": counts, "mean": round(n / 29, 1)}
d["fingerprint"] = [
    ["Runes in sections 7-15", f"{n:,}", "nine sections, one of them only nine runes"],
    ["Words", f"{tot['words']:,}", f"mean length {n / tot['words']:.2f} runes"],
    ["Evenness of the rune counts", f"{ioc:.3f}", "1.000 = perfectly even; English text gives about 1.77"],
    ["Doubled runes", f"{tot['dbl']} ({100 * tot['dbl'] / n:.2f} %)", f"chance would give about {round(n / 29)} (3.45 %)"],
    ["Doubled runes inside words", f"{tot['dbl_in']} ({100 * tot['dbl_in'] / tot['pairs_in']:.2f} %)", "same suppression inside words"],
    ["Doubled runes across a word break", f"{tot['dbl_x']} ({100 * tot['dbl_x'] / tot['pairs_x']:.2f} %)", "... and across breaks: the rule ignores words"],
    ["Equal runes 5 apart inside a word", "104 of 2,105 (4.94 %)", "chance 3.45 %; 3.7 standard deviations; a lead, not a fact"],
    ["Two-rune words", f"{d['charts']['wordlen']['unsolved'][1]:.1f} %", f"solved pages: {d['charts']['wordlen']['solved'][1]:.1f} %"],
    ["Key period", "none from 1 to 4,000", "no restart at any line, clause, page or section either"],
]

# ---------- hand-written ----------
def put(key, value):
    if FORCE or key not in d:
        d[key] = value

put("summary", {
    "know": [
        "Sections 0-6 and 16-17 are read, and our code reproduces their text from the raw runes. Sections 7-15 (12,956 runes) are not read. Nobody has read them since 2014.",
        "All 29 runes are equally frequent. Whatever the key is, it behaves like random numbers; a key made of ordinary words is out.",
        "A rune almost never follows itself: 86 times where chance gives 447. The cipher either avoids repeating the previous rune, or it never repeats and about one rune in ten is a filler.",
        "The word breaks are real: six of eight sections open with a short clause shaped like the titles on the read pages.",
        "A weaker lead: inside a word, a rune tends to come back five places later. It may still be chance.",
    ],
    "out": [
        "Every repeating key (length 1 to 4,000), keys that restart per line, clause, page or section.",
        "Keys taken from the text itself: autokeys, the runes before or after, the line above, running totals, the book's own solved text.",
        "About 70,000 number sequences (primes, totient, their combinations) used in ten different ways, more than a billion tests.",
        "Hash chains, random generators, passphrases, the hidden image data, the two number squares.",
        "Matrix ciphers, moving-alphabet machines, disks, other reading orders, hidden-message walks.",
    ],
    "open": [
        "The key most likely comes from outside the book (a published text or number list) or from a rule nobody has guessed. Testing outside material needs downloads.",
        "Mechanism track: which concrete enciphering procedure produces exactly this fingerprint?",
        "Audit track: are the transcription, the section split and the word breaks right? Do known titles fit as cribs?",
    ],
})
put("asks", [{"text": "Download OK still open: the OEIS sequence list (stripped.gz) and three texts linked to Cicada (Mabinogion, Blake, Liber AL). Nothing is downloaded until the owner says yes."}])
put("tracks", [
    {"id": "main", "name": "Key sweeps and structure tests", "who": "main", "status": "running", "note": "Three passes over 66,000 composed number sequences; isomorph scan finished.", "t": time.time()},
    {"id": "mech", "name": "Cipher mechanism", "who": "subagent", "status": "running", "note": "Simulates candidate enciphering procedures on English and compares the fingerprint with the real text.", "t": time.time()},
    {"id": "audit", "name": "Audit and cribs", "who": "subagent", "status": "running", "note": "Re-checks transcription, section split and headline figures from the raw files, then places known titles as cribs.", "t": time.time()},
])
put("runs", {
    "expr3": {"title": "66,524 composed sequences, whole text", "what": "Three-level compositions, triples and pairs of number sequences as key through sections 7-15, four index laws, any tableau.", "total": 77597, "control": "97-212"},
    "expr3_sec": {"title": "Composed sequences, each section alone", "what": "The same 66,524 sequences with the key restarting at every section.", "total": 77597, "control": "13-48 per section"},
    "expr3_steps": {"title": "Composed sequences, step view", "what": "Chain-cipher reading: the step from one rune to the next is the enciphered symbol (doubles left out).", "total": 77597, "control": "about 200"},
    "expr3_mod28": {"title": "Composed sequences, key classes mod 28", "what": "For ciphers such as c = p * g^k, which only depend on the key mod 28.", "total": 79351, "control": "20-297"},
    "secsweep_deep": {"title": "Deep per-section sweep", "what": "1,603 two-level sequences, offsets 0-3000, every section alone, five index laws.", "control": "13-48"},
    "secmodm": {"title": "Key classes mod 26 ... 109", "what": "151 streams with the key reduced mod 26, 28, 30, 31, 58, 59, 109; rune tables and step tables.", "control": "20-297"},
    "winlaw": {"title": "Overlapping word windows", "what": "Word w keyed by s[w+j], s[2w+j], ... instead of disjoint blocks of five.", "control": "15 / 202"},
    "seplaw_expr2": {"title": "Key that also steps on separators", "what": "Key index advances on word breaks, full stops and line ends; 1,603 two-level sequences.", "control": "17-219"},
    "isomorph_scan": {"title": "Isomorph scan", "what": "Stretches with the same pattern of repeated runes (sliding or rotating mixed alphabets would leave them)."},
    "context_scan_rev": {"title": "Key from the ciphertext that follows", "what": "292 contexts on the reversed text.", "control": "151"},
    "mech_sim": {"title": "Mechanism simulations (subagent)", "what": "Fingerprint of candidate enciphering procedures run on English."},
})
T = lambda what, tests, top, control, verdict, detail="": {"round": 14, "what": what, "tests": tests, "top": top, "control": control, "verdict": verdict, "detail": detail}
put("tests", [
    T("Hidden-message readings", None, "shuffled-text level", "-", "negative", "Words standing in clear, walks steered by rune or word numbers, every k-th rune, j-th rune of each word."),
    T("Multiplier-and-shift keys, each section alone", 55000000, "8.1", "59-279", "negative", "151 streams; c = a*p + b with a and b from the stream."),
    T("Base-29 digits of a running total", 3205, "3.5", "61", "negative", "Five key symbols per word from the running total of the text before it."),
    T("One number per word read as five base-29 digits", 28000000, "9.9 (decodes to noise)", "94-1,190", "negative", "240 functions in two lists: powers, products of neighbouring primes, a^n mod 29^5, Fibonacci, Catalan ..."),
    T("Key index that steps on separators", 34000000, "noise", "17-219", "negative", "Counting word breaks, full stops and line ends as key positions; 151 streams."),
    T("... the same with 1,603 two-level sequences", 39082743, "8.49", "17-219", "negative", ""),
    T("Echo profile: do runes five apart share an additive alphabet?", None, "0.03 +- 0.10", "0.84", "negative", "Only 'same rune' is raised; no Vigenere-type shift, no five fixed alphabets with one shift per word (z at most 2.4 against 8-72)."),
    T("Doubles and blocks of five", None, "z 3.3", "random places reach 4.1", "negative", "Residues mod 2-60 of the surviving doubles under three ways of counting."),
    T("Overlapping word windows", None, "8.2", "15 / 202", "negative", "151 streams, offsets 0-3000, six window laws. A two-valued stream gives a known artifact of 10.6."),
    T("Key classes mod 26, 28, 30, 31, 58, 59, 109", 89144783, "6.6 / 6.1", "20-297", "negative", "71 million rune tables and 18 million step tables. A first run showed fake scores up to 15 from single doubles; fixed and rerun."),
    T("66,524 composed sequences through the whole text", 80094896, "5.88", "97-212", "negative", "Three-level compositions, triples, pairs with and without index shift; four index laws; offsets 0-300."),
    T("Key symbol from the ciphertext that follows", 292, "4.0 (doubles effect 8.1)", "151", "negative", "Text enciphered from the end, or a word keyed by the next word."),
    T("Sums of the two printed number squares", None, "z -0.8 to +1.1", "-", "negative", "Cipher units compared with the entries of the KNOW THIS squares."),
    T("Deep per-section sweep", 577272360, "9.56 (decodes to noise)", "13-48", "negative", "On top only the known two-valued artifact (about 10)."),
    T("Isomorph scan", None, "within random range", "589 / 901 / 533 pairs", "negative", "Window pairs with the same repeat pattern: 26 / 163 / 191 at lengths 8 / 10 / 12, random text gives 37 / 134 / 203; nothing at length 18 or more."),
    T("Composed sequences, step view", None, "running", "about 200", "running", ""),
    T("Composed sequences, key classes mod 28", None, "running", "20-297", "running", ""),
    T("Composed sequences, each section alone", None, "running", "13-48", "running", ""),
])
for c in d["clues"]:
    if c["id"] == "echo":
        c.update(weight=1, weight_label="lead", text="Inside one word a rune equals the rune five places later too often (104 of 2,105 pairs, strongest in 10-rune words), and not across word breaks. Tested since: no shared shift, no fixed alphabets behind it. With all the distances looked at, it may still be chance.")
    if c["id"] == "lengths":
        c["text"] = "Two-rune words are much rarer than on the read pages. Either about one rune in ten is a filler, or the text is spelled letter by letter (TH as two runes). Both fit equally well, so the fillers have no support of their own."
    if c["id"] == "doubles":
        c["text"] = f"Two equal runes in a row occur {tot['dbl']} times where chance gives {round(n / 29)}. It holds inside words and across word, line and page breaks alike, and the survivors sit at random places. No ordinary cipher does that by itself."
d["updated"] = time.time()
tmp = P + ".tmp"
with open(tmp, "w", encoding="utf-8", newline=chr(10)) as f:
    json.dump(d, f, ensure_ascii=False, indent=1)
os.replace(tmp, P)
print("ok", n, tot, round(ioc, 4))

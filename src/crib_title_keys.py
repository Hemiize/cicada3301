"""Implied keys for the title cribs that fit section / paragraph openings exactly (letter-by-letter
spelling), for the record.  Output: crib_title_keys.txt"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import crib_common as C
import lp

OUT = open(os.path.join(C.ROOT, "crib_title_keys.txt"), "w", encoding="utf-8")
U = C.unsolved()
CASES = [(8, 0, "AN INSTRUCTION", "letter"), (10, 0, "KNOW THESE", "letter"), (14, 0, "THE TRUTH", "letter"),
         (15, 3008, "A QUESTION", "letter"), (9, 692, "A KOAN", "rune"), (13, 1433, None, None)]
for sec, pos, crib, mode in CASES:
    runes, words = U[sec]
    wi = [i for i, w in enumerate(words) if w[0] == pos][0]
    if crib is None:
        lens = []
        j = wi
        while True:
            lens.append(words[j][1] - words[j][0]); j += 1
            if j >= len(words) or words[j][2]:
                break
        print(f"sec {sec} @{pos}: opening clause word lengths {lens}; cipher {lp.to_latin(runes[pos:pos + sum(lens)])} (paragraph on a new page with drop-cap indent)", file=OUT)
        continue
    f = C.letter_word if mode == "letter" else C.rune_word
    wp = [f(w) for w in crib.split()]
    p = [x for w in wp for x in w]
    c = runes[pos:pos + len(p)]
    prev = runes[pos - 1] if pos else None
    print(f"sec {sec} @{pos}: {crib} [{mode}] lengths {[len(w) for w in wp]}; cipher {[lp.LAT[x] for x in c]}", file=OUT)
    for shape, k in C.keys(c, prev, p).items():
        kk = [x for x in k if x is not None]
        print(f"    {shape:12s} {k}  as runes {''.join(lp.LAT[x] + '.' for x in kk)}", file=OUT)
OUT.close()

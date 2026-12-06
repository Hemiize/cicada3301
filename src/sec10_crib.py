"""Section 10: nine runes (4 + 5) above the 4x4 number square.  On the solved pages a number
square follows the words CNOW THIS.  If the first word is CNOW, the key (plain - cipher) is
5, 8, 12, 17: steps 3, 4, 5.  How special is that, and does any polynomial key of degree <= 3
turn both words into dictionary words?"""
import sys, os, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import text_words, rune_spell, plain_spell
N = 29
c = [lp.RUNE_IDX[ch] for ch in S[10] if ch in lp.RUNE_IDX]
w1, w2 = c[:4], c[4:]
print("cipher:", [lp.LAT[x] for x in w1], [lp.LAT[x] for x in w2])
# dictionary: Emerson + solved plaintext, both spellings
TW = text_words(os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt"))
sol = open(os.path.join(os.path.dirname(__file__), "..", "solved_plaintext.txt"), encoding="utf-8").read().upper()
import re, collections
solw = re.findall(r"[A-Z]+", " ".join(l for l in sol.splitlines() if l.startswith("|")))
cnt = collections.Counter(TW); 
for w in solw: cnt[w] += 50
D = {4: {}, 5: {}}
for w, n in cnt.items():
    for sp in (rune_spell, plain_spell):
        try: r = tuple(sp(w))
        except Exception: continue
        if len(r) in D and n >= 2 and n > D[len(r)].get(r, (0, ''))[0]: D[len(r)][r] = (n, w)
print("dictionary: 4-rune words", len(D[4]), " 5-rune words", len(D[5]))
key1 = [(p - x) % N for p, x in zip(rune_spell("CNOW"), w1)]
print("key for CNOW (plain - cipher):", key1, " steps:", [(key1[i + 1] - key1[i]) % N for i in range(3)])
# how many 4-rune dictionary words give a key with constant second difference (any) / constant first difference
quad = []; lin = []
for r, (n, w) in D[4].items():
    k = [(p - x) % N for p, x in zip(r, w1)]
    d = [(k[i + 1] - k[i]) % N for i in range(3)]
    if d[0] == d[1] == d[2]: lin.append((n, w, k))
    elif (d[1] - d[0]) % N == (d[2] - d[1]) % N: quad.append((n, w, k, (d[1] - d[0]) % N))
print(f"4-rune words whose key is an arithmetic progression: {len(lin)} (chance {len(D[4]) / 841:.1f}):", [(w, k) for n, w, k in sorted(lin, reverse=True)[:8]])
print(f"4-rune words whose key has a constant second difference: {len(quad)} (chance {len(D[4]) / 29:.1f}); with second difference +1 or -1:", [(w, k) for n, w, k, dd in sorted(quad, reverse=True) if dd in (1, 28)][:12])
# polynomial keys of degree <= 3 through all nine runes (index 0..8), and with the index restarting at word 2
hits = []
for a, b, d2, d3 in itertools.product(range(N), repeat=4):
    for mode in ("through", "restart"):
        idx = list(range(9)) if mode == "through" else [0, 1, 2, 3, 0, 1, 2, 3, 4]
        k = [(a + b * i + d2 * i * (i - 1) // 2 + d3 * i * (i - 1) * (i - 2) // 6) % N for i in idx]
        p = tuple((x + kk) % N for x, kk in zip(c, k))
        if p[:4] in D[4] and p[4:] in D[5]:
            hits.append((D[4][p[:4]][0] * D[5][p[4:]][0], D[4][p[:4]][1], D[5][p[4:]][1], mode, (a, b, d2, d3)))
        if d3 == 0 and mode == "through" and p[:4] in D[4] and False: pass
hits.sort(reverse=True)
print(f"polynomial keys of degree <= 3 (2 x {N ** 4:,} keys) giving two dictionary words: {len(hits)}; expected by chance about {2 * N ** 4 * len(D[4]) / N ** 4 * len(D[5]) / N ** 5:.1f}")
for h in hits[:25]: print("   ", h[1], h[2], h[3], "key a, b, second, third =", h[4])
# quadratic only
hq = [h for h in hits if h[4][3] == 0]
print("of these with degree <= 2:", [(h[1], h[2], h[3], h[4]) for h in hq[:15]], f"(chance about {2 * N ** 3 * len(D[4]) / N ** 4 * len(D[5]) / N ** 5:.2f})")
# what does the CNOW key give for word 2 when it runs on, restarts, or reverses
kq = lambda i: (5 + 3 * i + i * (i - 1) // 2) % N
for name, idx in (("runs on", [4, 5, 6, 7, 8]), ("restarts", [0, 1, 2, 3, 4]), ("runs on after a gap of one", [5, 6, 7, 8, 9])):
    print(f"   CNOW key, second word, key {name}:", "".join(lp.LAT[(x + kq(i)) % N] for x, i in zip(w2, idx)), "| subtracted:", "".join(lp.LAT[(x - kq(i)) % N] for x, i in zip(w2, idx)))

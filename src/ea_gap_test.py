"""A chain cipher on 28 values (step 1..28 forward from the previous cipher rune) has no room for
a 29th plaintext rune; if that rune were written as 'repeat the previous cipher rune', the cipher
doubles would mark one rare plaintext rune.  Doubles: 86 in 12,956 = 0.66 %.  Candidates by
frequency in rune-spelled English: EA 0.68 %, NG 0.60 %.  EA is the last rune of the alphabet
(index 28).  The word breaks cannot be used (their order carries nothing), so only the spacing
can be compared: gaps between successive doubles against gaps between successive EA / NG in
rune-spelled English without spaces (Emerson, solved pages), scaled by the mean gap."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import rune_spell
rng = np.random.default_rng(6)
N = 29
r = np.concatenate([np.array(lp.idx(S[k])) for k in range(7, 16)])
dpos = np.nonzero(r[1:] == r[:-1])[0] + 1
gd = np.diff(dpos)
print(f"doubles: {len(dpos)}, mean gap {gd.mean():.0f}, sd {gd.std():.0f} (a memoryless process has sd = mean), smallest gaps {sorted(gd)[:8]}, share of gaps under 30: {(gd < 30).mean():.3f} (memoryless: {1 - np.exp(-30 / gd.mean()):.3f})")
raw = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "texts", "emerson_essays1.txt"), encoding="utf-8", errors="replace").read().upper()
e = []
for w in re.findall(r"[A-Z]+", raw):
    try:
        e += list(rune_spell(w))
    except Exception:
        pass
e = np.array(e)
for name, idx in (("EA", 28), ("NG", 21), ("X", 14), ("J", 11), ("IA", 27)):
    pos = np.nonzero(e == idx)[0]; g = np.diff(pos)
    # compare in samples of the unsolved size
    shares = []; sds = []
    for a in range(0, len(e) - 12956, 12956):
        p = pos[(pos >= a) & (pos < a + 12956)]
        if len(p) > 5:
            gg = np.diff(p); shares.append((gg < 30).mean()); sds.append(gg.std() / gg.mean())
    print(f"{name}: frequency {100 * len(pos) / len(e):.2f} %, mean gap {g.mean():.0f}; in samples of 12,956 runes: count {np.mean([((pos >= a) & (pos < a + 12956)).sum() for a in range(0, len(e) - 12956, 12956)]):.0f}, gap sd / mean {np.mean(sds):.2f} (doubles {gd.std() / gd.mean():.2f}), share of gaps under 30: {np.mean(shares):.3f} +- {np.std(shares):.3f} (doubles {(gd < 30).mean():.3f})")
# the runes that are doubled: flat?  And the runes after a double.
h = np.bincount(r[dpos], minlength=N)
print("which rune is doubled (count per rune):", h.tolist(), f"chi-square against flat {((h - len(dpos) / N) ** 2 / (len(dpos) / N)).sum():.1f} on 28")

"""Plan step P4: is the reading order of the words given by the words' own numbers?
If the words had been put in another order (inside a clause, a printed line or a section) and the number
of each word told the reader where it belongs, then sorting the words by that number would bring back
English word order.  English order shows in the lengths alone: a long word is followed by a short one
(neighbour correlation of word lengths about -0.1 in rune spelling), the printed order has none (-0.009).
Keys: index sum and prime sum of the word modulo 2..31, first / second / last rune, last minus first,
first plus last.  Ties keep the printed order.  Units: clause, printed line, section.
Null: the same key values dealt at random to the words of the unit (500 times).
Control: Emerson in the real clause sizes, the real key values of each unit attached in rising order to the
true word order, then printed in random order; sorting must bring the correlation back.
Output: order_numbers.txt"""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp, cumsum_key as CK, agx_lib

rng = np.random.default_rng(7)
Ly = CK.layout(); c = Ly["c"].astype(int); n = len(c); w = Ly["w"]
wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; last = first + L - 1
NW = len(L)
PR = np.array(lp.PRIME)
ws = np.add.reduceat(c, first); wp = np.add.reduceat(PR[c], first)
UN = {"clause": Ly["cl"][first], "line": Ly["ln"][first] + 1000 * Ly["sec"][first], "section": Ly["sec"][first]}

KEYS = {}
for m in range(2, 32):
    KEYS[f"index sum mod {m}"] = ws % m
    KEYS[f"prime sum mod {m}"] = wp % m
KEYS["first rune"] = c[first]
KEYS["last rune"] = c[last]
KEYS["second rune"] = np.where(L > 1, c[np.minimum(first + 1, n - 1)], 0)
KEYS["last minus first"] = (c[last] - c[first]) % 29
KEYS["first plus last"] = (c[first] + c[last]) % 29
KEYS["prime of first rune"] = PR[c[first]]


def stat(Ls, unit, key):
    """neighbour correlation of lengths after a stable sort by (unit, key); pairs inside a unit only"""
    o = np.lexsort((np.arange(len(Ls)), key, unit))
    x = Ls[o] - Ls.mean(); u = unit[o]
    ok = u[1:] == u[:-1]
    return float((x[1:] * x[:-1])[ok].mean() / x.var())


def deal(unit, key):
    """the key values of every unit dealt at random to its words"""
    o = np.lexsort((rng.random(len(key)), unit))
    out = np.empty_like(key); out[o] = key[np.lexsort((np.arange(len(key)), unit))]
    return out


def unit_ids(unit):
    _, inv = np.unique(unit, return_inverse=True)
    return inv


if __name__ == "__main__":
    out = open(os.path.join(os.path.dirname(__file__), "..", "order_numbers.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s); out.write(s + "\n"); out.flush()

    tok = agx_lib.english_tokens()
    eL = np.array([len(t) for t in tok])
    P(f"{NW} words; printed order, neighbour correlation of lengths inside clauses: {stat(L, unit_ids(UN['clause']), np.zeros(NW, int)):+.3f}")
    P(f"Emerson + Mabinogion in rune spelling, same clause sizes: "
      f"{np.mean([stat(eL[s:s + NW], unit_ids(UN['clause']), np.zeros(NW, int)) for s in range(0, 60000, 3000)]):+.3f}")
    res = []
    for un, unit in UN.items():
        unit = unit_ids(unit)
        for kn, key in KEYS.items():
            r = stat(L, unit, key)
            nl = np.array([stat(L, unit, deal(unit, key)) for _ in range(500)])
            z = (r - nl.mean()) / nl.std()
            # control: English lengths in true order get the unit's key values in rising order, print order random
            cz = []
            for s in (0, 20000, 40000):
                e = eL[s:s + NW]
                ks = key[np.lexsort((key, unit))]                    # rising inside each unit, unit order kept
                perm = np.lexsort((rng.random(NW), unit))             # random print order inside each unit
                eP = np.empty(NW, int); kP = np.empty(NW, int)
                eP[np.arange(NW)] = e[perm]; kP[np.arange(NW)] = ks[perm]
                rc = stat(eP, unit, kP)
                cn = np.array([stat(eP, unit, deal(unit, kP)) for _ in range(100)])
                cz.append((rc - cn.mean()) / cn.std())
            res.append((z, un, kn, r, nl.mean(), nl.std(), float(np.mean(cz))))
        P(f"unit {un}: done ({len(KEYS)} keys)")
    res.sort()
    P("\nmost negative (English direction):")
    for z, un, kn, r, m, s, cz in res[:12]:
        P(f"  {un:8s} {kn:22s} r {r:+.3f} (dealt {m:+.3f} +- {s:.3f})  z {z:+.2f}   control z {cz:+.1f}")
    P("most positive:")
    for z, un, kn, r, m, s, cz in res[-6:]:
        P(f"  {un:8s} {kn:22s} r {r:+.3f} (dealt {m:+.3f} +- {s:.3f})  z {z:+.2f}   control z {cz:+.1f}")
    zs = np.array([x[0] for x in res]); czs = np.array([x[6] for x in res])
    P(f"\n{len(res)} tests: z mean {zs.mean():+.2f}, sd {zs.std():.2f}, min {zs.min():+.2f}, max {zs.max():+.2f}")
    for un in UN:
        cc = np.array([x[6] for x in res if x[1] == un])
        P(f"control z by unit {un}: median {np.median(cc):+.1f}, weakest {cc.max():+.1f}, strongest {cc.min():+.1f}")

"""Number sequences as key for the two kinds of word, any tableau (plan step P8).
The earlier word-law sweeps (expr3_word_sweep.py) counted every word alike.  With the parity split the natural
laws are different: only even-sum words use a block of five key values, so the key index should count
even-sum words, or count what each kind of word consumes.
Laws (t = number of the even-sum word, j = place in the word, G = running consumption):
   A2  5 t + (j mod 5)                      even-sum words only
   E2  t + (j mod 5)                        even-sum words only
   B2  sum of min(L, 5) over earlier even-sum words + (j mod 5)
   F5  odd-sum word uses L values one by one, even-sum word a block of 5 used in turn     (all runes)
   Fm  the same with a block of min(L, 5)                                                 (all runes)
   FL  every word advances the key by L, even-sum words use only the first five in turn   (all runes)
each counted through the whole text and restarted at every section.  Key offsets 0-300.
Statistic: chi-square of the table 'key value x rune' as z; a true key gives z in the hundreds.
Usage: even_law_sweep.py control | base | part parts"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv; sys.argv = ["x"]
import expr3_word_sweep as X
sys.argv = _argv
import lp
from solved import S
from words2 import word_spans2
N = 29; NOFF = 301


def build():
    laws = {k: [] for k in ("A2", "E2", "B2", "F5", "Fm", "FL", "A2s", "E2s", "B2s", "F5s", "Fms", "FLs")}
    cs = []; even = []
    t = 0; b2 = 0; g5 = 0; gm = 0; gl = 0
    for k in range(7, 16):
        c = np.array(lp.idx(S[k])); cs.append(c)
        ts = 0; b2s = 0; g5s = 0; gms = 0; gls = 0
        for a, b in word_spans2(S[k]):
            Lw = b - a; ev = int(c[a:b].sum()) % 2 == 0; j = np.arange(Lw); j5 = j % 5
            even.append(np.full(Lw, ev))
            if ev:
                laws["A2"].append(5 * t + j5); laws["E2"].append(t + j5); laws["B2"].append(b2 + j5)
                laws["A2s"].append(5 * ts + j5); laws["E2s"].append(ts + j5); laws["B2s"].append(b2s + j5)
                laws["F5"].append(g5 + j5); laws["Fm"].append(gm + j5); laws["FL"].append(gl + j5)
                laws["F5s"].append(g5s + j5); laws["Fms"].append(gms + j5); laws["FLs"].append(gls + j5)
                t += 1; ts += 1; b2 += min(Lw, 5); b2s += min(Lw, 5)
                g5 += 5; gm += min(Lw, 5); g5s += 5; gms += min(Lw, 5)
            else:
                for nm in ("A2", "E2", "B2", "A2s", "E2s", "B2s"):
                    laws[nm].append(np.zeros(Lw, int))
                laws["F5"].append(g5 + j); laws["Fm"].append(gm + j); laws["FL"].append(gl + j)
                laws["F5s"].append(g5s + j); laws["Fms"].append(gms + j); laws["FLs"].append(gls + j)
                g5 += Lw; gm += Lw; g5s += Lw; gms += Lw
            gl += Lw; gls += Lw
    return np.concatenate(cs), np.concatenate(even), {k: np.concatenate(v) for k, v in laws.items()}


C, EVEN, LAWS = build()
ONLY_EVEN = os.environ.get("EVEN_ONLY") == "1"      # the mixed laws F were already swept in word_key_parity.py
EVONLY = {"A2", "E2", "B2", "A2s", "E2s", "B2s"}
NEED = max(int(v.max()) for v in LAWS.values()) + NOFF + 3


def run(s, c=None):
    c = C if c is None else c
    out = {}
    for nm, idx in LAWS.items():
        if ONLY_EVEN and nm not in EVONLY:
            continue
        if nm in EVONLY:
            z = X.tab(s, c[EVEN], idx[EVEN], NOFF)
        else:
            z = X.tab(s, c, idx, NOFF)
        out[nm] = z
    return out


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(41)
    e = X.e
    l1 = e.gen_level1()
    if sys.argv[1] == "control":
        from fingerprint import prose_corpus
        s0 = ((l1["phi(p_n)"][:NEED] * l1["sigma(n)"][1:NEED + 1]) % N).astype(np.int64)
        eng = np.array(prose_corpus("runes", "train")[:len(C)])
        for law in ("A2", "B2s", "F5", "FLs"):
            T = np.array([rng.permutation(N) for _ in range(N)])
            enc = T[s0[77 + LAWS[law]], eng]
            ctl = enc.copy()
            if law in EVONLY:
                ctl[~EVEN] = rng.integers(0, N, int((~EVEN).sum()))      # odd-sum words: noise
            z = run(s0, ctl)
            print(f"control: key phi(p_n) * sigma(n+1) at offset 77 under law {law}: " + "; ".join(f"{k} {v.max():.0f}@{int(v.argmax())}" for k, v in z.items()))
        print(f"[{time.time() - t0:.0f}s]"); sys.exit()
    if sys.argv[1] == "base":
        l2 = e.gen_level2(l1)
        gen = list(l1.items()) + list(l2.items()); tag = "base"
    else:
        part, parts = int(sys.argv[1]), int(sys.argv[2]); gen = X.streams(part, parts); tag = f"{part}of{parts}"
    out = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", f"even_law_sweep_{tag}.txt"), "w", encoding="utf-8")
    best = []; allz = []; ns = 0
    for nm, v in gen:
        v = np.asarray(v)
        if len(v) < NEED:
            continue
        s = (v[:NEED] % N).astype(np.int64)
        if len(np.unique(s[:2000])) < 20:          # few-valued keys fake large scores (earlier trap)
            continue
        z = run(s); ns += 1
        for law, zz in z.items():
            i = int(zz.argmax()); best.append((float(zz[i]), nm, law, i)); allz.append(float(zz[i]))
        if ns % 200 == 0:
            best.sort(reverse=True); best = best[:40]
            print(f"{ns} sequences, largest so far {best[0][0]:.1f} ({best[0][1]}, {best[0][2]}, offset {best[0][3]})  [{time.time() - t0:.0f}s]", flush=True)
    best.sort(reverse=True); allz = np.array(allz)
    out.write(f"{ns} sequences x 12 laws x {NOFF} offsets; largest z per (sequence, law): mean {allz.mean():.2f}, sd {allz.std():.2f}\n")
    for z, nm, law, i in best[:40]:
        out.write(f"{z:7.2f}  {law:4s} offset {i:3d}  {nm}\n")
    out.close(); print(open(out.name, encoding="utf-8").read()[:3000]); print(f"[{time.time() - t0:.0f}s]")

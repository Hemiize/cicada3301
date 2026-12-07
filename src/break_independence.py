"""Do the printed word breaks, full stops and line ends tell anything about the runes around them?
If the layout was laid over the rune stream without regard to its content (or is a decoy), every
statistic below must look like the same statistic with the word lengths of the section put in a
random order (runes fixed, breaks re-placed).  1,000 re-placements per statistic.
Statistics: chi-square of the rune counts at word-initial / word-final / second / last-but-one
places, in one-rune words, in two-rune words (as pairs: first, second), after a stop, before a
stop; chi-square of the step (next rune minus this rune, mod 29) across a break and inside words;
coincidences inside words at distances 1-9; first rune = last rune of a word."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
from words2 import word_spans2
rng = np.random.default_rng(21)
UN = list(range(7, 16))
data = []
for k in UN:
    t = S[k]; r = np.array(lp.idx(t)); sp = word_spans2(t); L = np.array([b - a for a, b in sp])
    rr = 0; stops = []
    for ch in t:
        if ch in lp.RUNE_IDX:
            rr += 1
        elif ch == ".":
            stops.append(rr)
    ends = np.cumsum(L); stopw = np.array([int(np.searchsorted(ends, s)) for s in stops if s in set(ends.tolist())])
    data.append((r, L, stopw))
ALL = np.concatenate([d[0] for d in data]); base = np.bincount(ALL, minlength=29) / len(ALL)


def chi(v):
    h = np.bincount(v, minlength=29); e = base * len(v)
    return float(((h - e) ** 2 / e).sum())


def stats(perm):
    ini = []; fin = []; sec = []; pen = []; one = []; two1 = []; two2 = []; aft = []; bef = []; sa = []; si = []
    co = np.zeros(10); pairs = np.zeros(10); fl = 0; flp = 0
    for r, L, stopw in data:
        if perm:
            # re-place the breaks: word lengths in random order; stops stay at the same word numbers
            L = rng.permutation(L)
        e = np.cumsum(L); s = e - L
        ini.append(r[s]); fin.append(r[e - 1])
        m = L >= 3; sec.append(r[s[m] + 1]); pen.append(r[e[m] - 2])
        one.append(r[s[L == 1]]); two1.append(r[s[L == 2]]); two2.append(r[s[L == 2] + 1])
        sw = stopw[stopw + 1 < len(L)]
        aft.append(r[s[sw + 1]]); bef.append(r[e[sw] - 1])
        d = (r[1:] - r[:-1]) % 29; isb = np.zeros(len(r) - 1, bool); isb[e[:-1] - 1] = True
        sa.append(d[isb]); si.append(d[~isb])
        wid = np.repeat(np.arange(len(L)), L)
        for g in range(1, 10):
            same = wid[:-g] == wid[g:]
            co[g] += (r[:-g][same] == r[g:][same]).sum(); pairs[g] += same.sum()
        m2 = L >= 2; fl += (r[s[m2]] == r[e[m2] - 1]).sum(); flp += m2.sum()
    out = {"word-initial runes": chi(np.concatenate(ini)), "word-final runes": chi(np.concatenate(fin)), "second rune of a word": chi(np.concatenate(sec)),
           "last-but-one rune": chi(np.concatenate(pen)), "one-rune words": chi(np.concatenate(one)), "two-rune words, first": chi(np.concatenate(two1)),
           "two-rune words, second": chi(np.concatenate(two2)), "rune after a stop": chi(np.concatenate(aft)), "rune before a stop": chi(np.concatenate(bef))}
    for nm, v in (("step across a break", np.concatenate(sa)), ("step inside words", np.concatenate(si))):
        h = np.bincount(v, minlength=29)[1:]; ee = h.sum() / 28
        out[nm + " (zero left out)"] = float(((h - ee) ** 2 / ee).sum())
    for g in range(1, 10):
        out[f"coincidences inside words, distance {g}"] = co[g] / pairs[g] * 100
    out["first rune = last rune of the word"] = fl / flp * 100
    return out


real = stats(False); sims = [stats(True) for _ in range(1000)]
print(f"{'statistic':46s} {'real':>8s} {'re-placed breaks':>18s} {'z':>6s} {'P(>=)':>6s}")
zs = []
for nm, v in real.items():
    a = np.array([s[nm] for s in sims]); z = (v - a.mean()) / a.std(); zs.append(z)
    print(f"{nm:46s} {v:8.2f} {a.mean():10.2f} +-{a.std():5.2f} {z:+6.2f} {(a >= v).mean():6.3f}")
print(f"{len(zs)} statistics: mean z {np.mean(zs):+.2f}, sd {np.std(zs):.2f}, largest {max(zs):+.2f}, smallest {min(zs):+.2f}")

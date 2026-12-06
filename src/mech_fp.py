"""Mechanism track: common fingerprint of a cipher text given as a list of units
(each unit = list of words, each word = list of rune indices; adjacency is counted
inside a unit across word breaks, never across units)."""
import sys, os, re, math, random
sys.path.insert(0, os.path.dirname(__file__))
import lp, solved, words2

N = 29


def real_units():
    """Sections 7-15 (10 is skipped: 9 runes) as lists of words."""
    units = []
    for k in (7, 8, 9, 11, 12, 13, 14, 15):
        t = solved.S[k]
        c = lp.idx(t)
        units.append([c[a:b] for a, b in words2.word_spans2(t)])
    return units


def emerson_words(spelling="runes", part="train"):
    path = os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt")
    raw = open(path, encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper()
    ws = re.findall(r"[A-Z]+", raw)[30:]
    cut = int(len(ws) * 0.9)
    ws = ws[:cut] if part == "train" else ws[cut:]
    out = []
    for w in ws:
        try:
            out.append(words2.plain_spell(w) if spelling == "letters" else words2.rune_spell(w))
        except (ValueError, KeyError):
            pass
    return [w for w in out if w]


def sample_units(words, n_runes=12956, unit_len=1600, rng=random):
    """Contiguous chunks of the word list, about n_runes runes, cut into units."""
    tot = sum(len(w) for w in words)
    start = rng.randrange(0, len(words) - 4000)
    units, cur, cl, got = [], [], 0, 0
    i = start
    while got < n_runes:
        w = words[i]; i += 1
        cur.append(list(w)); cl += len(w); got += len(w)
        if cl >= unit_len:
            units.append(cur); cur, cl = [], 0
    if cur:
        units.append(cur)
    return units


def fingerprint(units):
    stream_pairs_in = stream_pairs_x = dbl_in = dbl_x = 0
    lag2 = lag2n = 0
    trip = 0
    lagk = {k: [0, 0] for k in range(1, 10)}       # inside one word
    counts = [0] * N
    cond = [[0] * N for _ in range(N)]
    wl = []
    dpos = []      # global positions of doubles
    gpos = 0
    for u in units:
        s, brk = [], []
        for w in u:
            wl.append(len(w))
            for j, x in enumerate(w):
                s.append(x); brk.append(j == 0)
            for k in range(1, 10):
                for j in range(len(w) - k):
                    lagk[k][1] += 1
                    lagk[k][0] += w[j] == w[j + k]
        for i, x in enumerate(s):
            counts[x] += 1
            if i:
                cond[s[i - 1]][x] += 1
                if brk[i]:
                    stream_pairs_x += 1; dbl_x += s[i] == s[i - 1]
                else:
                    stream_pairs_in += 1; dbl_in += s[i] == s[i - 1]
                if s[i] == s[i - 1]:
                    dpos.append(gpos + i)
            if i >= 2:
                lag2n += 1; lag2 += s[i] == s[i - 2]
                trip += s[i] == s[i - 1] == s[i - 2]
        gpos += len(s) + 1000
    n = sum(counts)
    e = n / N
    chi = sum((c - e) ** 2 / e for c in counts)
    # conditional: chi2 of the off-diagonal table (rows = previous rune), normalised as z
    rows_chi = 0.0
    for a in range(N):
        r = cond[a]; tot = sum(r) - r[a]
        if tot == 0:
            continue
        ee = tot / (N - 1)
        rows_chi += sum((r[b] - ee) ** 2 / ee for b in range(N) if b != a)
    dof = N * (N - 2)
    cond_z = (rows_chi - dof) / math.sqrt(2 * dof)
    nw = len(wl)
    sh = [sum(1 for x in wl if x == L) / nw for L in range(1, 9)]
    # lag-1 correlation of word lengths
    m = sum(wl) / nw
    v = sum((x - m) ** 2 for x in wl) / nw
    r1 = sum((wl[i] - m) * (wl[i + 1] - m) for i in range(nw - 1)) / (nw - 1) / v
    return dict(n=n, dbl=(dbl_in + dbl_x) / (stream_pairs_in + stream_pairs_x), dbl_in=dbl_in / max(1, stream_pairs_in),
                dbl_x=dbl_x / max(1, stream_pairs_x), ndbl=dbl_in + dbl_x, lag2=lag2 / lag2n, trip=trip,
                **{f"w{k}": lagk[k][0] / max(1, lagk[k][1]) for k in range(2, 10)},
                chi=chi, cond_z=cond_z, mean_wl=sum(wl) / nw, wl2=sh[1], wl3=sh[2], wl1=sh[0], wl4=sh[3], r1=r1,
                dpos=dpos)


KEYS = ["n", "ndbl", "dbl", "dbl_in", "dbl_x", "lag2", "trip", "w2", "w3", "w4", "w5", "w6", "w7", "chi", "cond_z",
        "mean_wl", "wl1", "wl2", "wl3", "wl4", "r1"]


def fmt(d, keys=KEYS):
    out = []
    for k in keys:
        v = d[k]
        if isinstance(v, tuple):
            out.append(f"{k}={v[0]:.4g}±{v[1]:.2g}")
        else:
            out.append(f"{k}={v:.4g}")
    return " ".join(out)


def summarize(fps):
    res = {}
    for k in KEYS:
        xs = [f[k] for f in fps]
        m = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))
        res[k] = (m, sd)
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    f = fingerprint(real_units())
    print("REAL", fmt(f))
    # doubles gap residues for close pairs
    d = f["dpos"]
    gaps = [b - a for i, a in enumerate(d) for b in d[i + 1:] if b - a <= 60]
    print("close double pairs (gap<=60):", len(gaps), sorted(gaps))
    for m in (2, 3, 4, 5, 6):
        print(m, [sum(1 for g in gaps if g % m == r) for r in range(m)])

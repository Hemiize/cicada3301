"""Last gap of plan step P2: keys that obey a linear recurrence modulo 29 (order 1 to 4), whatever the seed,
the constant, the starting point and the places where the key slips.
If cipher = plain +- key and key[i] = a1 key[i-1] + ... + ar key[i-r] + d, then
    t[i] = c[i] - a1 c[i-1] - ... - ar c[i-r]   (mod 29)
depends on the plaintext alone (plus the constant d), so for English it is not flat, and a slip of the key
spoils only r + 1 values.  This covers Fibonacci-like keys, arithmetic and geometric progressions,
polynomial keys up to degree 3, and every shift register of order <= 4 over the 29 runes.
Statistic: chi-square of the counts of t against flat (28 degrees of freedom), for all 29^r coefficient sets.
Null: random runes with the doubles deficit.  Control: Emerson under such a key with the skip rule.
Output: recurrence_filter.txt"""
import sys, os, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp, cumsum_key as CK, agx_lib

N = 29
rng = np.random.default_rng(11)
V = np.arange(N)
# LINE[a][u, v] = (u - a v) mod 29 : folds a joint table of (base, lagged rune) into the counts of t
LINE = np.array([((V[:, None] - a * V[None, :]) % N).ravel() for a in range(N)])


def chi(counts):
    counts = np.asarray(counts, float)
    e = counts.sum(-1, keepdims=True) / N
    return ((counts - e) ** 2 / e).sum(-1)


def scan(c, order, top=5):
    """all coefficient sets of this order; returns (best list, all chi-squares as array)"""
    c = np.asarray(c)
    m = len(c) - order
    cur = c[order:]
    lag = [c[order - j: order - j + m] for j in range(1, order + 1)]
    res = np.empty((N,) * order)
    for head in itertools.product(range(N), repeat=order - 1):
        base = cur.copy()
        for j, a in enumerate(head):
            base = base - a * lag[j]
        base %= N
        H = np.bincount(base * N + lag[order - 1], minlength=N * N).astype(float)
        cnt = np.array([np.bincount(LINE[a], weights=H, minlength=N) for a in range(N)])
        res[head] = chi(cnt)
    flat = res.ravel().copy()
    # known and trivial cells: all-zero (the rune counts themselves) and c[i] - c[i-1] (the doubles deficit)
    triv = [(0,) * order, (1,) + (0,) * (order - 1)]
    for t in triv:
        res[t] = 0
    idx = np.argsort(res.ravel())[::-1][:top]
    best = [(float(res.ravel()[i]), np.unravel_index(i, res.shape)) for i in idx]
    return best, res


def null_text(n):
    out = np.empty(n, int); out[0] = rng.integers(N)
    for i in range(1, n):
        x = rng.integers(N)
        if x == out[i - 1] and rng.random() < 0.81:
            x = rng.integers(N)
        out[i] = x
    return out


def planted(p, coef, d=3, sign=1, skip=True):
    """English under a recurrence key; a rune that would repeat the one before makes the key step once more"""
    r = len(coef)
    k = list(rng.integers(0, N, r))
    out = []
    ki = 0

    def nxt():
        v = (sum(a * k[-1 - j] for j, a in enumerate(coef)) + d) % N
        k.append(v); return v
    for i, x in enumerate(p):
        kv = nxt()
        y = (x + sign * kv) % N
        if skip and out and y == out[-1] and rng.random() < 0.81:
            kv = nxt(); y = (x + sign * kv) % N
        out.append(y)
    return np.array(out)


if __name__ == "__main__":
    out = open(os.path.join(os.path.dirname(__file__), "..", "recurrence_filter.txt"), "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s); out.write(s + "\n"); out.flush()

    Ly = CK.layout(); c = Ly["c"].astype(int); sec = Ly["sec"]; n = len(c)
    eng = np.concatenate(agx_lib.english_tokens())[5000:5000 + n]
    P(f"{n} runes; flat chi-square has mean 28, sd 7.5")
    for order in (1, 2, 3, 4):
        nn = {1: 40, 2: 40, 3: 12, 4: 3}[order]
        nulls = [scan(null_text(n), order, 1)[0][0][0] for _ in range(nn)]
        best, res = scan(c, order)
        P(f"\norder {order}: {N ** order} coefficient sets; random texts' largest chi-square "
          f"{np.mean(nulls):.1f} +- {np.std(nulls):.1f} (max {np.max(nulls):.1f}, {nn} texts)")
        P("  real text, largest: " + "; ".join(f"{b:.1f} at a={tuple(int(x) for x in a)}" for b, a in best))
        coef = {1: (5,), 2: (1, 1), 3: (3, 0, 7), 4: (1, 0, 0, 2)}[order]
        for skip in (False, True):
            ct = planted(eng, coef, skip=skip)
            b, r2 = scan(ct, order, 3)
            P(f"  control, Emerson under key {coef}{' with the skip rule' if skip else ''}: chi-square at the true set "
              f"{r2[coef]:.1f}; largest {b[0][0]:.1f} at {tuple(int(x) for x in b[0][1])}")
        if order <= 3:
            for s in np.unique(sec):
                cs = c[sec == s]
                bs, _ = scan(cs, order, 1)
                nl = [scan(null_text(len(cs)), order, 1)[0][0][0] for _ in range(10)]
                P(f"  section {s} ({len(cs)} runes): largest {bs[0][0]:.1f} at {tuple(int(x) for x in bs[0][1])}; "
                  f"random {np.mean(nl):.1f} +- {np.std(nl):.1f}")

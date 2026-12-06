"""Key = running total of the cipher text itself.
State S_i = sum over the earlier cipher runes of w(c_j), reduced mod m; the alphabet used for
rune i is chosen by the state.  Keyless, but with unlimited memory, so the tests on the last
one or two cipher runes do not cover it.  If such a state selects the alphabet, all runes
with the same state share one substitution: class coincidence test (alphabet-independent)
on the cipher runes and on the cipher differences.
Weights w: rune index, index + 1, Gematria prime, prime - 1 (totient), prime of index + 1...
Reductions: mod m for m = 2..130, and mod a large modulus (3301, 1033, 29^2, 28*29) then
mod 29 or 28.  Total restarts per section, page, line, clause or word, or never.  The total
may include the rune itself shifted by lag 1 or 2 (state up to rune i-1 or i-2).
Usage: cumstate_test.py [nsim]"""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S, word_spans
from fingerprint import english_corpus
N = 29
PR = np.array(lp.PRIME, dtype=np.int64)
W = {"index": np.arange(N), "index+1": np.arange(N) + 1, "prime": PR, "prime-1": PR - 1,
     "index^2": np.arange(N) ** 2, "prime^2": PR * PR}
MODS = [(m, None) for m in range(2, 131)] + [(M, r) for M in (3301, 1033, 841, 812, 109, 113, 1229) for r in (29, 28)]


def units(k):
    """Start index of every section / page / line / clause / word for section k."""
    text = S[k]
    out = {"section": [0], "line": [0], "clause": [0], "word": [0], "page": [0]}
    pos = 0; prev = None
    for ch in text:
        if ch in lp.RUNE_IDX:
            pos += 1
        else:
            if ch == "\n" or ch == "/":
                out["line"].append(pos)
            if ch in ".:,;?!":
                out["clause"].append(pos)
            if ch in "%&$":
                out["page"].append(pos)
            out["word"].append(pos)
    return {u: sorted(set(x for x in v if x < pos)) for u, v in out.items()}


def state(c, w, starts, lag):
    """Total of w(c_j) for j <= i - lag since the last restart (0 at a restart)."""
    v = w[c]
    cs = np.concatenate([[0], np.cumsum(v)])            # cs[i] = sum of v[0..i-1]
    n = len(c)
    st = np.zeros(n, dtype=np.int64)
    sidx = np.searchsorted(starts, np.arange(n), side="right") - 1
    base = np.array(starts)[sidx]
    upto = np.maximum(np.arange(n) - lag + 1, base)      # sum over j in [base, i - lag]
    st = cs[upto] - cs[base]
    return st


def zclass(sym, cls, ncls, kap):
    cell = cls * N + sym
    h = np.bincount(cell, minlength=ncls * N).astype(np.float64)
    hc = np.bincount(cls, minlength=ncls).astype(np.float64)
    co = ((h * h).sum() - len(sym)) / 2
    pairs = ((hc * hc).sum() - len(sym)) / 2
    if pairs < 200:
        return 0.0
    return (co - pairs * kap) / np.sqrt(pairs * kap * (1 - kap))


def run(secs, U):
    """secs: dict k -> runes; U: dict k -> unit starts.  Returns list of (z, description)."""
    res = []
    call = np.concatenate([secs[k] for k in secs])
    dall = np.concatenate([np.concatenate([[0], (secs[k][1:] - secs[k][:-1]) % N]) for k in secs])
    f = np.bincount(call, minlength=N) / len(call); k1 = float((f * f).sum())
    keep = np.concatenate([np.concatenate([[False], np.ones(len(secs[k]) - 1, bool)]) for k in secs])
    fd = np.bincount(dall[keep], minlength=N) / keep.sum(); k3 = float((fd * fd).sum())
    for wn, w in W.items():
        for unit in ("section", "page", "line", "clause", "word", "text"):
            for lag in (1, 2):
                if unit == "text":
                    off = 0; st = []
                    stt = state(call, w, [0], lag)
                else:
                    stt = np.concatenate([state(secs[k], w, U[k][unit], lag) for k in secs])
                for M, r in MODS:
                    cls = stt % M
                    ncls = M
                    if r is not None:
                        cls = cls % r; ncls = r
                    z1 = zclass(call, cls, ncls, k1)
                    z3 = zclass(dall[keep], cls[keep], ncls, k3)
                    res.append((z1, f"runes, w={wn}, restart per {unit}, lag {lag}, mod {M}" + (f" then mod {r}" if r else "")))
                    res.append((z3, f"differences, w={wn}, restart per {unit}, lag {lag}, mod {M}" + (f" then mod {r}" if r else "")))
    return res


def fake(n, rng):
    c = rng.integers(0, N, n)
    for i in range(1, n):
        if c[i] == c[i - 1] and rng.random() < 0.81:
            c[i] = (c[i] + rng.integers(1, N)) % N
    return c


if __name__ == "__main__":
    nsim = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rng = np.random.default_rng(4)
    secs = {k: np.array(lp.idx(S[k]), dtype=np.int64) for k in (7, 8, 9, 11, 12, 13, 14, 15)}
    U = {k: units(k) for k in secs}
    print("units per section 7:", {u: len(v) for u, v in U[7].items()})
    # control: English, alphabet chosen by the running total of prime values of the cipher runes mod 29, per section
    A = [rng.permutation(N) for _ in range(N)]
    eng = english_corpus(30000); pos = 0; ctrl = {}
    for k in secs:
        n = len(secs[k]); out = []; tot = 0
        for i in range(n):
            x = int(A[tot % N][eng[pos]]); pos += 1
            out.append(x); tot += int(PR[x])
        ctrl[k] = np.array(out)
    r = sorted(run(ctrl, U), reverse=True)[:3]
    print("control (alphabet by running prime total mod 29, restart per section):"); [print(f"   z = {z:.1f}  {d}") for z, d in r]; sys.stdout.flush()
    r = sorted(run(secs, U), reverse=True)
    print(f"REAL: {len(r)} tests; largest:"); [print(f"   z = {z:.2f}  {d}") for z, d in r[:8]]; sys.stdout.flush()
    mx = []
    for s in range(nsim):
        fk = {k: fake(len(secs[k]), rng) for k in secs}
        mx.append(max(run(fk, U))[0])
        print(f"random text {s}: largest z = {mx[-1]:.2f}"); sys.stdout.flush()

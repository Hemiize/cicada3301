"""One re-ordered rune alphabet on both sides, slid by five key runes per word: an exact search.

Model: there is an order of the 29 runes (positions pos[r] in 0..28) such that inside a word
    pos[c[i]] = pos[p[i]] + k[i mod 5]   (mod 29),
with five fresh key runes for every word.  Then for every pair of places five apart
    pos[c[i+5]] - pos[c[i]] - pos[p[i+5]] + pos[p[i]] = 0   (mod 29):
a LINEAR equation for the unknown positions once the plaintext word is guessed.  Equal cipher runes five
apart need equal plaintext runes and the reverse, so a cipher word only admits dictionary words with its
own echo pattern.  A set of right guesses leaves a solution that places all 29 runes differently; wrong
guesses soon force two runes onto one place.  Depth-first search over the dictionary candidates of a few
long words, with that contradiction as the cut; a word may also be skipped (not in the dictionary).
Every order of the alphabet is covered at once (no climbing, no chance of a missed optimum).

Every survivor is checked on all other words: the differences five apart, taken in the found order, must
match a dictionary word.  Control: the same search on a planted text (random order, a share of the words
replaced by random runes to stand for words missing from the dictionary).
Usage: python src/same_alphabet_dfs.py [kind even|odd|all] [words in the search] [skips allowed]
Output: same_alphabet_dfs.txt"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from lag_signature import build_dictionary, L, first, nw, c0, N, ROOT
from words2 import rune_spell, text_words
from numba import njit, prange

LAG = 5
BYLEN = True      # pick the search words by number of equations (random words look strong by the candidate count)
INV = np.zeros(N, np.int64)
for a in range(1, N):
    INV[a] = pow(a, N - 2, N)


@njit(cache=True)
def _insert(R, piv, rank, row, INV):
    """R: reduced row echelon basis (rank rows used), piv[k] = pivot column of row k.  Adds row; returns the new rank."""
    v = row.copy()
    for k in range(rank):
        f = v[piv[k]]
        if f:
            for j in range(29):
                v[j] = (v[j] - f * R[k, j]) % 29
    p = -1
    for j in range(29):
        if v[j]:
            p = j; break
    if p < 0:
        return rank
    s = INV[v[p]]
    for j in range(29):
        v[j] = (v[j] * s) % 29
    for k in range(rank):
        f = R[k, p]
        if f:
            for j in range(29):
                R[k, j] = (R[k, j] - f * v[j]) % 29
    for j in range(29):
        R[rank, j] = v[j]
    piv[rank] = p
    return rank + 1


@njit(cache=True)
def _clash(R, piv, rank):
    """True when the equations force two runes onto the same place."""
    isp = np.zeros(29, np.bool_)
    for k in range(rank):
        isp[piv[k]] = True
    # a pivot rune equal to a free rune: row = e_p - e_f
    for k in range(rank):
        cnt = 0; ok = True
        for j in range(29):
            if j != piv[k] and R[k, j]:
                cnt += 1
                if R[k, j] != 28:
                    ok = False
        if cnt == 1 and ok:
            return True
        if cnt == 0:
            return True                      # pos[p] = 0 for every solution: impossible, the constants are solutions
    # two pivot runes with the same expression in the free runes
    for a in range(rank):
        for b in range(a + 1, rank):
            same = True
            for j in range(29):
                if not isp[j] and R[a, j] != R[b, j]:
                    same = False; break
            if same:
                return True
    return False


@njit(cache=True)
def _dfs(ROWS, NROW, START, COUNT, K, maxskip, first_choice, cap, INV):
    """ROWS[q]: up to 9 equations of candidate q; candidates of word k are START[k]..START[k]+COUNT[k]-1.
    first_choice: candidate index (relative) of word 0, or -1 for a skip.  Returns found assignments and node counts."""
    found = np.full((cap, K), -2, np.int64); nf = 0
    nodes = np.zeros(K, np.int64)
    Rs = np.zeros((K + 1, 29, 29), np.int64); Ps = np.zeros((K + 1, 29), np.int64); rk = np.zeros(K + 1, np.int64)
    choice = np.full(K, -2, np.int64); skips = np.zeros(K + 1, np.int64)
    # level 0
    if first_choice >= 0:
        q = START[0] + first_choice
        r = 0
        for e in range(NROW[q]):
            r = _insert(Rs[1], Ps[1], r, ROWS[q, e], INV)
        rk[1] = r
        if _clash(Rs[1], Ps[1], r):
            return found, nf, nodes
        skips[1] = 0
    else:
        if maxskip < 1:
            return found, nf, nodes
        rk[1] = 0; skips[1] = 1
    choice[0] = first_choice; nodes[0] += 1
    k = 1; nxt = np.full(K + 1, -1, np.int64)        # next candidate to try at each level (-1 = skip first)
    nxt[1] = -1
    while k >= 1:
        if k == K:
            if rk[K] >= 25 and nf < cap:
                for j in range(K):
                    found[nf, j] = choice[j]
                nf += 1
            k -= 1
            continue
        j = nxt[k]
        if j >= COUNT[k]:
            k -= 1
            continue
        nxt[k] = j + 1
        if j == -1:
            if skips[k] + 1 > maxskip:
                continue
            for a in range(rk[k]):
                for b in range(29):
                    Rs[k + 1, a, b] = Rs[k, a, b]
                Ps[k + 1, a] = Ps[k, a]
            rk[k + 1] = rk[k]; skips[k + 1] = skips[k] + 1
        else:
            for a in range(rk[k]):
                for b in range(29):
                    Rs[k + 1, a, b] = Rs[k, a, b]
                Ps[k + 1, a] = Ps[k, a]
            r = rk[k]; q = START[k] + j
            for e in range(NROW[q]):
                r = _insert(Rs[k + 1], Ps[k + 1], r, ROWS[q, e], INV)
            if r >= 28 or _clash(Rs[k + 1], Ps[k + 1], r):
                continue
            rk[k + 1] = r; skips[k + 1] = skips[k]
        choice[k] = j; nodes[k] += 1
        k += 1
        if k < K:
            nxt[k] = -1
    return found, nf, nodes


@njit(parallel=True, cache=True)
def _search(ROWS, NROW, START, COUNT, K, maxskip, cap, INV):
    n0 = COUNT[0] + 1
    F = np.full((n0, cap, K), -2, np.int64); NF = np.zeros(n0, np.int64); ND = np.zeros((n0, K), np.int64)
    for a in prange(n0):
        f, nf, nodes = _dfs(ROWS, NROW, START, COUNT, K, maxskip, a - 1, cap, INV)
        F[a] = f; NF[a] = nf; ND[a] = nodes
    return F, NF, ND


def equations(x, y):
    """rows of the linear system for cipher word x and plaintext word y (zero rows dropped)"""
    rows = []
    for i in range(len(x) - LAG):
        v = np.zeros(N, np.int64)
        v[x[i + LAG]] += 1; v[x[i]] -= 1; v[y[i + LAG]] -= 1; v[y[i]] += 1
        v %= N
        if v.any():
            rows.append(v)
    return rows


def candidates(x, D):
    """dictionary words with the echo pattern of x whose own equations force no clash"""
    l = len(x)
    if l not in D:
        return []
    eq = x[LAG:] == x[:-LAG]; W = D[l]; ok = ((W[:, LAG:] == W[:, :-LAG]) == eq).all(1)
    out = []
    for y in W[ok]:
        rows = equations(x, y)
        R = np.zeros((N, N), np.int64); piv = np.zeros(N, np.int64); r = 0
        for v in rows:
            r = _insert(R, piv, r, v, INV)
        if r == 0 or not _clash(R, piv, r):
            out.append((y, rows, r))
    return out


def solve(c, sel, D, names, Pr, K=5, maxskip=1, lmin=10, pool=None, cap=64, tag=""):
    """returns list of (matches, order, readings)"""
    words = [t for t in np.where(sel & (L >= lmin))[0]]
    info = []
    for t in words:
        x = c[first[t]:first[t] + L[t]]; cand = candidates(x, D)
        if not cand:
            continue
        r = int(np.median([q[2] for q in cand]))
        if r >= 3:
            info.append(((-r, len(cand)) if BYLEN else np.log(len(cand) + 1) / r, t, cand, r))
    info.sort(key=lambda q: q[0])
    use = info[:K] if pool is None else [info[i] for i in pool]
    use.sort(key=lambda q: len(q[2]))
    Pr(f"   {tag}words in the search (word, runes, candidates, equations each): " + "; ".join(f"{t} {L[t]} {len(cd)} {r}" for _, t, cd, r in use))
    tot = sum(len(q[2]) for q in use)
    ROWS = np.zeros((tot, 9, N), np.int64); NROW = np.zeros(tot, np.int64); START = np.zeros(K, np.int64); COUNT = np.zeros(K, np.int64); o = 0
    for k, (_, t, cd, r) in enumerate(use):
        START[k] = o; COUNT[k] = len(cd)
        for y, rows, _r in cd:
            NROW[o] = len(rows)
            for e, v in enumerate(rows):
                ROWS[o, e] = v
            o += 1
    t0 = time.time()
    F, NF, ND = _search(ROWS, NROW, START, COUNT, K, maxskip, cap, INV)
    Pr(f"   {tag}nodes per level: {ND.sum(0).tolist()}; assignments that leave an order of the alphabet: {int(NF.sum())}  ({time.time() - t0:.0f} s)")
    res = []
    for a in range(len(NF)):
        for i in range(int(NF[a])):
            ch = F[a, i]; R = np.zeros((N, N), np.int64); piv = np.zeros(N, np.int64); r = 0; guess = []
            for k, j in enumerate(ch):
                if j < 0:
                    guess.append("-"); continue
                y, rows, _r = use[k][2][j]; guess.append(names[tuple(int(v) for v in y)])
                for v in rows:
                    r = _insert(R, piv, r, v, INV)
            if r < 25:
                continue
            free = [j for j in range(N) if j not in set(piv[:r].tolist())]
            # constant shift and scale are free: fix free[0] = 0, free[1] = 1, try every value of the others
            import itertools
            for rest in itertools.product(range(N), repeat=len(free) - 2):
                pos = np.zeros(N, np.int64); pos[free[0]] = 0; pos[free[1]] = 1
                for f, v in zip(free[2:], rest):
                    pos[f] = v
                for k in range(r):
                    pos[piv[k]] = (-(R[k, free] * pos[free]).sum()) % N
                if len(set(pos.tolist())) != N:
                    continue
                m, reads = check(c, sel, D, names, pos)
                res.append((m, pos, guess, reads))
    res.sort(key=lambda q: -q[0])
    return res


def check(c, sel, D, names, pos, lmin=7):
    """words of lmin+ runes whose differences five apart (in the order pos) match a dictionary word with the same echo pattern"""
    m = 0; reads = []; tot = 0
    sigs = {}
    for l in D:
        if l >= lmin:
            W = D[l]; s = (pos[W[:, LAG:]] - pos[W[:, :-LAG]]) % N
            sigs[l] = {}
            for row, y in zip(s, W):
                sigs[l].setdefault(row.tobytes(), y)
    for t in np.where(sel & (L >= lmin))[0]:
        l = int(L[t])
        if l not in sigs:
            continue
        x = c[first[t]:first[t] + l]; s = ((pos[x[LAG:]] - pos[x[:-LAG]]) % N).tobytes(); tot += 1
        if s in sigs[l]:
            m += 1; reads.append((int(t), names[tuple(int(v) for v in sigs[l][s])]))
    return m, reads


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "even"
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    maxskip = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    out = open(os.path.join(ROOT, f"same_alphabet_dfs_{kind}.txt"), "w", encoding="utf-8")

    def Pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()

    rng = np.random.default_rng(53)
    POOLS = [list(range(K)), list(range(1, K + 1))]
    beta = np.add.reduceat(c0, first) % 2
    sel = (beta == 0) if kind == "even" else (beta == 1) if kind == "odd" else np.ones(nw, bool)
    D, names = build_dictionary(top=200000)
    Pr(f"kind {kind}; {K} words in the search, {maxskip} may be skipped; dictionary words by length: " + str({l: len(D[l]) for l in sorted(D) if l >= 7}))

    # planted control: Emerson words in the chosen slots, 15 % replaced by random runes
    toks = {}
    for wd in text_words(os.path.join(ROOT, "data/texts/emerson_essays1.txt")):
        try:
            r = rune_spell(wd)
        except Exception:
            continue
        toks.setdefault(len(r), []).append(np.asarray(r, dtype=int))
    for rep in range(2):
        A = rng.permutation(N); iA = np.argsort(A); x = c0.copy()
        for t in np.where(sel)[0]:
            l = int(L[t])
            if l not in toks:
                continue
            p = toks[l][rng.integers(len(toks[l]))] if rng.random() < 0.85 else rng.integers(0, N, l)
            x[first[t]:first[t] + l] = A[(iA[p] + rng.integers(0, N, 5)[np.arange(l) % 5]) % N]
        Pr(f"\n== planted {rep + 1}: English words under one random order, 15 % of the words random runes")
        tm, _ = check(x, sel, D, names, iA)
        Pr(f"   the true order reads {tm} words of 7+ runes")
        best = None
        for trial, pool in enumerate(POOLS):
            res = solve(x, sel, D, names, Pr, K, maxskip, pool=pool, tag=f"set {trial + 1}: ")
            for m, pos, guess, reads in res[:2]:
                Pr(f"      order found from {guess}: reads {m} words of 7+ runes")
            if res and (best is None or res[0][0] > best):
                best = res[0][0]
        Pr(f"   best over the sets: {best} words read (true order {tm})")

    Pr("\n== the text")
    allres = []
    for trial, pool in enumerate(POOLS):
        res = solve(c0, sel, D, names, Pr, K, maxskip, pool=pool, tag=f"set {trial + 1}: ")
        for m, pos, guess, reads in res[:3]:
            Pr(f"      order from {guess}: reads {m} words of 7+ runes: " + ", ".join(f"{t}:{wd}" for t, wd in reads[:12]))
        allres += res
    # chance level of the check: random orders
    rm = [check(c0, sel, D, names, rng.permutation(N))[0] for _ in range(20)]
    Pr(f"   random orders read {np.mean(rm):.1f} words of 7+ runes on average (largest {max(rm)})")
    out.close()

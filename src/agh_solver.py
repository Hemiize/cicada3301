"""Constraint solver for a hot segment: five unknown substitution alphabets (place mod 5, shared by all
words of the segment), plaintext words in letter spelling from a dictionary, word lengths kept.
Beam search over word assignments (most-linked words first); consistency = bijection per place class.
Score = sum of word log-probabilities (unigram)."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agh_common import P

class Dict:
    def __init__(self, lp, per_len=6000):
        self.by_len = {}
        for x, v in lp.items():
            self.by_len.setdefault(len(x), []).append((v, x))
        self.idx = {}
        for l in self.by_len:
            lst = sorted(self.by_len[l], reverse=True)[:per_len]
            self.by_len[l] = lst
            bits = {}
            for i, (v, x) in enumerate(lst):
                for q, a in enumerate(x):
                    bits[(q, a)] = bits.get((q, a), 0) | (1 << i)
            self.idx[l] = bits
        self.full = {l: (1 << len(self.by_len[l])) - 1 for l in self.by_len}

    def pattern_ok(self, cx, px):
        n = len(cx)
        for q in range(n):
            for q2 in range(q + P, n, P):
                if (cx[q] == cx[q2]) != (px[q] == px[q2]): return False
        return True


def order_words(cw):
    """most-linked first: links = same-class equal runes between words"""
    n = len(cw)
    def links(i, j):
        s = 0
        for q, v in enumerate(cw[i]):
            for q2 in range(q % P, len(cw[j]), P):
                s += cw[j][q2] == v
        return s
    Lk = [[links(i, j) if i != j else 0 for j in range(n)] for i in range(n)]
    rest = list(range(n)); order = []
    first = max(rest, key=lambda i: (sum(Lk[i]), len(cw[i]))); order.append(first); rest.remove(first)
    while rest:
        nx = max(rest, key=lambda i: (sum(Lk[i][j] for j in order), sum(Lk[i]), len(cw[i])))
        order.append(nx); rest.remove(nx)
    linked = [sum(Lk[i]) > 0 for i in range(n)]
    return order, linked


def solve(cw, D, beam=2000, M=40, nbest=10):
    """cw: list of cipher words (tuples of rune indices). returns list of (score, [plain words in segment order])"""
    order, linked = order_words(cw)
    states = [(0.0, (), tuple({} for _ in range(P)), tuple({} for _ in range(P)))]
    for i in order:
        x = cw[i]; l = len(x)
        if l not in D.by_len: return []
        lst = D.by_len[l]; bits = D.idx[l]; new = []
        for sc, asg, fwd, inv in states:
            mask = D.full[l]
            free_q = []
            for q, v in enumerate(x):
                t = q % P
                if v in inv[t]:
                    mask &= bits.get((q, inv[t][v]), 0)
                    if not mask: break
                else:
                    free_q.append(q)
            if not mask: continue
            got = 0
            while mask and got < M:
                low = mask & -mask; k = low.bit_length() - 1; mask ^= low
                v_, px = lst[k]
                ok = True
                for q in free_q:
                    if px[q] in fwd[q % P]: ok = False; break
                if not ok or not D.pattern_ok(x, px): continue
                # build new maps
                nf = list(fwd); ni = list(inv); copied = set()
                for q in free_q:
                    t = q % P
                    if t not in copied: nf[t] = dict(nf[t]); ni[t] = dict(ni[t]); copied.add(t)
                    nf[t][px[q]] = x[q]; ni[t][x[q]] = px[q]
                new.append((sc + v_, asg + ((i, px),), tuple(nf), tuple(ni)))
                got += 1
        new.sort(key=lambda s: -s[0]); states = new[:beam]
        if not states: return []
    out = []; seen = set()
    for sc, asg, _, _ in states:
        d = dict(asg); words = tuple(d[i] for i in range(len(cw)))
        if words in seen: continue
        seen.add(words); out.append((sc, list(words)))
        if len(out) >= nbest: break
    return out


def consistent(cw, pw):
    """is the plaintext assignment consistent with one bijection per class?"""
    fwd = [{} for _ in range(P)]; inv = [{} for _ in range(P)]
    for x, p in zip(cw, pw):
        if len(x) != len(p): return False
        for q, (v, a) in enumerate(zip(x, p)):
            t = q % P
            if fwd[t].get(a, v) != v or inv[t].get(v, a) != a: return False
            fwd[t][a] = v; inv[t][v] = a
    return True

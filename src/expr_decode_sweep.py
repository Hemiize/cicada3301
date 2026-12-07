"""Decode sweep over the enumerated sequences of expr_sweep.py (one- and two-level
compositions and all pairwise sums, differences and products of the one-level ones).
plaintext = (+-c +- stream + t) mod 29 for all 29 shifts t, key offset 0..300, on the
first 60 runes of every unsolved section; the second 30-rune half may slip 0-2 key
positions (a skipped key element).  English bigram score, about -151 +- 12 for English.
Usage: expr_decode_sweep.py part parts"""
import sys, os, time, itertools
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
sys.path.insert(0, os.path.dirname(__file__))
_argv = sys.argv; sys.argv = ["x"]
import expr_sweep as e
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")
import lp
from solved import S

N = 29
NOFF = 301
H = 30

from fingerprint import english_corpus
_corpus = english_corpus(60000)
_A = np.full((N, N), 0.5)
for _a, _b in zip(_corpus, _corpus[1:]):
    _A[_a, _b] += 1
_LOGA = np.log(_A / _A.sum(1, keepdims=True)).astype(np.float32)
_i = np.arange(N)
LT = np.stack([_LOGA[np.ix_((_i + t) % N, (_i + t) % N)].ravel() for t in range(N)])   # LT[t][a * 29 + b] = log P(b + t | a + t)
WINS = [(k, np.array(lp.idx(S[k])[:2 * H], dtype=np.int64)) for k in (7, 8, 9, 11, 12, 13, 14, 15)]
if os.environ.get("DEC_NEW"):                  # the five titled starts found on the page images
    WINS = [(f"{k} from {a0}", np.array(lp.idx(S[k])[a0:a0 + 2 * H], dtype=np.int64)) for k, a0 in ((8, 119), (8, 812), (13, 1433), (14, 1468), (15, 3008))]


def score_batch(K, c):
    """K: (B, >= NOFF + 2H + 2) key values. Returns best (score, stream index, description)."""
    W = win(K, H, axis=1)                                  # (B, n - H + 1, H)
    A = W[:, :NOFF]
    Bs = [W[:, H + s:H + s + NOFF] for s in range(3)]
    c1, c2 = c[:H], c[H:]
    best = (-1e9, -1, "")
    for cs in (1, -1):
        for sg in (1, -1):
            P1 = (cs * c1[None, None, :] + sg * A) % N
            f1 = P1[..., :-1] * N + P1[..., 1:]
            P2 = [(cs * c2[None, None, :] + sg * b) % N for b in Bs]
            f2 = [p[..., :-1] * N + p[..., 1:] for p in P2]
            for t in range(N):
                lt = LT[t]
                s2 = np.maximum(np.maximum(lt[f2[0]].sum(-1), lt[f2[1]].sum(-1)), lt[f2[2]].sum(-1))
                sc = lt[f1].sum(-1) + s2
                i = int(sc.argmax()); b, o = divmod(i, sc.shape[1])
                if sc[b, o] > best[0]:
                    slip = int(np.argmax([lt[f[b, o]].sum() for f in f2]))
                    txt = lp.to_latin(list((P1[b, o] + t) % N)) + "|" + lp.to_latin(list((P2[slip][b, o] + t) % N))
                    best = (float(sc[b, o]), b, f"off={o} c{cs:+d} s{sg:+d} shift={t} slip={slip}: {txt}")
    return best


if __name__ == "__main__":
    part = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    parts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    t0 = time.time()
    l1 = e.gen_level1(); l2 = e.gen_level2(l1)
    need = NOFF + 2 * H + 4
    # control
    from fingerprint import english_corpus
    eng = np.array(english_corpus(3000)[900:960])
    key = ((l1["phi(p_n)"] + l1["sigma(n)"]) % N).astype(np.int64)
    kk = np.concatenate([key[123:123 + 40], key[123 + 41:123 + 61]])      # one key element skipped after 40 runes
    ctrl = (5 - eng - kk) % N
    sc, _, d = score_batch(key[None, :need], ctrl)
    print(f"control (phi(p_n) + sigma(n) from offset 123, negated, shift 5, one skipped key element): {sc:.1f}  {d}"); sys.stdout.flush()
    names, rows = [], []
    best = {k: (-1e9, "") for k, _ in WINS}
    count = 0

    def flush():
        global names, rows, count
        if not rows:
            return
        K = np.stack(rows)
        for k, c in WINS:
            sc, b, d = score_batch(K, c)
            if sc > best[k][0]:
                best[k] = (sc, f"{names[b]}  {d}")
        count += len(rows)
        names, rows = [], []

    def feed(name, raw):
        s29 = np.asarray(raw[:need] % N).astype(np.int64)
        if np.bincount(s29, minlength=N).max() > 0.2 * need:      # low-entropy streams give runs of one rune
            return
        names.append(name); rows.append(s29)
        if len(rows) >= 48:
            flush()

    if part == 0:
        singles = dict(l1); singles.update(l2)
        for nm, v in singles.items():
            feed(nm, v)
        flush()
        print(f"singles done: {count} streams  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    pairs = list(itertools.combinations(list(l1), 2))
    for j, (a, b) in enumerate(pairs):
        if j % parts != part:
            continue
        x, y = l1[a][:need] % N, l1[b][:need] % N
        feed(f"{a} + {b}", x + y); feed(f"{a} - {b}", x - y); feed(f"{a} * {b}", x * y)
        if j % (parts * 400) == part:
            bb = max(best.values())
            print(f"  pair {j}/{len(pairs)}: {count} streams, best {bb[0]:.1f}  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    flush()
    print(f"\n{count} streams. Best per section (English about -151 +- 12, a hit about -170 or better):")
    for k, _ in WINS:
        print(f"  sec {k}: {best[k][0]:7.1f}  {best[k][1][:170]}")

"""Does a key stream decide where the surviving doubles are?
81 % of the would-be doubles were removed, 19 % stayed.  If the rule that lets a double
through depends on the key element at that position (for example 'no check when the key
value is in some set'), the key values at the 86 doubles are confined to a few residues.
Test: chi-square of the key residues (mod m) at the doubles against the residues of the
stream in general, for every stream, key offset and modulus; positions counted through
the whole unsolved text and inside each section.  Only 86 positions are needed, so every
offset is cheap.  A rule confined to 19 % of the residues would give chi-square near 360.
Usage: doubles_stream_test.py main | expr"""
import sys, os, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S

N = 29
secs = {k: np.array(lp.idx(S[k]), dtype=np.int64) for k in range(7, 16)}
PG, PS = [], []
base = 0
for k in range(7, 16):
    c = secs[k]
    d = np.nonzero(c[1:] == c[:-1])[0] + 1          # index of the second rune of a double
    PG += list(base + d); PS += list(d)
    base += len(c)
PG = np.array(PG); PS = np.array(PS)
TOTAL = base
MODS = [29, 28, 30, 31] + list(range(2, 13))


SECLEN = [len(secs[k]) for k in range(7, 16)]


def chi_all(s, P, noff, m, span):
    """chi-square of the residues s[o + P] mod m against the residues of the stream at ALL text
    positions for the same offset o (so a stream whose residues drift along the text is not
    counted as a hit), for o < noff.  Cells with expectation under 1 are pooled."""
    sm = s % m
    idx = np.arange(noff)[:, None] + P[None, :]
    v = sm[idx]
    h = np.bincount((v + (np.arange(noff) * m)[:, None]).ravel(), minlength=noff * m).reshape(noff, m).astype(np.float64)
    oh = np.zeros((len(sm) + 1, m)); oh[np.arange(1, len(sm) + 1), sm] = 1
    C = np.cumsum(oh, axis=0)
    o = np.arange(noff)
    if span == TOTAL:
        base = C[o + TOTAL] - C[o]
    else:
        base = sum(C[o + L] - C[o] for L in SECLEN)
    pr = base / base.sum(1, keepdims=True)
    e = len(P) * pr                                   # (noff, m)
    rare = e < 1.0
    hr = np.where(rare, h, 0).sum(1); er = np.where(rare, e, 0).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = np.where(rare, 0, (h - e) ** 2 / e).sum(1) + np.where(er > 0.5, (hr - er) ** 2 / np.where(er > 0, er, 1), 0)
    df = np.maximum((~rare).sum(1) + (er > 0.5) - 1, 1)
    return chi, df, h


def z_of(chi, df):
    # Wilson-Hilferty normal approximation
    return ((chi / df) ** (1 / 3) - (1 - 2 / (9 * df))) / np.sqrt(2 / (9 * df))


def run(streams, noff_g, noff_s, label):
    best = []
    for nm, s in streams.items():
        s = np.asarray(s).astype(np.int64)
        for P, noff, span, where in ((PG, noff_g, TOTAL, "whole text"), (PS, noff_s, 3316, "in section")):
            if len(s) < noff + span + 2:
                noff = len(s) - span - 2
                if noff < 1:
                    continue
            for m in MODS:
                if len(np.unique(s[:5000] % m)) < 2:
                    continue
                chi, df, h = chi_all(s, P, noff, m, span)
                zz = z_of(chi, df)
                o = int(zz.argmax())
                best.append((float(zz[o]), float(chi[o]), int(df[o]), nm, where, m, o, h[o].astype(int).tolist()))
        if len(best) > 3000:
            best.sort(reverse=True); del best[300:]
    best.sort(reverse=True)
    print(f"{label}: {len(streams)} streams; largest deviations (z from chi-square; a key-dependent rule gives chi-square in the hundreds):")
    for z, chi, df, nm, where, m, o, h in best[:12]:
        print(f"  z = {z:5.2f}  chi2 = {chi:6.1f} (df {df})  {nm}  {where}  mod {m}  offset {o}  counts {h}")
    sys.stdout.flush()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    t0 = time.time()
    print(f"{len(PG)} doubles; whole text {TOTAL} runes")
    # control: doubles pass only where a random key value is in a set of 6 residues
    rng = np.random.default_rng(8)
    key = rng.integers(0, 10**6, 40000)
    allowed = set(rng.choice(N, 6, replace=False).tolist())
    cand = [i for i in range(1, TOTAL) if (key[777 + i] % N) in allowed]
    Pc = np.array(sorted(rng.choice(cand, 86, replace=False)))
    chi, df, h = chi_all(key, Pc, 2000, 29, TOTAL)
    print(f"control (doubles only where key mod 29 is in a set of 6, offset 777): chi2 = {chi.max():.0f} at offset {int(chi.argmax())}, z = {z_of(chi, df).max():.1f}; typical other offset {np.median(chi):.0f}")
    if mode == "main":
        import shift_sweep as ss
        import shift_sweep3 as s3
        funcs, _ = s3.build()
        raw = {}
        # raw integer streams where available (other moduli than 29 need them); fall back to the mod-29 streams
        try:
            from stream_sweep import STREAMS as B
            raw.update({k: np.asarray(v, dtype=object) for k, v in B.items()})
        except Exception as ex:
            print("stream_sweep not usable:", ex)
        streams = {k: np.array([int(x) for x in v[:34000]], dtype=np.int64) for k, v in raw.items() if len(v) >= 14000 and max(v[:34000]) < 2**62}
        for k, v in list(ss.STREAMS.items()) + list(funcs.items()):
            if k not in streams and len(v) >= 14000:
                streams[k + " (mod 29 only)"] = np.asarray(v[:34000]).astype(np.int64)
        print(f"{len(streams)} streams loaded  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
        run(streams, 20000, 20000, "main streams, offsets 0-20,000")
    else:
        os.environ["EXPR_NOFF"] = "4001"; os.environ["EXPR_LIM"] = "3200000"
        _argv = sys.argv; sys.argv = ["x"]
        import expr_sweep as e
        sys.argv = _argv
        l1 = e.gen_level1(); l2 = e.gen_level2(l1)
        streams = dict(l1); streams.update(l2)
        streams = {k: v for k, v in streams.items() if np.abs(v).max() < 2**62}
        print(f"{len(streams)} sequences  [{time.time() - t0:.0f}s]"); sys.stdout.flush()
        run(streams, 4000, 4000, "one- and two-level sequences, offsets 0-4,000")
        import itertools
        pairs = {}
        names = list(l1)
        for a, b in itertools.combinations(names, 2):
            x, y = l1[a], l1[b]
            pairs[f"{a} + {b}"] = x + y; pairs[f"{a} - {b}"] = x - y
            if np.abs(x).max() < 2**30 and np.abs(y).max() < 2**30:
                pairs[f"{a} * {b}"] = x * y
        MODS = [29, 28, 2, 3, 4, 5, 6, 7]
        run(pairs, 301, 301, "pairs of one-level sequences, offsets 0-300")
    print(f"[{time.time() - t0:.0f}s]")

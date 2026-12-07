"""How universal is the word-length order signal?  Lag-1 correlation of word lengths inside
sentences, and the word before / after a full stop against the mean, for every text at hand
(letter spelling), in samples of 2,896 words where the text is long enough."""
import sys, os, re, html
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def sentences(path, htm=False):
    raw = open(path, encoding="utf-8", errors="replace").read()
    if htm:
        raw = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    a = raw.find("*** START"); b = raw.find("*** END")
    if a >= 0 and b > a:
        raw = raw[a:b]
    out = []
    for sent in re.split(r"[.!?]+", raw):
        ws = [len(w) for w in re.findall(r"[^\W\d_]+", sent)]
        if ws:
            out.append(ws)
    return out


def stats(c):
    allw = np.array([x for cl in c for x in cl], float); mu = allw.mean(); var = allw.var()
    x = np.array([cl[i] for cl in c for i in range(len(cl) - 1)], float); y = np.array([cl[i + 1] for cl in c for i in range(len(cl) - 1)], float)
    r = ((x - mu) * (y - mu)).mean() / var
    bef = np.mean([cl[-1] for cl in c]); aft = np.mean([cl[0] for cl in c])
    return r, bef - mu, aft - mu, mu, len(allw)


def report(name, c):
    r, b, a, mu, n = stats(c)
    line = f"{name:34s} {n:7d} words, mean {mu:.2f}: neighbour correlation {r:+.3f}; word before a stop {b:+.2f}, after {a:+.2f}"
    # samples of 2,896 words
    rs = []; cur = []; cnt = 0
    for cl in c:
        cur.append(cl); cnt += len(cl)
        if cnt >= 2896:
            rs.append(stats(cur)[0]); cur = []; cnt = 0
    if len(rs) >= 3:
        line += f"   samples of 2,896 words: correlation {np.mean(rs):+.3f} (sd {np.std(rs):.3f}, closest to zero {max(rs):+.3f})"
    print(line)


if __name__ == "__main__":
    srcs = [("Emerson, Essays I", os.path.join(ROOT, "data", "texts", "emerson_essays1.txt"), False), ("Mabinogion (English)", os.path.join(ROOT, "downloads", "mabinogion", "pg5160.txt"), False),
            ("Blake, Marriage", os.path.join(ROOT, "downloads", "blake_marriage", "pg45315.txt"), False), ("Blake, Songs (verse)", os.path.join(ROOT, "downloads", "blake_songs", "pg1934.txt"), False),
            ("Liber AL", os.path.join(ROOT, "downloads", "liber_al", "engccxx.htm"), True)]
    for d in sorted(os.listdir(os.path.join(ROOT, "downloads"))):
        if d.startswith("lang_"):
            for f in os.listdir(os.path.join(ROOT, "downloads", d)):
                srcs.append((d[5:], os.path.join(ROOT, "downloads", d, f), False))
    for nm, p, h in srcs:
        report(nm, sentences(p, h))
    print("unsolved pages (for comparison): neighbour correlation -0.009 +- 0.019; word before a stop -0.24, after -0.07")

"""agp step 3: are the printed word breaks the units of the encipherment, or free cuts of a stream?
Statistic: rate of equal runes five apart inside even-sum words (pairs wholly inside a word) and inside odd-sum words.
Segmentations: printed; every break moved by -1/0/+1 at random (p = 1/3, 2/3 moved); every break moved by +1;
by -1; breaks re-drawn at random with the printed length list shuffled (same number of words).
Planted texts (English words in letter spelling, 2,896 words, lengths as English):
  WORDS: each word enciphered with five alphabets by place mod 5; a parity flag per word decides: flag 0 -> the five
         alphabets are kept (echo), flag 1 -> a fresh alphabet per rune (no echo); the last rune is re-drawn until the
         word's index sum has the parity of the flag (so parity = flag, as observed).
  STREAM: the letter stream enciphered with five alphabets by place mod 5 counted along the stream, renewed every
          4-8 runes at random, then cut at the printed word lengths (breaks independent of the alphabets)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import agp_corpus as A
from words2 import plain_spell

rng = np.random.default_rng(5); OUT = []; N = 29


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


def echo(c, lens):
    st = np.r_[0, np.cumsum(lens)[:-1]]; sums = np.add.reduceat(c, st); par = sums % 2
    wid = np.repeat(np.arange(len(lens)), lens)
    i = np.arange(len(c) - 5); same = wid[i] == wid[i + 5]; eq = c[i] == c[i + 5]
    pw = par[wid[i]]
    r = {}
    for p in (0, 1):
        m = same & (pw == p); r[p] = (eq[m].sum(), m.sum())
    return r


def shift(lens, prob, direction=None):
    br = np.cumsum(lens)[:-1].copy(); n = int(np.sum(lens))
    mv = rng.random(len(br)) < prob
    d = rng.choice([-1, 1], len(br)) if direction is None else np.full(len(br), direction)
    nb = br + np.where(mv, d, 0)
    nb = np.clip(nb, 1, n - 1); nb = np.unique(nb)
    return np.diff(np.r_[0, nb, n])


def table(name, c, lens, reps=200):
    r = echo(c, lens); out = [f"  {name}"]
    def fmt(r): return f"even {r[0][0]}/{r[0][1]} = {100 * r[0][0] / max(1, r[0][1]):.2f} %, odd {r[1][0]}/{r[1][1]} = {100 * r[1][0] / max(1, r[1][1]):.2f} %"
    say(f"  {name}: printed breaks: " + fmt(r))
    for lab, fn in (("moved -1/+1, p 1/3", lambda: shift(lens, 1 / 3)), ("moved -1/+1, p 2/3", lambda: shift(lens, 2 / 3)),
                    ("all moved +1", lambda: shift(lens, 1.0, 1)), ("all moved -1", lambda: shift(lens, 1.0, -1)),
                    ("random breaks, same lengths", lambda: rng.permutation(lens))):
        ev = []; od = []
        for _ in range(reps if "all moved" not in lab else 1):
            rr = echo(c, fn()); ev.append(rr[0][0] / max(1, rr[0][1])); od.append(rr[1][0] / max(1, rr[1][1]))
        say(f"      {lab:28s} even {100 * np.mean(ev):.2f} % (sd {100 * np.std(ev):.2f}), odd {100 * np.mean(od):.2f} % (sd {100 * np.std(od):.2f})")


def planted_words(words):
    out = []; lens = []
    for wd in words:
        flag = rng.integers(2)
        while True:
            if flag == 0:
                al = [rng.permutation(N) for _ in range(5)]; cw = [al[j % 5][p] for j, p in enumerate(wd)]
            else:
                cw = [rng.permutation(N)[p] for p in wd]
            for _ in range(200):
                if sum(cw) % 2 == flag: break
                cw[-1] = int(rng.integers(N))
            if sum(cw) % 2 == flag: break
        out += cw; lens.append(len(wd))
    return np.array(out), np.array(lens)


def planted_stream(words):
    s = [p for wd in words for p in wd]; out = []; i = 0
    while i < len(s):
        span = int(rng.integers(4, 9)) * 5; al = [rng.permutation(N) for _ in range(5)]
        for j in range(i, min(len(s), i + span)): out.append(al[(j - i) % 5][s[j]])
        i += span
    return np.array(out), np.array([len(w) for w in words])


def main():
    U = A.unread(); c = U["c"].astype(int); L = U["L"]
    say("equal runes five apart inside words, by the word's index-sum parity:")
    table("UNREAD", c, L)
    E = A.english("emerson")
    ws = []
    for s in E[:400]:
        for t in s:
            try: ws.append(plain_spell(t["w"]))
            except Exception: pass
    ws = [w for w in ws if w][:2896]
    for nm, fn in (("planted WORDS", planted_words), ("planted STREAM", planted_stream)):
        pc, pl = fn(ws); table(nm, pc, pl, reps=100)
    open(os.path.join(A.ROOT, "agp_breakshift.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()

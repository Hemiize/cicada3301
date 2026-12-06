"""Known-plaintext search by word lengths. The cipher keeps word breaks, so if an
unsolved section encrypts a known text, the sequence of word lengths (in runes)
matches that text. Slide every unsolved section over Emerson's Essays (First
Series, contains Self-Reliance) and over the solved Liber Primus text and count
equal word lengths in windows of 40 words. Random: about 7 of 40."""
import sys, os, re
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S
from words2 import word_spans2 as word_spans

W = 40


def rune_len(word, variant):
    if variant == 4:
        return len(word)
    w = word.upper().replace("V", "U").replace("K", "C").replace("Q", "CW").replace("Z", "S")
    if variant & 1:
        w = w.replace("ING", "NG")
    if variant & 2:
        w = w.replace("IO", "IA")
    try:
        return len(lp.word_key(w))
    except ValueError:
        return len(w)


def text_lengths(raw, variant):
    return np.array([rune_len(w, variant) for w in re.findall(r"[A-Za-z]+", raw)], dtype=np.int16)


def best_window(a, t):
    """max over offsets and window starts of equal lengths in W consecutive words."""
    best = (0, 0, 0)
    n = len(a)
    for o in range(-(n - W), len(t) - W):
        lo, hi = max(0, -o), min(n, len(t) - o)
        if hi - lo < W:
            continue
        eq = (a[lo:hi] == t[lo + o:hi + o]).astype(np.int32)
        cs = np.concatenate([[0], np.cumsum(eq)])
        w = cs[W:] - cs[:-W]
        i = int(w.argmax())
        if w[i] > best[0]:
            best = (int(w[i]), lo + i, lo + i + o)
    return best


if __name__ == "__main__":
    root = os.path.join(os.path.dirname(__file__), "..", "data")
    raw = open(os.path.join(root, "texts", "emerson_essays1.txt"), encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")]
    lpt = open(os.path.join(root, "lp_translation.txt"), encoding="utf-8", errors="ignore").read()
    texts = {"Emerson Essays I": raw, "solved LP text": lpt}
    secs = {k: np.array([b - a for a, b in word_spans(S[k])], dtype=np.int16) for k in range(7, 16) if len(lp.idx(S[k])) > 100}
    # control: take a stretch of Emerson, its lengths must be found
    tl = text_lengths(raw, 3)
    ctrl = tl[20000:20300].copy()
    print("control (Emerson words 20000-20300 against Emerson):", best_window(ctrl, text_lengths(raw, 0)))
    rng = np.random.default_rng(1)
    for name, txt in texts.items():
        for variant in (0, 3, 4):
            t = text_lengths(txt, variant)
            res = []
            for k, a in secs.items():
                res.append((best_window(a, t), k))
            sh = [best_window(rng.permutation(a), t)[0] for a in list(secs.values())[:3]]
            print(f"{name} ({len(t)} words, spelling variant {variant}): best equal lengths in {W} words per section:",
                  [(k, b[0]) for b, k in res], "| shuffled sections:", sh)
            sys.stdout.flush()

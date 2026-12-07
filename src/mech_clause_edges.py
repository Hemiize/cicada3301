"""Mechanism track: word before a full stop and word after it, per section, only clauses that really
end with '.' (not at section ends or number blocks).  English: the word before '.' is long (content
word), the word after it short (THE, IT, A ...).  Null: the same text with the words of every clause
shuffled (keeps all lengths)."""
import sys, os, random
sys.path.insert(0, os.path.dirname(__file__))
import lp, solved

RUNE = lp.RUNE_IDX
TR = set("/\n%")


def edges(text):
    """returns (lengths of words directly before '.', lengths of words directly after '.')"""
    words, seps = [], []      # words with the separator that follows each
    w = 0
    for ch in text:
        if ch in RUNE:
            w += 1
        elif ch in TR:
            continue
        else:
            if w:
                words.append(w); seps.append(ch); w = 0
            elif seps:
                seps[-1] = seps[-1] if seps[-1] == "." else ch
    before = [words[i] for i in range(len(words)) if seps[i] == "."]
    after = [words[i + 1] for i in range(len(words) - 1) if seps[i] == "."]
    return before, after, words


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(7)
    for label, ks in (("unsolved 7-15", (7, 8, 9, 11, 12, 13, 14, 15)), ("solved pages", (0, 1, 2, 3, 4, 5, 6, 16, 17))):
        B, A, W = [], [], []
        print(f"--- {label}")
        for k in ks:
            b, a, w = edges(solved.S[k])
            B += b; A += a; W += w
            if b:
                print(f"  section {k:2d}: {len(b):3d} stops, mean before {sum(b)/len(b):.2f}, after {sum(a)/max(1,len(a)):.2f}, all words {sum(w)/len(w):.2f}")
        mb, ma, mw = sum(B) / len(B), sum(A) / len(A), sum(W) / len(W)
        le2b = sum(1 for x in B if x <= 2) / len(B); le2a = sum(1 for x in A if x <= 2) / len(A)
        # null: random positions among all words
        sims = []
        for _ in range(4000):
            sb = [rng.choice(W) for _ in B]; sa = [rng.choice(W) for _ in A]
            sims.append((sum(sb) / len(sb) - sum(sa) / len(sa)))
        d = mb - ma
        p = sum(1 for s in sims if s >= d) / len(sims)
        sd = (sum(s * s for s in sims) / len(sims) - (sum(sims) / len(sims)) ** 2) ** 0.5
        print(f"  total: {len(B)} stops; before mean {mb:.2f} (<=2 runes {le2b:.1%}), after mean {ma:.2f} (<=2 {le2a:.1%}), "
              f"all {mw:.2f}; before-after = {d:+.2f}, random positions sd {sd:.2f} -> z {d/sd:+.1f}, p(one-sided) {p:.3f}")


if __name__ == "__main__":
    main()

"""agp step 4: crib table for the apostrophe words, the speech tags and D-J-U B-E-I.
For each: word numbers, runes, lengths, parity (0 = even index sum), two neighbours each side, hot segment
(agh_segment_exact2.txt), and English candidates allowed by the lengths (letter spelling).
Consistency check that is possible with the data: pairs of crib words that are both even-sum and 2-5 words apart
(the distance at which nearby even-sum words agree at the same place); none of the crib words qualifies -> listed."""
import sys, os, re
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import agp_corpus as A
import lp

OUT = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


def main():
    U = A.unread(); c = U["c"]; L = U["L"]; first = U["first"]; beta = U["beta"]; nw = U["nw"]; wsec = U["wsec"]; wcl = U["wcl"]
    def wd(k): return "-".join(lp.LAT[v] for v in c[first[k]:first[k] + L[k]])
    hot = []
    for line in open(os.path.join(A.ROOT, "agh_segment_exact2.txt"), encoding="utf-8"):
        m = re.match(r"\* text words (\d+)\.\.(\d+) \(section (\d+)\).*G = ([\d.]+)", line)
        if m: hot.append((int(m.group(1)), int(m.group(2)), float(m.group(4))))
    def hotof(k):
        for a, b, g in hot:
            if a <= k <= b: return f"hot {a}-{b} (G {g})"
        near = [(a, b) for a, b, g in hot if a - 5 <= k <= b + 5]
        return f"near hot {near[0][0]}-{near[0][1]}" if near else "-"
    marks = U["marks"]["marks"]
    items = []
    for m in marks:
        if m["kind"] == "apos":
            items.append(("apostrophe (one rune after it)", [m["word"]]))
    qs = [m for m in marks if m["kind"] == "quote"]
    for m in qs:
        k = m["word"]
        if m["role"] == "close" and k + 2 < nw and wcl[k + 2] != wcl[min(k + 3, nw - 1)] and wcl[k + 1] == wcl[k]:
            items.append(("tag after closing quote", [k + 1, k + 2]))
        if m["role"] == "open" and k >= 2 and wcl[k - 2] == wcl[k] and wcl[k - 3] != wcl[k - 2]:
            items.append(("tag before opening quote", [k - 2, k - 1]))
    items.append(("repeated pair, first", [1462, 1463])); items.append(("repeated pair, second", [2894, 2895]))
    CAND = {"apos3": "IT'S HE'S WE'D HE'D WHO'S (THAT'S, ONE'S in rune spelling TH/NG?)",
            "apos4": "MAN'S ONE'S GOD'S DON'T CAN'T WON'T LET'S THAT'S WHO'D",
            (2, 4): "HE SAID, WE SAID", (2, 8): "HE ANSWERED", (2, 3): "HE SAW?, WE SAY", (3, 5): "SHE ASKED, YOU ASKED",
            (5, 4): "<name> SAID, JESUS SAID", (3, 3): "THE END?, ..."}
    say("crib table (parity 0 = even index sum; neighbours with ~ = odd-sum):")
    for lab, ks in items:
        k0, k1 = ks[0], ks[-1]
        nb = " ".join(("~" if beta[k] else "") + wd(k) for k in range(max(0, k0 - 2), k0)) + " [" + " ".join(("~" if beta[k] else "") + wd(k) for k in ks) + "] " + \
             " ".join(("~" if beta[k] else "") + wd(k) for k in range(k1 + 1, min(nw, k1 + 3)))
        lens = tuple(int(L[k]) for k in ks)
        cand = CAND.get(lens, "") if len(ks) == 2 else CAND.get(f"apos{lens[0]}", "")
        say(f"  {lab:32s} words {ks} sec {wsec[k0]} lengths {lens} parity {tuple(int(beta[k]) for k in ks)} {hotof(k0)}")
        say(f"       {nb}")
        say(f"       English candidates by length: {cand}")
    allk = sorted(set(k for _, ks in items for k in ks))
    pairs = [(a, b) for a in allk for b in allk if 2 <= b - a <= 5 and beta[a] == 0 and beta[b] == 0]
    say(f"\ncrib words that are both even-sum and 2-5 words apart (needed for a same-place consistency check): {pairs if pairs else 'none'}")
    open(os.path.join(A.ROOT, "agp_cribs.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()

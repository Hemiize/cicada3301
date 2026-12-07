"""agp step 1: word lengths at the punctuation marks against English habits, with likelihood ratios
'real order' (English habit at the mark) vs 'shuffled' (word lengths drawn from the same sentence / section).
English reference: Mabinogion + Emerson + Blake (letter spelling; dialogue mostly from the Mabinogion), read LP pages.
  T  two-word speech tags between a closing quote and the stop
  Q  first and last word inside a quotation
  P  apostrophe words: letters after the apostrophe, word length
Calibration: the same LR computed for English tags/quotes against their own sentences."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from collections import Counter
import agp_corpus as A

rng = np.random.default_rng(11); OUT = []; CAP = 10


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


def cap(x):
    return min(x, CAP)


def main():
    E = {nm: A.english(nm) for nm in A.PATHS}
    allS = [s for nm in E for s in E[nm]]
    allL = Counter(cap(t["ll"]) for s in allS for t in s); tot = sum(allL.values())
    # --- T: English two-word tags: closing quote on word i, sentence ends after word i+2 (i+2 = last) ---
    tags = Counter(); words_after = Counter(); tag_examples = Counter()
    for s in allS:
        for i, t in enumerate(s):
            if t["qc"]:
                words_after[min(len(s) - 1 - i, 6)] += 1
                if len(s) - 1 - i == 2:
                    tags[(cap(s[i + 1]["ll"]), cap(s[i + 2]["ll"]))] += 1; tag_examples[s[i + 1]["w"] + " " + s[i + 2]["w"]] += 1
    nq = sum(words_after.values())
    say(f"English closing quotes inside a sentence: {nq}; words between the closing quote and the stop: " +
        ", ".join(f"{k}{'+' if k == 6 else ''}: {v / nq:.3f}" for k, v in sorted(words_after.items())))
    say("   commonest two-word tags: " + ", ".join(f"{k} {v}" for k, v in tag_examples.most_common(15)))
    ntag = sum(tags.values())
    # marginal-pair probability under English tag model (Laplace over 10x10)
    def p_tag(a, b):
        return (tags[(a, b)] + 0.5) / (ntag + 0.5 * CAP * CAP)
    U = A.unread(); L = U["L"]; first = U["first"]; beta = U["beta"]; sents = U["sents"]; wsec = U["wsec"]
    wsent = np.zeros(U["nw"], int)
    for i, s in enumerate(sents):
        for k in s: wsent[k] = i
    qs = [m for m in U["marks"]["marks"] if m["kind"] == "quote"]
    say("\nT: unread two-word tags after a closing quote, LR = P(lengths | English tag) / P(lengths | two random words of the same sentence):")
    unread_tags = []
    for m in qs:
        if m["role"] != "close": continue
        k = m["word"]; s = sents[wsent[k]]
        if s[-1] == k + 2:
            unread_tags.append((k + 1, k + 2))
    tot_llr = 0
    for a, b in unread_tags:
        la, lb = cap(int(L[a])), cap(int(L[b])); s = sents[wsent[a]]
        pool = Counter(cap(int(L[k])) for k in s); n = len(s)
        p0 = pool[la] / n * pool[lb] / n
        llr = np.log(p_tag(la, lb) / p0); tot_llr += llr
        say(f"   words {a},{b} lengths ({L[a]},{L[b]}) parity ({beta[a]},{beta[b]}): P_tag {p_tag(la, lb):.4f}, P_sentence {p0:.4f}, log LR {llr:+.2f}")
    # calibration: English tags vs their own sentence; and random word pairs of English sentences (the null)
    def eng_llr(real=True, nsamp=4000):
        vals = []
        cand = [(s, i) for s in allS for i, t in enumerate(s) if t["qc"] and len(s) - 1 - i == 2 and len(s) >= 4]
        for _ in range(nsamp):
            s, i = cand[rng.integers(len(cand))]
            pool = Counter(cap(t["ll"]) for t in s); n = len(s)
            if real:
                a, b = cap(s[i + 1]["ll"]), cap(s[i + 2]["ll"])
            else:
                a, b = cap(s[rng.integers(n)]["ll"]), cap(s[rng.integers(n)]["ll"])
            vals.append(np.log(p_tag(a, b) / (pool[a] / n * pool[b] / n)))
        return np.array(vals)
    er = eng_llr(True); en = eng_llr(False)
    k = len(unread_tags)
    sr = np.array([er[rng.integers(len(er), size=k)].sum() for _ in range(5000)])
    sn = np.array([en[rng.integers(len(en), size=k)].sum() for _ in range(5000)])
    say(f"   sum over the {k} unread tags: {tot_llr:+.2f};  English tags in place (sum of {k}): {sr.mean():+.2f} ± {sr.std():.2f};  "
        f"random words of the sentence: {sn.mean():+.2f} ± {sn.std():.2f}")
    say(f"   share of 'random' sums >= observed: {(sn >= tot_llr).mean():.3f}; share of 'real' sums <= observed: {(sr <= tot_llr).mean():.3f}"
        f"  (note: the training tags include the calibration tags; in-sample, power overstated)")
    # robustness: tag table made symmetric (HE SAID and SAID HE count alike), same calibration
    tsym = Counter()
    for (a, b), v in tags.items():
        tsym[(a, b)] += v; tsym[(b, a)] += v
    nts = sum(tsym.values())
    def p_sym(a, b): return (tsym[(a, b)] + 0.5) / (nts + 0.5 * CAP * CAP)
    tot2 = 0
    for a, b in unread_tags:
        la, lb = cap(int(L[a])), cap(int(L[b])); s = sents[wsent[a]]
        pool = Counter(cap(int(L[k])) for k in s); n = len(s); tot2 += np.log(p_sym(la, lb) / (pool[la] / n * pool[lb] / n))
    cand = [(s, i) for s in allS for i, t in enumerate(s) if t["qc"] and len(s) - 1 - i == 2 and len(s) >= 4]
    def one(real):
        s, i = cand[rng.integers(len(cand))]; pool = Counter(cap(t["ll"]) for t in s); n = len(s)
        a, b = (cap(s[i + 1]["ll"]), cap(s[i + 2]["ll"])) if real else (cap(s[rng.integers(n)]["ll"]), cap(s[rng.integers(n)]["ll"]))
        return np.log(p_sym(a, b) / (pool[a] / n * pool[b] / n))
    sr2 = np.array([sum(one(True) for _ in range(k)) for _ in range(3000)]); sn2 = np.array([sum(one(False) for _ in range(k)) for _ in range(3000)])
    say(f"   symmetric tag model: unread {tot2:+.2f}; English tags {sr2.mean():+.2f} ± {sr2.std():.2f} (share <= observed {(sr2 <= tot2).mean():.3f}); "
        f"random words {sn2.mean():+.2f} ± {sn2.std():.2f} (share >= observed {(sn2 >= tot2).mean():.3f})")
    # --- pre-quote tag: two words between a stop and an opening quote ---
    pre = Counter()
    for s in allS:
        for i, t in enumerate(s):
            if t["qo"] and i == 2:
                pre[(cap(s[0]["ll"]), cap(s[1]["ll"]))] += 1
    say(f"   English: two words between a stop and an opening quote: {sum(pre.values())} cases; commonest length pairs " +
        ", ".join(f"{k}:{v}" for k, v in pre.most_common(6)))
    # --- Q: first / last word inside quotes ---
    qf = Counter(); ql = Counter()
    for s in allS:
        for i, t in enumerate(s):
            if t["qo"]: qf[cap(t["ll"])] += 1
            if t["qc"]: ql[cap(t["ll"])] += 1
    nf = sum(qf.values()); nl = sum(ql.values())
    say("\nQ: English first word inside a quote, shares by length 1..10: " + " ".join(f"{qf[x] / nf:.3f}" for x in range(1, CAP + 1)))
    say("   English last word inside a quote:                         " + " ".join(f"{ql[x] / nl:.3f}" for x in range(1, CAP + 1)))
    say("   English all words:                                        " + " ".join(f"{allL[x] / tot:.3f}" for x in range(1, CAP + 1)))
    uL = Counter(cap(int(x)) for x in L); nU = len(L)
    llr_f = 0; llr_l = 0
    opens = [m["word"] for m in qs if m["role"] == "open"]; closes = [m["word"] for m in qs if m["role"] == "close"]
    for k in opens:
        x = cap(int(L[k])); r = (qf[x] / nf) / (allL[x] / tot); llr_f += np.log(r)
    for k in closes:
        x = cap(int(L[k])); r = (ql[x] / nl) / (allL[x] / tot); llr_l += np.log(r)
    say(f"   unread first words in quotes: lengths {[int(L[k]) for k in opens]}, log LR (English habit / overall) {llr_f:+.2f}")
    say(f"   unread last words in quotes:  lengths {[int(L[k]) for k in closes]}, log LR {llr_l:+.2f}")
    # calibration: English first words of 7 random quotes
    fl = [np.log((qf[cap(t['ll'])] / nf) / (allL[cap(t['ll'])] / tot)) for s in allS for t in s if t["qo"]]
    ll_ = [np.log((ql[cap(t['ll'])] / nl) / (allL[cap(t['ll'])] / tot)) for s in allS for t in s if t["qc"]]
    rnd = [np.log((qf[cap(t['ll'])] / nf) / (allL[cap(t['ll'])] / tot)) for s in allS[:3000] for t in s]
    rndl = [np.log((ql[cap(t['ll'])] / nl) / (allL[cap(t['ll'])] / tot)) for s in allS[:3000] for t in s]
    def ssum(v, k): v = np.array(v); return np.array([v[rng.integers(len(v), size=k)].sum() for _ in range(5000)])
    a, b = ssum(fl, len(opens)), ssum(rnd, len(opens)); say(f"   calibration first word ({len(opens)} quotes): English real {a.mean():+.2f} ± {a.std():.2f}, random words {b.mean():+.2f} ± {b.std():.2f}")
    a, b = ssum(ll_, len(closes)), ssum(rndl, len(closes)); say(f"   calibration last word  ({len(closes)} quotes): English real {a.mean():+.2f} ± {a.std():.2f}, random words {b.mean():+.2f} ± {b.std():.2f}")
    # --- P: apostrophes ---
    ap = Counter(); apL = Counter()
    for s in allS:
        for t in s:
            if t["apos"]:
                ap[t["apos"]] += 1
                if t["apos"] == 1: apL[t["ll"]] += 1
    na = sum(ap.values())
    say(f"\nP: English apostrophes inside words: {na}; letters after the apostrophe: " + ", ".join(f"{k}: {v / na:.3f}" for k, v in sorted(ap.items())))
    say("   lengths of English words with one letter after the apostrophe: " + ", ".join(f"{k}: {v}" for k, v in sorted(apL.items())))
    aps = [m for m in U["marks"]["marks"] if m["kind"] == "apos"]
    p1 = ap[1] / na
    pr = 1.0
    for m in aps:
        n = int(L[m["word"]]); pr *= 1.0 / (n - 1)
    say(f"   unread: {len(aps)} apostrophes, all one rune before the word end (word lengths {[int(L[m['word']]) for m in aps]}); "
        f"P under English habit {p1 ** len(aps):.3f}; P if the mark sat at a random inner gap of the word {pr:.4f}; LR {p1 ** len(aps) / pr:.0f}")
    say("   English apostrophe words of 3-4 letters with one letter after it: " + ", ".join(
        f"{w} {v}" for w, v in Counter(t['w'] for s in allS for t in s if t['apos'] == 1 and t['ll'] in (3, 4)).most_common(25)))
    # read pages: sentence-final one-letter words etc.
    say("\nsentence ends (letters): share of sentences whose last word has 1 / 2 letters")
    for nm in E:
        last = [s[-1]["ll"] for s in E[nm] if len(s) >= 2]
        say(f"   {nm:11s} 1: {np.mean(np.array(last) == 1):.4f}  2: {np.mean(np.array(last) == 2):.4f}  (n {len(last)})")
    R = A.read_pages(); last = [s[-1]["rl"] for s in R if len(s) >= 2]
    say(f"   read pages  1: {np.mean(np.array(last) == 1):.4f}  2: {np.mean(np.array(last) == 2):.4f}  (n {len(last)}, runes)")
    lastU = np.array([int(L[s[-1]]) for s in sents if len(s) >= 2])
    say(f"   unread      1: {np.mean(lastU == 1):.4f}  2: {np.mean(lastU == 2):.4f}  (n {len(lastU)}); all words 1: {np.mean(L == 1):.4f} 2: {np.mean(L == 2):.4f}")
    # Poisson LR for six one-rune sentence ends
    pe = np.mean([np.mean(np.array([s[-1]['ll'] for s in E[nm] if len(s) >= 2]) == 1) for nm in E])
    n1 = int((lastU == 1).sum()); nn = len(lastU)
    from math import lgamma, log
    def lbin(k, n, p): return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + k * log(p) + (n - k) * log(1 - p)
    say(f"   {n1} of {nn} unread sentences end in a one-rune word: log LR English-habit ({pe:.4f}) vs shuffled ({np.mean(L == 1):.4f}) = {lbin(n1, nn, pe) - lbin(n1, nn, np.mean(L == 1)):+.2f}")
    open(os.path.join(A.ROOT, "agp_marks.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()

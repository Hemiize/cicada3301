"""Outside claim (pasted by the owner): in English and on the read pages the last word of a clause is
long (content word) and the first is short; on the unread pages it is not.  Recount on our
index.  Clauses = runs of words between full stops.  Mean rune length of the word at each place
from the start (1..4) and from the end (-4..-1), share of words of 1-2 runes there, z against
the same clauses with their words in shuffled order (2,000 shuffles inside each clause)."""
import sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, cumsum_key as CK, agp_corpus as AC
rng = np.random.default_rng(4)
U = AC.unread(); un = [[int(U["L"][k]) for k in s] for s in U["sents"]]
rd = [[t["rl"] for t in s] for s in AC.read_pages()]
sets = [("read pages", rd), ("unread pages", un)]
for nm in ("emerson", "mabinogion", "blake"):
    try: sets.append((nm, [[t["rl"] for t in s] for s in AC.english(nm)]))
    except Exception as e: print("no corpus", nm, type(e).__name__, str(e)[:80])
PL = [0, 1, 2, 3, -4, -3, -2, -1]


def prof(S):
    S = [s for s in S if len(s) >= 5]
    return np.array([[s[p] for p in PL] for s in S]), S


for nm, S in sets:
    S = S[:4000]; M, S5 = prof(S); allw = np.concatenate(S5); real = M.mean(0); short = (M <= 2).mean(0); nul = []; nsh = []
    for _ in range(2000 if len(S5) < 500 else 300):
        P = np.array([[x[p] for p in PL] for x in (rng.permutation(s) for s in S5)]); nul.append(P.mean(0)); nsh.append((P <= 2).mean(0))
    nul = np.array(nul); nsh = np.array(nsh)
    print(f"{nm}: {len(S5)} clauses of five or more words, mean word length {allw.mean():.2f}, words of 1-2 runes {100 * (allw <= 2).mean():.1f} %")
    print("   place:        " + "  ".join(f"{p + 1 if p >= 0 else p:>6d}" for p in PL))
    print("   mean length:  " + "  ".join(f"{v:6.2f}" for v in real))
    print("   z:            " + "  ".join(f"{(real[k] - nul[:, k].mean()) / nul[:, k].std():+6.2f}" for k in range(8)))
    print("   1-2 runes, %: " + "  ".join(f"{100 * v:6.1f}" for v in short))
    print("   z:            " + "  ".join(f"{(short[k] - nsh[:, k].mean()) / nsh[:, k].std():+6.2f}" for k in range(8)))
# unread by section
sec = U["wsec"]; print("unread, last word against the clause mean, by section:")
for s in np.unique(sec):
    S5 = [x for x in U["sents"] if len(x) >= 5 and sec[x[0]] == s]
    if S5: print(f"   section {s}: {len(S5)} clauses, last word {np.mean([U['L'][x[-1]] for x in S5]):.2f}, all words {np.mean([U['L'][k] for x in S5 for k in x]):.2f}, first word {np.mean([U['L'][x[0]] for x in S5]):.2f}")

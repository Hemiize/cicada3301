"""Opening clauses of every section in transliteration (word breaks |, clause ends .)."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp
from solved import S
for k in range(18):
    out = []; n = 0
    for ch in S[k]:
        if ch in lp.RUNE_IDX: out.append(lp.LAT[lp.RUNE_IDX[ch]] + " ")
        elif ch == "-": out.append("| ")
        elif ch == ".": out.append(". "); n += 1
        if n >= 2 or len(out) > 80: break
    print(k, "".join(out)[:240])

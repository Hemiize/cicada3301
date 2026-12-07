import sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, cumsum_key as CK, agx_lib
import recurrence_filter as R
rng = np.random.default_rng(3)
Ly = CK.layout(); c = Ly["c"].astype(int); sec = Ly["sec"]
A = (2, 13)
def t(x, a=A):
    return (x[2:] - a[0] * x[1:-1] - a[1] * x[:-2]) % 29
c13 = c[sec == 13]; m = len(c13)
eng_all = np.concatenate(agx_lib.english_tokens())
qe = np.bincount(t(eng_all), minlength=29) / (len(eng_all) - 2)
print("English profile of p[i]-2p[i-1]-13p[i-2]: chi per 1,522 values", round(float(1522 * ((qe - 1/29) ** 2 * 29).sum()), 1))
def match(x):
    """largest correlation of the count profile with the English profile over 29 shifts and both signs"""
    cnt = np.bincount(x, minlength=29).astype(float)
    best = (-9, None)
    for sg in (1, -1):
        for d in range(29):
            prof = qe[(sg * (np.arange(29) - d)) % 29]
            r = np.corrcoef(cnt, prof)[0, 1]
            if r > best[0]: best = (float(r), (sg, d))
    return best
print("section 13:", match(t(c13)))
h = (m - 2) // 2; x = t(c13)
print("  first half:", match(x[:h]), " second half:", match(x[h:]))
nl = np.array([match(t(R.null_text(m)))[0] for _ in range(1000)])
print("random texts, largest correlation over 58 settings:", nl.mean().round(3), nl.std().round(3), "max", nl.max().round(3), "share >= real", (nl >= match(x)[0]).mean())
for k in range(4):
    s = int(rng.integers(0, len(eng_all) - m)); ct = R.planted(eng_all[s:s + m], A)
    print("control (English under key 2,13 with skips):", match(t(ct)), "chi", round(float(R.chi(np.bincount(t(ct), minlength=29))), 1))
# every other coefficient set: does any profile-match beat this?  (profile test for all 841 sets, section 13)
res = []
for a in range(29):
    for b in range(29):
        qa = np.bincount(t(eng_all, (a, b)), minlength=29) / (len(eng_all) - 2)
        cnt = np.bincount(t(c13, (a, b)), minlength=29).astype(float)
        bb = max(np.corrcoef(cnt, qa[(sg * (np.arange(29) - d)) % 29])[0, 1] for sg in (1, -1) for d in range(29))
        res.append((bb, a, b))
res.sort(reverse=True)
print("profile match over all 841 sets, top:", [(round(float(r), 3), a, b) for r, a, b in res[:6]])
print("rank of (2,13):", [i for i, (r, a, b) in enumerate(res) if (a, b) == A][0] + 1)
# more nulls for the chi-square maximum
nl2 = np.array([R.scan(R.null_text(m), 2, 1)[0][0][0] for _ in range(1500)])
print("chi-square maximum over 841 sets, 1,500 random texts:", nl2.mean().round(1), nl2.std().round(1), "share >= 71.6:", (nl2 >= 71.6).mean())

"""Which cipher families reproduce the unsolved-LP fingerprint?
Encrypt a large English corpus (Python stdlib docstrings + the solved LP text,
converted to runes) with many candidate families and compare statistics."""
import sys, os, re, ast, random, glob
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import lp
from solved import S

N = 29
random.seed(3301)


def english_corpus(limit=60000):
    text = []
    libdir = os.path.dirname(os.__file__)
    for f in sorted(glob.glob(os.path.join(libdir, "*.py")))[:400]:
        try:
            tree = ast.parse(open(f, encoding="utf-8").read())
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module)):
                d = ast.get_docstring(node)
                if d:
                    text.append(d)
        if sum(map(len, text)) > limit * 2:
            break
    raw = " ".join(text).upper()
    raw = raw.replace("V", "U").replace("K", "C").replace("Q", "CW").replace("Z", "S")
    words = re.findall(r"[A-Z]+", raw)
    out = []
    for w in words:
        try:
            out += lp.word_key(w)
        except ValueError:
            pass
    return out[:limit]


def stats(c):
    n = len(c)
    d1 = [(c[i] - c[i - 1]) % N for i in range(1, n)]
    return dict(ioc=lp.ioc(c), dbl=d1.count(0) / len(d1), d1ioc=lp.ioc(d1),
                lag2=sum(c[i] == c[i - 2] for i in range(2, n)) / (n - 2),
                lag3=sum(c[i] == c[i - 3] for i in range(3, n)) / (n - 3))


PR = lp.primes(70000)
P = lp.PRIME


def families(p):
    n = len(p)
    rnd = [random.randrange(N) for _ in range(n)]
    F = {}
    F["random OTP"] = [(a + k) % N for a, k in zip(p, rnd)]
    F["totient prime stream (An End)"] = [(a + PR[i] - 1) % N for i, a in enumerate(p)]
    F["pt autokey c=p+p[-1]"] = [p[0]] + [(p[i] + p[i - 1]) % N for i in range(1, n)]
    F["pt autokey c=p-p[-1]"] = [p[0]] + [(p[i] - p[i - 1]) % N for i in range(1, n)]
    F["pt autokey prime c=p+P[p[-1]]"] = [p[0]] + [(p[i] + P[p[i - 1]]) % N for i in range(1, n)]
    F["pt autokey keyword len 8"] = [(p[i] + (p[i - 8] if i >= 8 else 5)) % N for i in range(n)]
    c = [];
    prev = 0
    for a in p:
        prev = (a + prev) % N; c.append(prev)
    F["ct autokey c=p+c[-1]"] = c
    c = []; prev = 0
    for i, a in enumerate(p):
        prev = (a + rnd[i] + prev) % N; c.append(prev)
    F["ct autokey + OTP"] = c
    # OTP with 'no repeat' rule: if c==c[-1], take the next key value
    c, j = [], 0
    for a in p:
        while True:
            x = (a + rnd[j % n]) % N; j += 1
            if not c or x != c[-1]:
                break
        c.append(x)
    F["OTP + reject doubles (100%)"] = c
    # rule applied with 80% probability
    c, j = [], 0
    for a in p:
        x = (a + rnd[j % n]) % N; j += 1
        if c and x == c[-1] and random.random() < 0.81:
            x = (a + rnd[j % n]) % N; j += 1
        c.append(x)
    F["OTP + reject doubles (81%)"] = c
    # running key = English text (book cipher)
    q = p[len(p) // 2:] + p[:len(p) // 2]
    F["running key English"] = [(a + b) % N for a, b in zip(p, q)]
    F["running key English, beaufort"] = [(b - a) % N for a, b in zip(p, q)]
    # double running key = two English texts
    q2 = p[len(p) // 3:] + p[:len(p) // 3]
    F["two English running keys"] = [(a + b + d) % N for a, b, d in zip(p, q, q2)]
    # key = previous plaintext letter's position-dependent prime
    F["running key English + totient"] = [(a + b + PR[i] - 1) % N for i, (a, b) in enumerate(zip(p, q))]
    # autokey where key = c[-1] + p[-1] (Progressive)
    c = [p[0]]
    for i in range(1, n):
        c.append((p[i] + c[-1] + p[i - 1]) % N)
    F["ct+pt autokey c=p+c[-1]+p[-1]"] = c
    # plaintext with doubled letters removed before encryption? apply to OTP
    pp = [p[0]] + [p[i] for i in range(1, n) if p[i] != p[i - 1]]
    F["OTP on de-doubled plaintext"] = [(a + k) % N for a, k in zip(pp, rnd)]
    # Vigenere then transposition (columnar) - does not change doubles much
    return F


if __name__ == "__main__":
    U = []
    for k in range(7, 16):
        U += lp.idx(S[k])
    target = stats(U)
    p = english_corpus()
    print(f"English corpus {len(p)} runes, plaintext stats:",
          {k: round(v, 4) for k, v in stats(p).items()})
    print("TARGET unsolved LP:           ", {k: round(v, 4) for k, v in target.items()}, "\n")
    rows = []
    for name, c in families(p).items():
        s = stats(c)
        dist = abs(s["ioc"] - target["ioc"]) * 3 + abs(s["dbl"] - target["dbl"]) * 30 + abs(s["d1ioc"] - target["d1ioc"]) * 3 \
            + abs(s["lag2"] - target["lag2"]) * 30
        rows.append((dist, name, s))
    for dist, name, s in sorted(rows):
        print(f"{dist:6.3f}  {name:34s} " + " ".join(f"{k}={v:.4f}" for k, v in s.items()))


def prose_corpus(spelling="runes", part="train"):
    """Emerson's Essays as rune indices.  spelling 'runes': LP rune spelling (TH, NG, EA ... as one rune);
    'letters': letter by letter (no digraph runes).  part 'train': first 90 %, 'test': last 10 %."""
    path = os.path.join(os.path.dirname(__file__), "..", "data", "texts", "emerson_essays1.txt")
    raw = open(path, encoding="utf-8", errors="ignore").read()
    raw = raw[raw.find("*** START"):raw.find("*** END")].upper()
    raw = raw.replace("V", "U").replace("K", "C").replace("QU", "CW").replace("Q", "C").replace("Z", "S")
    words = re.findall(r"[A-Z]+", raw)[30:]
    cut = int(len(words) * 0.9)
    words = words[:cut] if part == "train" else words[cut:]
    single = {ch: lp.word_key(ch)[0] for ch in "FUORCGWHNIJPXSTBEMLDAY"}
    out = []
    for w in words:
        if spelling == "letters":
            try:
                out += [single[ch] for ch in w]
            except KeyError:
                pass
        else:
            try:
                out += lp.word_key(w)
            except ValueError:
                pass
    return out

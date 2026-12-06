"""Liber Primus core: Gematria Primus, transcription parsing, cipher primitives."""
import os, re, math

# Gematria Primus: (rune, latin, prime) in index order 0..28
GP = [
    ("ᚠ", "F", 2), ("ᚢ", "U", 3), ("ᚦ", "TH", 5), ("ᚩ", "O", 7), ("ᚱ", "R", 11),
    ("ᚳ", "C", 13), ("ᚷ", "G", 17), ("ᚹ", "W", 19), ("ᚻ", "H", 23), ("ᚾ", "N", 29),
    ("ᛁ", "I", 31), ("ᛄ", "J", 37), ("ᛇ", "EO", 41), ("ᛈ", "P", 43), ("ᛉ", "X", 47),
    ("ᛋ", "S", 53), ("ᛏ", "T", 59), ("ᛒ", "B", 61), ("ᛖ", "E", 67), ("ᛗ", "M", 71),
    ("ᛚ", "L", 73), ("ᛝ", "NG", 79), ("ᛟ", "OE", 83), ("ᛞ", "D", 89), ("ᚪ", "A", 97),
    ("ᚫ", "AE", 101), ("ᚣ", "Y", 103), ("ᛡ", "IA", 107), ("ᛠ", "EA", 109),
]
N = 29
RUNE_IDX = {r: i for i, (r, _, _) in enumerate(GP)}
LAT = [l for _, l, _ in GP]
PRIME = [p for _, _, p in GP]

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "lp_master.txt")


def load_raw():
    txt = open(DATA, encoding="utf-8").read()
    # drop the delimiter legend at the top
    start = min(i for i, ch in enumerate(txt) if ch in RUNE_IDX)
    return txt[start:]


def sections(raw=None):
    """Split on segment marker '$'. Returns list of raw section strings."""
    raw = raw or load_raw()
    return [s for s in raw.split("$")]


def pages(raw=None):
    raw = raw or load_raw()
    return raw.split("%")


def idx(text):
    """Rune indices only (drops punctuation)."""
    return [RUNE_IDX[c] for c in text if c in RUNE_IDX]


def to_latin(indices):
    return "".join(LAT[i] for i in indices)


def render(text, plain_indices):
    """Put decrypted indices back into the original layout (words, clauses)."""
    it = iter(plain_indices)
    out = []
    for c in text:
        if c in RUNE_IDX:
            out.append(LAT[next(it)])
        elif c == "-":
            out.append(" ")
        elif c == ".":
            out.append(". ")
        elif c in "/\n":
            continue
        elif c in "&$%§":
            out.append(" | ")
        elif c.isdigit():
            out.append(c)
    return re.sub(r" +", " ", "".join(out)).strip()


# ---------- cipher primitives (decryption direction) ----------

def atbash(c):
    return [(N - 1 - x) % N for x in c]


def shift(c, k):
    return [(x - k) % N for x in c]


def vigenere(c, key, skip_f=None, sign=-1):
    """Running key decryption: p = c + sign*k. Positions in skip_f pass through
    unchanged and do not consume key (Cicada's 'clear text F is not encrypted')."""
    skip_f = set(skip_f or ())
    out, j = [], 0
    for i, x in enumerate(c):
        if i in skip_f:
            out.append(x)
            continue
        out.append((x + sign * key[j % len(key)]) % N)
        j += 1
    return out


def primes(n):
    ps, k = [], 2
    while len(ps) < n:
        if all(k % p for p in ps if p * p <= k):
            ps.append(k)
        k += 1
    return ps


def totient_prime_stream(c, skip_f=None):
    ps = primes(len(c) + 10)
    key = [(p - 1) for p in ps]
    return vigenere(c, key, skip_f)


def word_key(word):
    """Latin key word -> GP indices (greedy digraphs)."""
    word = word.upper()
    out, i = [], 0
    while i < len(word):
        for L in (2, 1):
            if word[i:i + L] in LAT:
                out.append(LAT.index(word[i:i + L])); i += L; break
        else:
            raise ValueError(word[i:])
    return out


# ---------- statistics ----------

def ioc(c):
    n = len(c)
    if n < 2:
        return 0
    from collections import Counter
    cnt = Counter(c)
    return sum(v * (v - 1) for v in cnt.values()) / (n * (n - 1)) * N


def doubled_ratio(c):
    """Fraction of adjacent equal runes (English plaintext ~ 1/29 baseline ~0.034+)."""
    return sum(1 for a, b in zip(c, c[1:]) if a == b) / max(1, len(c) - 1)

"""agp step 1: punctuation of the second transcription (downloads/lp_page_texts) mapped onto CK.layout().
Parses runes, word separators, stops, quotation marks, apostrophes, the colon-like mark and numerals; checks that
the rune stream and the word breaks agree with CK.layout(); writes agp_punct.txt and agp_punct.json
(mark positions as global word numbers, used by the other agp_ scripts)."""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import lp, cumsum_key as CK

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ['p0-2', 'p3-7', 'p8-14', 'p15-22', 'p23-26', 'p27-32', 'p33-39', 'p40-53', 'p54-55']
OUT = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.append(s)


def parse():
    runes = []; events = []   # events: (kind, rune index where it stands = number of runes before it, file, line)
    for f in FILES:
        t = open(os.path.join(ROOT, 'downloads', 'lp_page_texts', f + '.txt'), encoding='utf-8').read()
        line = 0
        for ch in t:
            if ch in lp.RUNE_IDX:
                runes.append(lp.RUNE_IDX[ch])
            elif ch == '\n':
                line += 1; events.append(('nl', len(runes), f, line))
            elif ch == '•':
                events.append(('sep', len(runes), f, line))
            elif ch == '⁘':
                events.append(('stop', len(runes), f, line))
            elif ch == '⁚':
                events.append(('colon', len(runes), f, line))
            elif ch == '⁜':
                events.append(('seg', len(runes), f, line))
            elif ch == '"':
                events.append(('quote', len(runes), f, line))
            elif ch == "'":
                events.append(('apos', len(runes), f, line))
            elif ch.isdigit():
                events.append(('digit', len(runes), f, line))
            elif ch in ' \t':
                events.append(('space', len(runes), f, line))
            else:
                events.append(('other', len(runes), f, line))
    return np.array(runes), events


def main():
    Ly = CK.layout(); c = Ly['c']; w = Ly['w']; sec = Ly['sec']; cl = Ly['cl']; ln = Ly['ln']
    wi = w - w[0]; L = np.bincount(wi); first = np.r_[0, np.cumsum(L)[:-1]]; nw = len(L)
    ws = np.add.reduceat(c, first); beta = ws % 2
    r, ev = parse()
    say(f"transcription runes {len(r)}, layout runes {len(c)}; identical sequence: {len(r) == len(c) and bool((r == c).all())}")
    if len(r) != len(c) or not (r == c).all():
        k = int(np.argmax(r[:min(len(r), len(c))] != c[:min(len(r), len(c))])); say('first mismatch at', k)
    # word starts in layout: positions first[k]; breaks = set of first[1:]
    lay_breaks = set(int(x) for x in first[1:])
    tr_breaks = set(p for kind, p, f, l in ev if kind in ('sep', 'stop', 'colon', 'seg', 'digit', 'space') and 0 < p < len(r))
    say(f"word breaks: layout {len(lay_breaks)}, transcription {len(tr_breaks)}, common {len(lay_breaks & tr_breaks)}; "
        f"only layout {sorted(lay_breaks - tr_breaks)[:20]}, only transcription {sorted(tr_breaks - lay_breaks)[:20]}")
    stops_tr = sorted(set(p for kind, p, f, l in ev if kind == 'stop'))
    # layout stops: cl changes inside a section
    lay_stop = sorted(int(i) for i in np.flatnonzero((cl[1:] != cl[:-1]) & (sec[1:] == sec[:-1])) + 1)
    say(f"stops: transcription {len(stops_tr)}, layout sentence changes inside sections {len(lay_stop)}, common {len(set(stops_tr) & set(lay_stop))}")
    say(f"   stops only in transcription (rune idx): {sorted(set(stops_tr) - set(lay_stop))}")
    say(f"   sentence changes only in layout: {sorted(set(lay_stop) - set(stops_tr))}")
    sec_start = {s: int(np.flatnonzero(sec == s)[0]) for s in range(7, 16)}

    def wordof(p):   # word that starts at or contains rune p
        return int(wi[min(p, len(c) - 1)])

    def wd(k):
        return "-".join(lp.LAT[v] for v in c[first[k]:first[k] + L[k]])
    marks = []
    for kind, p, f, l in ev:
        if kind in ('quote', 'apos', 'colon', 'digit'):
            marks.append((kind, p, f, l))
    # collapse digit runs
    out = []; last = None
    for m in marks:
        if m[0] == 'digit' and last is not None and last[0] == 'digit' and last[1] == m[1] and last[2] == m[2]:
            continue
        out.append(m); last = m
    stopset = set(stops_tr); brk = lay_breaks
    say("\nmarks (kind, file, global rune, section, section rune, word number, role):")
    js = []
    # quotes: decide opening/closing by alternation within the whole text
    qn = 0
    for kind, p, f, l in out:
        s = int(sec[min(p, len(c) - 1)]); sr = p - sec_start[s]
        if kind == 'quote':
            role = 'open' if qn % 2 == 0 else 'close'; qn += 1
            k = wordof(p) if role == 'open' else wordof(p - 1)
            onbreak = (p in brk) or p == len(c)
            ctx_before = p in stopset
            after = None
            if role == 'close':
                # words after the closing quote until the next stop
                n = 0; q = first[k] + L[k]; kk = k + 1
                while kk < nw and not any(first[kk] <= x < first[kk] + L[kk] + 1 for x in []) and not (first[kk] in stopset) and n < 30:
                    n += 1; kk += 1
                after = n
            say(f"  quote {role:5s} {f:7s} rune {p:5d} sec {s} r {sr:5d} word {k:4d} ({wd(k)}, len {L[k]}, parity {beta[k]}), "
                f"on break {onbreak}, stop right before {ctx_before}" + (f", words to the next stop {after}" if role == 'close' else ''))
            js.append(dict(kind='quote', role=role, rune=p, sec=s, secrune=sr, word=k))
        elif kind == 'apos':
            k = wordof(p - 1); pos_in = p - first[k]
            say(f"  apostrophe     {f:7s} rune {p:5d} sec {s} r {sr:5d} word {k:4d} ({wd(k)}), after place {pos_in} of {L[k]}, parity {beta[k]}")
            js.append(dict(kind='apos', rune=p, sec=s, secrune=sr, word=k, place=int(pos_in)))
        elif kind == 'colon':
            k = wordof(p - 1)
            say(f"  colon-mark     {f:7s} rune {p:5d} sec {s} r {sr:5d} after word {k:4d} ({wd(k)}), next word {wd(k + 1) if k + 1 < nw else '-'}")
            js.append(dict(kind='colon', rune=p, sec=s, secrune=sr, word=k))
        else:
            k = wordof(p)
            say(f"  numeral        {f:7s} rune {p:5d} sec {s} r {sr:5d} before word {k}")
            js.append(dict(kind='digit', rune=p, sec=s, secrune=sr, word=k))
    # sentence end word list from the layout (last word of each clause, first word)
    wcl = cl[first]
    js_all = dict(marks=js, stops_runes=stops_tr)
    json.dump(js_all, open(os.path.join(ROOT, 'agp_punct.json'), 'w'), indent=1)
    # detailed quote spans
    say("\nquote spans with all words (~ = odd-sum word), the stop structure after them:")
    qs = [m for m in js if m['kind'] == 'quote']
    for a, b in zip(qs[0::2], qs[1::2]):
        k0, k1 = a['word'], b['word']
        inside = " ".join(("~" if beta[k] else "") + wd(k) for k in range(k0, k1 + 1))
        # following words up to next stop
        fol = []; kk = k1 + 1
        while kk < nw and len(fol) < 6:
            fol.append(("~" if beta[kk] else "") + wd(kk))
            if (first[kk] + L[kk]) in stopset or wcl[kk] != wcl[min(kk + 1, nw - 1)]:
                fol.append('.'); break
            kk += 1
        pre = []; kk = k0 - 1
        while kk >= 0 and len(pre) < 4:
            if first[kk + 1] in stopset or wcl[kk] != wcl[kk + 1]:
                pre.insert(0, '.'); break
            pre.insert(0, ("~" if beta[kk] else "") + wd(kk)); kk -= 1
        say(f"  sec {a['sec']} words {k0}-{k1} ({k1 - k0 + 1} words, lengths {[int(L[k]) for k in range(k0, k1 + 1)]})")
        say(f"     before: {' '.join(pre)} | \" {inside} \" | after: {' '.join(fol)}")
    open(os.path.join(ROOT, 'agp_punct.txt'), 'w', encoding='utf-8').write("\n".join(OUT) + "\n")


if __name__ == '__main__':
    main()

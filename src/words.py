"""Word list in Gematria-Primus spelling (V->U, K->C, Q->CW) for scoring."""
import re, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import lp

COMMON = """
a about above after again against all also am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him himself his
how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our ours ourselves out
over own same she should so some such than that the their theirs them themselves then there these they this those through to too
under until up very was we were what when where which while who whom why will with you your yours yourself yourselves
one two three four five six seven eight nine ten first last end begin beginning way truth true life live death die dead world
man men mind self god divine divinity know knowledge learn learned seek find found search within without inside outside
pilgrim journey great welcome master student lesson koan voice circumference instar emerge shed surface tunnel parable wisdom
primes prime sacred totient function encrypted book page words numbers message warning believe nothing test experience
deep web exists hashes hash duty every out instruction command law unto each intelligence holy lives question discover follow
impose others consume consumption preserve preservation adherence dogma reason belong right wrong death behaviours deception
we us our must shed own never become attached amass wealth destroy prepared program reality loss enough strong weak lose gain
again worth explained said asked told replied answered went came heard saw thought looked felt took gave made make makes
say says see sees go goes take takes give gives come comes think thinks feel feels look looks back still even through
something nothing everything someone noone anyone people person thing things time times day days night light dark darkness
eye eyes hand hands heart soul spirit body flesh blood word name names path paths door doors gate key keys secret secrets
hidden hide shadow shadows mirror mirrors void form forms within mobius analog carnal obscura cabal aethereal buffers
silence silent speak spoke speaking listen hear sound sounds understand understanding see seeing seen known unknown
""".split()


def norm(w):
    w = w.upper().replace("V", "U").replace("K", "C").replace("Q", "CW").replace("Z", "S")
    return w


def corpus_words():
    S = lp.sections()
    words = set()
    for k in (2, 4, 6, 17):
        for w in re.split(r"[-./\n&$%§]+", S[k]):
            ids = lp.idx(w)
            if ids:
                words.add(lp.to_latin(ids))
    return words


def latin_set():
    s = {norm(w) for w in COMMON}
    s |= corpus_words()
    return s


def to_ids(word):
    return tuple(lp.word_key(word))


WORDS = latin_set()
WORD_IDS = set()
for w in WORDS:
    try:
        WORD_IDS.add(to_ids(w))
    except ValueError:
        pass
# 'ING' and 'NG' are the same rune; tolerate both spellings via the id form

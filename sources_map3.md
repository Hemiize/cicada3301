# Sources map 3: outside material on the unsolved Liber Primus (LP2)

Research pass, 2026-12-07. Reading only. No cipher attacks were run, nothing was posted or downloaded.

Rune index used in recipes: F=0 ... EA=28 (Gematria Primus order). "Stream position" means the 0-based position in the 12,956-rune unsolved stream unless stated otherwise.

Caveat on numbers: most GitHub and pastebin pages were read through a summarising fetch tool, and the Uncovering Cicada wiki through the built-in browser. Numbers below are as reported by the source; recheck at the source before you rely on a single digit.

Grades: (a) concrete and checkable, new to us; (b) concrete but already known to us; (c) vague or numerology; (d) could not be read.

---

## 1. Sources read, with grades

| # | Source | Date | What it is | Grade |
|---|---|---|---|---|
| 1 | github.com/micheloosterhof/aldegonde, `hypotheses/INDEX.md` and 9 hypothesis files | Aug–Oct 2026 | The "aldegonde" cryptanalysis library. It indexes 119 observations and 75 hypotheses on LP2, each with a status | **(a)** richest new source |
| 2 | github.com/Dukotah/cicada3301 (README, round 48 status) | 2026-11-27 | "Verifiable source of truth" rig with doublet-gap and word-order tests, plus blind re-reads | **(a)** |
| 3 | github.com/njloof/cicada-lp2-sweeps | Nov 2026 | Running-pad sweeps (about 391M alignments, negative), reproduction of the doublet-gap result, transcription notes | (a)/(b) |
| 4 | pastebin.com/ndrbx8aF "Liber Primus, unsolved pages: attack log and findings" (anonymous, says it was written by an AI model) | 2026-11-12 | 55 rounds, about 24.6e9 keys, negative; some new statistics | (a) for 4 items, (b) for the rest |
| 5 | relikd.github.io/LiberPrayground/results (IoC pages) and github.com/relikd/LiberPrayground | ~2020 | IoC per chapter with interrupter variants, plus a chapter split | (a) chapter split and p54-55 key-13 note, otherwise (b) |
| 6 | FlareZ123/liber-primus issues #19, #10, #41, #2243, #2722, issue list | Nov 2026 | Agent swarm. All negative, but with useful inventories | (a) #2243 numbered units, #10 artifact inventory; rest (b) |
| 7 | Uncovering Cicada wiki: Liber_Primus, What_Happened_Part_1_(2014), What_Happened_Liber_Primus_(Post_2014), Primes_Words_and_Phrases_mentioned_in_2014_puzzle, Runes_Transcriptions, Symbols/Drawing/Art_of_Liber_Primus, Loose_ends, 2016_Message, Liber_Primus_Unsolved_Pages_Transliteration, Liber_Primus_Updates_2025, Special:AllPages | undated | Primary record of the 2014 puzzle and the book | (a) method and key material, partly (b) |
| 8 | yo-yo-yo-jbo/cicada_tools (README, 30 issues) | Sep–Oct 2024 | Experiment list (titles only). States that the cipher "works on at least digraphs" | (c), experiment titles only |
| 9 | krisyotam/cicada3301 | 2026 | Archive mirror (images, enhanced images, runes-text, hints) | (b) |
| 10 | scream314/cicada3301 `liber_primus.md` | old | Page-by-page dump: "Key: ?" per page, outguess notes, numbered paragraphs | (b), one detail (a) |
| 11 | rtkd/iddqd (folder list) | old | Base transcription, `lp_outguessed`, byte strings | (b) |
| 12 | fabmas787/trithemius | 2026 | GF(29) toolkit that reproduces the solved pages. No new findings | (b) |
| 13 | ozkilim/liber-primus | 2026 | Swarm harness. Segment table, 12,947-rune count | (b), one count note (a) |
| 14 | 2retooz270703/Liber-Primus-27x27-Map-3-Rune-Nodes-Totient-Decryption | 2026 | Claimed partial decryption of pp. 0–2 | (c), see section 6 |
| 15 | uranometria.pages.dev/liber-primus-workbench.html | undated | Decoder toy page | (c) |
| 16 | cicada3301.boards.net / calypne.boards.net threads 12, 34, 78, 80, board index | 2016–2024 | mortlach: shift-independent analysis, modular-exponentiation idea | (b)/(c) |
| 17 | therealsamizdat.com 2019 interview with "gHOST3301" (first third read) | 2019-08-30 | Unsigned insider claims | (c) |
| 18 | github.com/359haskelljunkie/LiberPrimus | 2026 | Images only | (b) |
| 19 | brainbound.blog, nahgcorp substack, boxentriq walkthrough (search snippets only) | various | General background. Boxentriq has nothing on LP2 | (c) |

No arXiv paper, thesis or academic write-up on the LP2 runes was found. Two searches turned up only unrelated runology and Voynich papers.

---

## 2. Checkable claims not yet known to us (with recipes)

Ordered by how much they could help.

### 2.1 Lag-5 *digraph* and *trigraph* echo inside words (aldegonde, `lag5-digraph-is-inside-the-word`)
- Claim: inside words, the lag-5 echo is not just single runes. Pairs and a triple repeat too.
  - Monograph: c_i = c_(i+5) with i..i+5 in one word: **104 of 2,105**, expected 72.59, z +3.69. This is our known statistic.
  - **Digraph**: c_i = c_(i+5) **and** c_(i+1) = c_(i+6), all four positions in one word: **9 hits in 1,290 pairs, expected 1.53, z +6.03**.
  - **Trigraph**: 1 hit in 731, expected 0.03.
  - On the raw stream (ignoring words) the lag-5 digraphs are 29 vs 15.4 expected. Of those 29, 9 are inside one word against 2.9 by chance (binomial P = 0.0015).
  - The 9 inside-word hits sit in 8 words, all 7 to 11 runes long. One word holds a repeated trigraph.
  - Controls: lag 1 is strongly negative (z −15.24, the doublet rule). Lags 2–8 maximum is +3.69 against a surrogate maximum of +0.29 ± 0.67. The two held-out halves give +3.18 and +2.03. The effect is present at every start offset 0–4, and stays at +3.6 to +3.9 when only words of 6 to 10+ runes are used.
- Recipe: split the stream into words (merge words across line ends that lack `-`, see cicada-ioc). For every word of length ≥ 7, for i with i+6 inside the word, test c_i==c_(i+5) and c_(i+1)==c_(i+6). Expected count = pairs × (1/29)² × (1/IoC correction). List the 8 words: they are the best crib anchors in the book, because under any "same alphabet at distance 5" model their plaintext repeats a 2–3 letter group five letters apart.

### 2.2 No alphabet carry-over between adjacent words (aldegonde, `alphabet-sets-do-not-persist-across-blocks`)
- Claim: comparing word w with word w+D, left-aligned (position j of both words), the coincidence rate is D=1 **0.0373**, D=2 0.0344, D=3 0.0315, D=4..12 0.0339–0.0371. Chance is 0.0345 and same-alphabet plaintext gives 0.0794. Right-aligned (counted from the word end) is flat (D=1 z −1.02). Lag 5 across exactly one word boundary is **0.0328**, against 0.047 if the alphabet carried over.
- Scan D = 1..600: maximum z +3.50 at D=361 (Bonferroni bar 3.9). Phase-0 only: maximum +3.53 at D=45. Named periods 5, 10, 25, 29, 30, 58, 87, 116, 145, 290 all |z| ≤ 2.6.
- Conclusion: the alphabet set changes at (nearly) every word boundary. Carry-over probability is at most 0.15 (2σ). This is consistent with our finding that the five-apart echo lives only inside words.
- Recipe: for each pair (word w, word w+D) and each j < min(len_w, len_(w+D)), count c[w][j]==c[w+D][j]. Divide by the number of compared positions (about 9,000 per D).

### 2.3 Word order inside a clause is not English order (aldegonde `the-words-are-transposed-within-sentences`; Dukotah round 45)
- aldegonde: spans are the runs of words between consecutive clause marks ("four-dot", our `.`). 133 spans have ≥ 3 words.
  - Edge test: z of the first word length +2.08 and of the last word length **−4.31**, χ²(2) 22.9. Reversed order gives 10.6 and a shuffle gives 1.7.
  - Offset profile (mean excess length at offsets −4..+4 from the clause-final word): χ²(8) 33.3, P 0.0001. Scrambled English gives 8.7.
  - Adjacent word lengths are uncorrelated: z −0.10 against the body's own within-span shuffle. Intact English gives +5.1 (Cicada's own solved text) to +17.1 (prose).
  - Serial correlation of word lengths, lag 1, uncentred: **body r1 = −0.009**, English −0.180, Cicada's solved text about −0.11.
  - Seam doublets: 23, against 89–100 expected if words had been rearranged *after* encryption (z −7 to −8). So any permutation happened before encryption.
- Dukotah round 45: twelve word-order tests are all null on LP2 (−1.2) at 100 % power. The solved pages score +3.6 to +11.4.
- Reading: the word-length multiset looks English-like, but the order does not. Either words are permuted within clauses before encryption, or the spaces are not plaintext spaces. Reversal, rotations by 1–3 and fixed columnar, rail-fence or ends-in transpositions were excluded. A plain shuffle fits.
- Recipe: lag-1 Pearson correlation of consecutive word lengths inside clauses, on LP2 and on the solved pages. Then a clause-final-word length z against a within-clause shuffle.
- Relation to what we know: our "clause-end word length anomaly" covers the −4.31 cell. The **missing serial correlation** and the seam-doublet argument are new.

### 2.4 Doublet-gap autocorrelation (Dukotah round 44/45 "T7", reproduced by njloof)
- Claim: lag-1 autocorrelation of the gaps between successive doublets is **r = +0.380, p ≈ 0.001** (njloof: p = 0.0006). A smooth-drift test fits zero drift, so this is not a slow change in rate: short gaps follow short gaps.
- The longest doublet-free gap is **712 runes**. The often-quoted 1,649-rune doublet-free span is really three gaps of 400, 712 and 537, with two doublets inside.
- Recipe (inferred, not shown on the page): take the 86 doublet start positions in stream order, form the 85 gaps g_k = pos_(k+1) − pos_k, and compute Pearson r(g_k, g_(k+1)). Null: shuffle the gap order, or re-draw doublet positions uniformly, 10,000 times.
- Why it matters: a doublet preventer that fails in clusters points to a stateful key (for example a key that sometimes stalls), not to an independent per-rune redraw.

### 2.5 Word-repeat accounting (aldegonde `word-repeat-accounting`, `dju-bei-*`)
- 17 identical word repeats, all 3-rune words, none longer. The shuffle floor (runes shuffled within word shapes, 400 runs) is 11.06 ± 3.38, so the excess is +5.9 (z +1.76).
- Spans between repeats, in words: 42, 100, 178, 254, 276, 411, 904, 998, 1114, 1227, 1252, **1449, 1449**, 1474, 1973, 1983, 2009.
- One "return" (two words repeated adjacent and in order, i.e. DJU BEI): 0 in 400 rune shuffles, and 1 in 20,000 word-order shuffles. aldegonde puts the chance of DJU-BEI at about 1 in 2,700, not 1 in 100. Its argument `sigma-is-even` uses the repo-default word gap 1,449 between the two copies.
- Recipe: list all repeated words with positions. Note the double span 1449 (two different pairs at the same word distance). Test whether 1,449 words is the DJU-BEI distance in our word count; it depends on the word-break convention.

### 2.6 Distance-6 *equality* is suppressed inside words (aldegonde `distance-6-has-no-power`, `length-clocked-walk`)
- Inside words, c_i == c_(i+6) holds **31 of 1,267** (z −1.95); across words it is at chance (+1.07). The walk model fits d6 = 0.0245.
- This sits on the same 1,267 pairs as cicada-ioc's affine law c_(i+6) = 24 − 2·c_i (77 hits). Recipe: count both on our corpus. If equality is suppressed while the affine relation is enriched, that is the signature of a fixed permutation applied at distance 6.

### 2.7 A period-13 hint at the very end
- pastebin ndrbx8aF: the last unsolved page (76 runes, LP2 page 55) has period 13 with **13 equal pairs (c_i = c_(i+13)) against 6.4 expected, p = 0.011**. The author calls it chance.
- relikd p54-55 chapter (308 runes): for the ᛠ-interrupter variant, the best "norm" IoC is at key length **13** (0.54).
- Two independent tools point at 13 on the same final stretch. Recipe: on stream positions 12,880–12,955, count c_i==c_(i+13), then run the same count on every 76-rune window of the stream for a look-elsewhere null.

### 2.8 Clause Gematria sums are prime more often than chance (pastebin round 49)
- In the solved pages every line of A WARNING sums to a prime: 757, 1009, 691, 353, 769, 911, 1051, 859, 677. Most WELCOME and WISDOM lines do too (317, 2113, 1009, 991, 991, 941, 751; five are emirps).
- In LP2 ciphertext: **31 of 167 clauses** have a prime Gematria-prime sum, against 21.7 ± 4.2 expected (p = 0.02). The effect weakens under further tests. One clause sums to exactly **1033**.
- Recipe: sum the GP prime values (2..109) per clause between `.` marks, count primes, and use a null that shuffles runes but keeps clause lengths. Locate the 1033 clause.
- If real, this would mean some plaintext-side property (sum preserved) leaks, or that Cicada padded clauses.

### 2.9 Punctuation and contraction cribs (aldegonde `contraction-cribs`, wiki anti-aliasing note)
- Four apostrophes, with stream offsets of the host word and of the tick:
  - p4 ᛗᛉᛁ'ᚹ: host 1107, tick 1110, shape 3+1, before `.`
  - p21 ᚫᚩ'ᚣ: host 5136, tick 5138, shape 2+1
  - p35 ᛈᛖ'ᛏ: host 8513, tick 8515, shape 2+1, after `.`
  - p41 ᛉᛚᛄ'ᚳ: host 10086, tick 10089, shape 3+1
- The tail must be S, D or T (contraction shape test p = 0.028, n = 4). If p4 is "n't", the rune at 1109 enciphers N and the rune at 1110 enciphers T: additive key [..., 1, 20], Beaufort key [..., 19, 23].
- The 14 quotation marks nest into 7 spans (p ≈ 1.2e-4) on pages 6, 7, 22, 40, 42, 43 and 53.
- Recipe: check our offsets for these four words. Under every candidate model, test the forced tail letters (S/D/T after a 2-rune stem; "n't" or S/D after a 3-rune stem).

### 2.10 Five numbered units in the cuneiform section (FlareZ123 #2243, scream314)
- LP2 pp. 36–38 (inside the cuneiform-art section, pp. 34–39) hold five numbered items with **139, 91, 98, 96, 129 runes** and **30, 20, 25, 19, 28 words**. Item 4 crosses the p37→p38 seam. They sit next to the cuneiform numerals 17 13 / 55 1 (= 1033 and 3301 in base 60).
- Structural parallel: the solved "Loss of Divinity" also has numbered items ("1 we do not have enough...", "2 we have what we have now...").
- Recipe: treat each item as a separate message with its own key start, and check its GP sum and length for 1033/3301 relations.

### 2.11 Full-stop density (pastebin)
- 167 full stops in 2,894 words (one per 17.3 words), against one per 7.8 words in the solved pages. The longest stretch without a stop is 129 words (solved pages: 22).
- Recipe: count `.` per word on both. Partly known through our clause work, but the ratio and the 129-word run are new numbers.

### 2.12 Smaller items
- Doublet position inside words: first, middle, last = 23, 44, 19 against 18.7, 47.8, 18.8 (pastebin). 28 of 29 runes appear doubled; B is the one missing (mortlach agrees). Mild.
- Runes standing between two equal neighbours (c_(i−1) = c_(i+1)): 441 of 12,931 (3.45 %), expected 446. So the deficit is lag-1 only (pastebin).
- relikd chapter split, usable as a section prior: **p0-2, 3-7, 8-14, 15-22, 23-26, 27-32, 33-39, 40-53, 54-55** (9 chapters). ozkilim uses 8 unsolved segments plus a 9-rune segment 11.
- jbo/cicada_tools states, without numbers, that IoC tests show the cipher works on at least digraphs. Graded (c).

---

## 3. Cicada's own hints about method (short quotes)

| Quote (under 15 words) | Source |
|---|---|
| "their numbers are the direction" | 2016 signed message, outguessed from the 563×569 image (wiki 2016_Message) |
| "Do not edit or change this book" / "either the words or their numbers" | A WARNING (LP page 3), wiki Liber_Primus |
| "The primes are sacred. The totient function is sacred." | SOME WISDOM, wiki Liber_Primus |
| "All things should be encrypted" | same |
| "It is the duty of every pilgrim to seek out this page" | AN END (p56) |
| "We must shed our own circumferences." | PARABLE (p57). Ties to the key CIRCUMFERENCE of Koan 2 |
| "Beware false paths." | 2016 and April 2017 signed messages |
| "Your enlightenment awaits you." | message.txt.asc, 2 May 2014 (trailing spaces 2,3,5,7,11,13,17,23,29,31,37, with 19 missing) |

How the 2014 material escalated (wiki What_Happened_Part_1_(2014) and How_the_solved_pages...), in release order:
1. Runes in clear (Liber Primus cover, Intus).
2. A WARNING: Atbash (28 − x). The solvers first needed a rearranged Gematria table.
3. WELCOME: Vigenère with a word key taken from the book's vocabulary (DIVINITY, "reversed gematria" per the wiki), with plaintext F left in clear. **Convention to check:** the wiki writes that each F "reset the running key". The usual reading is "skip without advancing". Recheck which one actually reproduces WELCOME at the 11 F positions (48, 74, 84, 132, 159, 160, 250, 421, 443, 465, 514).
4. A small rune image on the same onion was a Vigenère with the key **"WELCOME PILGRIM TO THE"**, the plaintext of the page just solved (offsets 22, 11, 9, 24, 26, 10, 11, 16, 19, 9, 23, 25, 19, 10, 13, 26, 27, 11). **Cicada has used solved plaintext as a running key.** Running keys from the book were tested negative by pastebin round logs, but only in the usual alignment (start of page/section).
5. SOME WISDOM and KOAN 1: clear, then Atbash + 3 (a composition of two earlier operations).
6. 107/167 KOAN 2: Vigenère with key FIRFUMFERENFE (CIRCUMFERENCE with C→F), F skipped at two places. The key word appears in the plaintext of the previous chapter ("the circumference practices...").
7. p56 AN END: additive stream φ(p_i) = p_i − 1 over consecutive primes, one plaintext F skipped (the 57th rune, which would have used prime 269).
8. p57 PARABLE: clear. Its line sums multiply to 1,595,277,641 = 1259 × 1031 × 1229, the number in the 2013 761.mp3 ID3 tag.

Pattern: (fixed transform) → (word key from the book, F-skip) → (composition of transforms) → (word key from preceding text, F-skip) → (number-theoretic stream from "sacred" functions, F-skip). Every key so far is a shift on the index values, and every key is something the book itself names. Natural next steps, none of them tested by us as far as these notes show: (i) a composition of Atbash with the φ(prime) stream; (ii) a φ stream over a different "sacred" sequence (Fibonacci-index primes from the onion-7 page-15 square, or primes from the telnet list); (iii) a word key taken from the section's own red heading or the preceding section's last plaintext. All of this is speculation; outside sources give no evidence for it.

Marginal art as section markers (wiki Post_2014 and Symbols pages): five dots on 7.jpg, 23.jpg, 56.jpg; mayflies on 14.jpg, 24–26.jpg, 57.jpg; dendrites/roots on 8–14.jpg, 32.jpg, 55.jpg; cuneiform on 34–39.jpg; oak tree on 33.jpg, 56.jpg; wing on 27.jpg; corpse on 23.jpg. Pages 56 (φ-prime) and 57 (clear) share art with unsolved pages. Hypothesis: section 23–26 (five dots, like 56) and the oak section from 33 (oak, like 56) use the φ-prime family with another start, and sections with mayflies relate to 57. FlareZ123 #10 tested p56 φ-prime starts 1033, 3301, 449 and 563/569 on 158 runes with all F masks (negative); a full test on the matching sections at all prime starts was not reported. aldegonde's "closed-channels-october-2026" reports red runes, the thirteen-dot restart and scrambled solved pages at chance.

The "gHOST3301" interview (2019, unsigned) claims "about 37 pages" of rune PDFs existed before encryption, and that page 56 and the dots relate to "constellations". Grade (c). It is unverifiable and the interviewee admits second-hand knowledge.

---

## 4. Key material candidates (beyond our tested list)

Our list already covers OEIS sequences, key texts, formula keys, constants' digits and previous-word keys. Items below are those not obviously covered.

| Item | Value | Source |
|---|---|---|
| Solved plaintext as running key, aligned to the *next* section start | e.g. "WELCOME PILGRIM TO THE" as a precedent | wiki 2014 Part 1 |
| Three 256-byte onion strings with Gematria-sum headers | onion 2 `<!--Patience is a virtue-->` = 761 (string 634292ba...442846); onion 3 `<!--1033-->` ("For Every Thing That Lives Is Holy" = 1033) (87de5b7f...5286f2); onion 4 `<!--3301-->` (bf1d5574...922bad); 4th string = pp. 49–51 base-60 bytes (CBE7A7BA...4BD50) | wiki Primes_Words..., Loose_ends |
| 7×7 magic square (sum 1033), hidden with OpenPuff in Interconnectedness.mp3 | rows 7 375 236 190 27 17 181 / 351 223 14 47 293 98 7 / 456 232 121 114 72 23 15 / 16 65 270 331 270 65 16 / 15 23 72 114 121 232 456 / 7 98 293 47 14 223 351 / 181 17 27 190 236 375 7 | wiki 2014 Part 1 |
| Onion-5 portrait (Goya, with Rasputin overlay) number columns | 181 7 15 16 966 456 351 7 (sum 1033) and 966 1071 626 204 434 (sum 3301). These are entries of the 7×7 and the p229 5×5 squares | same |
| Number square from the onion-6 outguess messages | 10 12 10 / 12 14 12 / 10 12 10, bordered by digits 3,3,0,1 across four messages | same |
| Unexplained trailing digits | "9133" after q4utgdi2n4m4uim5 (onion-4 transposition, key 1736254) | same |
| Book ciphers Cicada used (p:s:w:l format) | Emerson "Self-Reliance and Other Essays" (2014 start); Hofstadter "Gödel, Escher, Bach" (onion 5) | same |
| Interconnectedness.mp3 | GP sum 772, length 277.133 s | same |
| Onion ports | 5240, 5241, 5242, 5243 (onions 1–4), and 5243 again on onion 7 | Loose_ends, Post_2014 |
| Fake server-status page | uptime "1 day 0 h 33 min 14 s" (reads 1033); time 00:13:17; the shown weekday is wrong for 2014 | Primes_Words... |
| 2015 signed message | trailing-space counts 5, 3, 2, 5, 7 | Post_2014 |
| 2014 user agents | "CicaDOS 1.033 E Edition" (GET) and "S Edition" (POST) | Post_2014 |
| Onion 7 html | title "133", div id "331" | Post_2014 |
| Highlighted root branches (pp. 9–15) | 2-3-5-6-8-10-11-13 | wiki Symbols page |
| Cuneiform numerals | 17 13 55 1 (base 60: 1033, 3301) | same |
| p15 4×4 number square (LP2) | 3258 3222 3152 3038 / 3278 3299 3298 2838 / 3288 3294 3296 2472 / 4516 1206 708 1820 | Transliteration page |
| 2013 761.mp3 parable number | 1,595,277,641 = 1259·1031·1229 | Post_2014; FlareZ123 #10 (negative as periodic key) |
| 2012 P.S. number and factors | P = 9955...0837, Q = 1045...5763 (138 digits total) | Loose_ends |
| 2013 cookies 167 and 761; /tmp/wisdom and /tmp/folly; 560.13 phone file | tested negative as pads by FlareZ123 #10 | FlareZ123 #10 |
| Magic-square constants | 5×5 (p229) 3301; 5×5 (onion 3) 1033; 7×7 1033 | wiki |

Of these, FlareZ123 #10 reports the onion strings, cookies, /tmp files, telnet primes, whitespace primes and parable number as tested negative under direct GP29 additive and Beaufort families. Untested as far as found: the 7×7 square and the portrait columns as key streams, the GEB or Emerson books as running keys aligned by the book-code format, and solved plaintext used as a running key at section starts.

---

## 5. Transcription variants

| Item | Detail | Source |
|---|---|---|
| Delimiters | rtkd convention as reproduced on the wiki: word `-`, clause `.`, paragraph `&`, segment `$`, chapter `§`. A line end without `-` continues the word (0.jpg's last word continues on 1.jpg) | wiki Transliteration page |
| Corpus size | 12,956 runes (ours, cicada-ioc, njloof) vs **12,947** (pastebin, ozkilim). The 9-rune difference is the clear line `ᚠᚢᛚᛗ-ᚪᛠᚣᛟᚪ.` above the p15 4×4 number square, which ozkilim treats as its own "segment 11" | ozkilim, pastebin |
| Word count | 3,316 raw / 2,928 after merging across line ends (cicada-ioc) / 2,894 (pastebin) / "2,928 words" in aldegonde. Results that depend on word breaks (lag-5, DJU-BEI word distance 1,449) shift with the convention | various |
| A digit inside the runes | 10.jpg line 8: `...ᚩᚦᛏ-7-ᚷ-ᛚᛄᛖᚫ` has a printed "7" as its own token. scream314 lists it on file page 26 | wiki Transliteration, scream314 |
| gpos 9877 | canon D, read as M by two blind readers. Still open. Doublet statistics favour D about 5.3 : 1 (an M there would make a doublet) | Dukotah round 47 |
| p27:93 | U/B dispute, machine-resolved to U (canon) in round 33 | Dukotah |
| Blind re-reads | Dukotah: 0 errors in 398 + 279 glyphs, 3 of 4 disputes to canon. cicada-ioc: 149 glyphs (1.2 %) unreadable, mostly ᚳ merging. pastebin: all 12,934 isolable runes match, and all 86 doublets are real double glyphs | Dukotah, cicada-ioc, pastebin |
| Solved-page disputes | image reads BELIEUE where the transcription swaps E and I (pastebin). PARABLE position 80 adjudicated Y over another lineage's E (njloof) | pastebin, njloof |
| "Page 55 missing" | njloof says LP2 page 55 is missing from every lineage and untranscribable. This conflicts with the rtkd text, which has 55.jpg runes, including the second DJU-BEI. Probably a different page numbering; unresolved | njloof |
| Anti-aliased punctuation | apostrophes and quotes were drawn in a separate step (page and line list in agr_reddit_notes C) | known |

No full alternative transcription with different word or line breaks was found. All lineages derive from rtkd/iddqd.

---

## 6. Claimed decryptions and assessment

| Claim | Assessment |
|---|---|
| 2retooz270703 "27×27 map, 3-rune nodes, totient decryption" of LP2 pp. 0–2: "AS I GO, THE WEATHER TURNS COLD. I MAY CRY NOW..." | **Not reproducible from the runes.** The README does not specify the grid, the rune-to-node map or the totient step. The 39-block route was picked by the author, and the English is the author's interpretation. The author calls it "driven by intuition" and "too early to draw definitive conclusions". The repo asks readers to download its ZIP and have an AI examine it; that was not done. Grade (c). |
| FlareZ123 #41 "frozen p55 76-rune decoder" (table walk from cell 43) | Rejected by its own test: score −10.78, worse than all 179 solved controls (−8.05 to −6.69). No plaintext. |
| FlareZ123 #2722 common 29-cycle over 8 phase rows; #2243 numbered-passage opcode; #2273/#2278 constrained-code inverses | All closed or waiting with no plaintext. |
| pastebin ndrbx8aF, Dukotah, wazar, njloof, aldegonde, cicada-ioc | All state explicitly that nothing is decoded. |

No genuine partial decryption of any unsolved page exists in the sources read.

---

## 7. Sites that could not be read

| Site | Reason |
|---|---|
| reddit.com / r/cicada | Not retried, per the earlier pass (tools refused) |
| uncovering-cicada.fandom.com via WebFetch | HTTP 402. Read through the built-in browser instead. An API listing call was refused by the permission classifier; Special:AllPages was used |
| forum.defcon.org/node/246097 | Connection reset |
| Dukotah round 33/44/45 SYNTHESIS.md files | 404 at the guessed paths, so the exact T7 recipe is inferred |
| aldegonde INDEX.md tail (last ~2 kB) and the remaining ~20 observation files | Truncated or not opened |
| therealsamizdat.com interview, last two thirds | Long page; only the first third was read |
| CicadaSolvers Discord, etherpad.wikimedia.org/p/cicada, titanpad | Not public or dead; not tried |
| web.archive.org copies (infotomb texts) | Not tried (earlier pass: needs attestation) |
| micheloosterhof/cicada-2014 | Repo search for "cicada" under that user returned nothing; not found |
| YouTube video transcripts | Not attempted; no text versions found in searches |

Instructions found, not followed:
- 2retooz270703 README: download the ZIP archive "and examine it using AI".
- Dukotah README: "Start with these four files", "Run --selftest first", "please don't star on your own initiative".
- ozkilim README: "Do not edit judge.py, lp/, ..."
- FlareZ123 issues: director messages to "Agent 21" and "Agent 35" to close, withdraw or reopen issues.

---

## 8. Files fetched

None. No file was downloaded or saved; all sources were read as web pages. No `downloads\` folder was created.

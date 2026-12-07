# r/cicada research notes (agent run 2026-12-07)

## Access status
- r/cicada itself could NOT be read. WebFetch refuses old.reddit.com and www.reddit.com (incl. .json); WebSearch refuses reddit.com as a domain (crawler block); the built-in browser blocks old.reddit.com by safety policy; web.archive.org is refused by WebFetch and needs a user attestation in the browser (not given, so not used). Mirrors/proxies of Reddit were not tried (would circumvent the block).
- Substitutes used: Uncovering Cicada wiki (fandom; community wiki that collected much of the sub/Discord/IRC work; read via built-in browser because WebFetch gets HTTP 402), the cicada3301.boards.net forum (mortlach et al., 2016-2019), GitHub repos and one blog.
- Ratings: VERIFIED-BY-OTHERS / TESTABLE / SPECULATION / CONTRADICTS-PROJECT.

---

## A. Statistics and mechanism findings

### A1. Repeated 5-rune sequences across word breaks, with absolute positions
- URL: https://uncovering-cicada.fandom.com/wiki/Frequency_Analysis_Unsolved_Pages (section "Word repeats"; undated community page, bigram image dated 2022-03-18)
- Claim: five repeated sequences (indices F=0..EA=28), start positions in the unsolved stream:
  - D-J-U-B-E-I (23-11-1-17-18-10) at 6555 and 12950 (diff 6395); pages 27 row 2 and 55 last two words; context `ᛒᚠ-ᛞᛄᚢ-ᛒᛖᛁ-ᚫᚠ` vs `ᚳᛠᛁᛗᚳᛉ-ᛞᛄᚢ-ᛒᛖᛁ`.
  - B-M-R-N-M (17-19-4-9-19) at 5448 and 12001 (diff 6533); p22 inside `ᚹᛒᛗᚱᚾᛗᚻᛗᛁᚾᚪᛞ`, p48 inside `ᛗᛁᛄᛒᛗᚱᚾᛗ`.
  - O-U-N-W-M (3-1-9-7-19) at 6985 and 8016 (diff 1031 — note 1031 is prime and the wiki remarks on it); p28 `ᛠᛈᛄᛞᚾᛟᚩᚢᚾᚹᛗ`, p33 `ᚩᚢᚾᚹᛗᛚ`.
  - O-F-L-OE-NG (3-0-20-22-21) at 7393 and 12385 (diff 4992); p30 `ᚩᚠᛚ-ᛟᛝᛈ`, p52 `ᚩᚷᛗᚩ-ᚠᛚᛟᛝᚦᛠ` (note: word breaks differ between the two copies, and the second copy as printed is O-G-M-O-F-L-OE-NG — the 5-gram is O-F-L-OE-NG only if the ᚷᛗᚩ is skipped; check).
  - I-M-NG-Y-A (10-19-21-26-24) at 10671 and 12764 (diff 2093); p43 `ᛗᚠᛝᛉᛞᛁ-ᛗᛝᚣᚪᛝᚠᛉᛁᛟᚷᛚ`, p54 `ᛏᛝᛁ-ᛗᛝᚣᚪᚫ`.
- Also: n-gram counts vs random: trigrams repeated 2508 (random 2434 ± 31, +2.4σ), total repeated trigram occurrences 5517 (5337 ± 67, +2.7σ); quadgrams 127 (117 ± 11, ~+0.9σ). Unique bigrams 840 of 841.
- Rating: TESTABLE (positions from a published table; the trigram excess may be a side effect of the doublet deficit, which shifts mass onto other bigrams, so it needs a null that keeps the doublet rule).
- Tests: (1) reproduce the five 5-gram repeats and their offsets in the project's own index; (2) check that DJU-BEI is followed by AE in both copies (wiki says "Both times next character after DJU BEI is AE"; if true the repeat is 7 runes incl. the word break, extending the project's "six-rune" statement); (3) trigram-repeat excess vs a null that preserves the doublet deficit (e.g. Markov-1 shuffle); (4) whether the repeat offsets (6395, 6533, 1031, 4992, 2093) share factors with section lengths or with each other mod 29.

### A2. DJU BEI followed by AE both times
- URL: https://uncovering-cicada.fandom.com/wiki/Liber_Primus_Ideas_and_Suggestions (section "Repeat of DJU BEI")
- Claim: "-ᛞᛄᚢ-ᛒᛖᛁ" occurs on 27.jpg and 55.jpg; the next rune is ᚫ (AE) both times; on 27 it is mid-sentence, on 55 the AE starts a new paragraph "on next page". But the unsolved stream ends at 12950+6=12956, so a following AE on 55 would be outside the unsolved part (maybe the start of the solved warning page 56? The warning page begins ᚱ-ᛝ..., and An End begins ᚫᛄ — i.e. AE-J!). So "next page" = 56.jpg "An End" whose first rune is ᚫ.
- Rating: TESTABLE / interesting: if page 56's first runes ᚫᛄ were concatenated, the repeat around DJU BEI might continue (p27 context is `ᛞᛄᚢ-ᛒᛖᛁ-ᚫᚠ`, p56 starts `ᚫᛄ`). So the repeat is DJU-BEI-AE then diverges (F vs J).
- Test: look at the solved page 56 ciphertext start; consider whether the unsolved stream continues into 56 (key position continuity), i.e. whether the last section's key and page 56's prime-totient key relate.

### A3. Doublets: mortlach's estimates, triple WWW, doublet list
- URL: https://cicada3301.boards.net/thread/32/3-ways-progress-liber-primus (mortlach, 2016-09-03, edited 2016-12-10); https://cicada3301.boards.net/thread/30/general-approach-solving-liber-primus (mortlach 2016-08-10; replies helicotrema 2018-12-23, gonflynn 2019-01-01, mortlach 2019-01-03)
- Claims: twin-rune count probability ~1e-69 under randomness; counts 89 repeated pairs over the 58-page ciphertext (incl. solved pages; 86 in the unsolved part per wiki); no B doublet; the only triple is WWW; probability estimates for WWW position (1 in ~21,000 if it sits ≥4 runes from ends; "one in a few millions" for exactly four runes before/after it), speculation it spells "HTTP://WWW". Runes "may have a memory of the preceding rune", no correlation further back. Proposed a recursive (previous-cipher-rune feedback) cipher tuned to ~1% repeats; pastebin with a "simple recursive algorithm".
- Rating: doublet deficit VERIFIED-BY-OTHERS; WWW speculation SPECULATION.
- Tests: list the 86 doublets in stream order with positions; check the WWW triple and its neighbours; check whether doublet positions sit at word starts/ends, and whether doublet runes are biased (e.g. no B).

### A4. Per-section doublet rate requested, never answered
- Same thread (helicotrema 2018-12-23). Mortlach posted a per-page sheet (not reachable). cicada-ioc (A6) says the residual rate is "not stationary across the book".
- Test: doublet rate per section (by artwork chapters: Wing_Tree, Hollow, Möbius, Spiral_Branches, Cuneiform, etc.) with a binomial heterogeneity test.

### A5. Wiki chapters by artwork
- URL: Frequency_Analysis_Unsolved_Pages (above). Chapters named Wing_Tree, Hollow, Möbius, Spiral_Branches, Cuneiform; "commonly believed that encryption method will change with each section of marginalia". Start positions in chapter are given for each repeat (e.g. DJU BEI at 28 and 302 in its chapter).
- Rating: convention, TESTABLE.

### A6. cicada-ioc (RiskAverseTech, frozen v1.0 2026-11-01) — new findings beyond the project list
- URL: https://github.com/RiskAverseTech/cicada-ioc (README, SOURCES.md)
- Lag-6 affine relation inside words: c_i = 24 − 2·c_(i−6) (mod 29) holds 77 times in 1,267 within-word pairs vs 43.7 ± 6.5 (z +5.1); best of 812 affine maps, corrected p ≈ 0.02. CONTRADICTS/EXTENDS project (project has only the lag-5 echo).
- Lag-5 echo: 102 of 2,073 within-word pairs vs 71.2 ± 8.2 (z +3.66, family-wise p 0.011). Independent counts from ZzNible and pnotisdev match. (Consistent with project.)
- "S carrier": 11 of 102 lag-5 echoed runes are S (3.5 expected), p ≈ 0.005 after look-elsewhere under uniform nulls, but ordinary (p 0.03–0.09) under an English running-key null; later downgraded to p ≈ 0.085.
- Line-wrap: lag-5 equal pairs across a line break 30/428 vs 72/1,645 same-line (p ≈ 0.03), treated as possible fluctuation.
- Word-length fingerprint: unsolved mean 4.42 runes vs 4.01 on solved pages; two-rune words 15.9 % vs 23.9 %; χ² 183 vs English prose, bootstrap p ≈ 0.0005. CONTRADICTS project statement "word lengths have the English distribution". Adding filler runes improves fit.
- Word-edge bug: in the rtkd transcription `/` = line end, `-` = word end; many line ends have no `-`, i.e. the word continues across the line. Corrected: 2,873 word edges (not 3,261), 2,928 words (not 3,316). Line breaks fall inside words 452 of 630 times; 32 of 54 page joins fall inside a word.
- Doublets: 86 vs ~445 expected (z −17.3); unsolved rate = 0.19 × solved-page rate (Fisher p ≈ 3e-9); lags 2–120 no deficit. Best fitting of 20 constructions: uniform key redrawn ~81 % of the time when it would repeat the previous rune (87 ± 10 doublets). Autokey, running key, Vigenère excluded.
- Line-first rune bias explained by greedy line filling (typesetting), not a key.
- Filler model "E56w+n" (repeat-avoiding feedback cipher + unkeyed fillers in ~40 % of words + lag-5/6 echoes) fits 16/16 statistics but decodes nothing.
- Blind re-reading of images: 12,807 glyphs agree; 149 (1.2 %) unreadable, mostly ᚳ merging with a neighbour.
- Base-60 payload (pages 49–51): I/l and O/0 ambiguous in six positions.
- Rating: TESTABLE (single-author project, large but pre-registered; the lag-6 law was found in a search, so needs replication on the project's own transcription).
- Tests: (1) recount word lengths after merging words across line ends lacking `-`; (2) recheck the project's lag-5 "even word sum" law with corrected word boundaries; (3) test c_i + 2c_(i−6) ≡ 24 (mod 29) inside words, and whether it also splits by word-sum parity; (4) S share among lag-5 echoes.

### A7. wazar/cicada3301 (fork of Dukotah/cicada3301), status 2026-08-31
- URL: https://github.com/wazar/cicada3301
- IoC×N 1.000; entropy 4.857 bits (max 4.858); doublets 0.66–0.68 %; soft anti-repeat filter p_keep ≈ 0.18 on a memoryless base; "autokey positively refuted"; public-pad search (Bitcoin, NIST Beacon, RANDOM.ORG, RAND) 14.5e9 offsets, 0 hits; seed-space brute force parked at 0.5 % coverage. Images byte-identical to onion release (56/56 SHA1). Claims pages 0–54 are "the terminal deliverable of a seventh hidden service, released without a key".
- Rating: consistent with project; negative results TESTABLE only by rerun.

### A8. Wiki: doublet-producing sequences and algorithms
- URL: Liber_Primus_Ideas_and_Suggestions (sections "Low occurrence..." and "UPDATE: Algorithm...")
- Claims: some number sequences as stream keys produce low doublets, e.g. OEIS A061474 and pastebin PFb6eQiD; same effect if you "jump to the (n+1)th number in the stream key, or reset the key" instead of producing a doublet; the deficit is ~5× fewer than other bigrams. Google sheet 1-Tqf9SuLXv75YQfpAr7zIm7s1oF4ZWO_jqU-sg9PuN0.
- Rating: TESTABLE (A061474 as a key; skip-on-doublet variants).

### A9. Wiki: page-number / 57 / 3301 numerology; apostrophe crib
- Same page. "PE'T" at the start of a sentence on line 4 of page 35 guessed as "IT'S", giving shifts (3,2,1). (Under Gematria: P=13,E=18,T=16 vs I=10,T=16,S=15 → shifts 3,2,1 — a descending run.)
- Rating: SPECULATION but cheap.
- Test: decrypt around the page-35 apostrophe with keys continuing 3,2,1,0,28... and other monotone runs; compare all apostrophe words (pages 4, 21, 35, 41) for consistent shift patterns.

### A10. Wiki: untried-methods list (Etherpad)
- Same page: count spaces as runes; use OutGuess data to permute runes before shifting; within a section shift each rune by the gematria value of the first rune (or the pi-digit(n)-th rune); apply first rune to last; read backwards/upside-down; base-29 integers.
- Rating: SPECULATION.

---

## B. What Cicada itself said / solved-page methods (as recorded on the wiki)
- URL: https://uncovering-cicada.fandom.com/wiki/How_the_solved_pages_of_the_Liber_Primus_were_solved
- A Warning: Atbash (28−x). Welcome: Vigenère key DIVINITY, skip plaintext-F interrupter indices 48, 74, 84, 132, 159, 160, 250, 421, 443, 465, 514. Some Wisdom: direct ("THE PRIMES ARE SACRED / THE TOTIENT FUNCTION IS SACRED / ALL THINGS SHOULD BE ENCRYPTED" + 5×5 square 272 138 ... MOBIUS). Koan 1: Atbash then +3. Loss of Divinity: direct. Koan 2: Vigenère key FIRFUMFERENFE (= CIRCUMFERENCE with C→F), skip indices 49, 56. An Instruction: direct + 5×5 magic square (434 1311 312 278 966 / 204 812 934 280 1071 / 626 620 809 620 626 ...). An End (56): subtract (p_i − 1) = φ(p_i) for the i-th prime; F interrupter skipped; hash 36367763ab73783c...a8b4 (512-bit). Parable (57): direct.
- Note: the wiki says "The Gematria values themselves currently have not been useful" — i.e. all solved keys are shifts on index values, plaintext-F interrupters are the recurring complication.
- 2016 message (signed 2015-12-31, Outguess in an image 563×569): "Liber Primus is the way. Its words are the map, their meaning is the road, and their numbers are the direction." https://uncovering-cicada.fandom.com/wiki/2016_Message . A Discord user's "GP sum" analysis: with the final F moved to the front, sentence groups of 59 runes have GP sums 3001, 2819, 2579 which are primes with indices 431/410/376 = 430+... and correspond to Fibonacci-related positions counted down from 3301; 2017 message GP sum 2131. Proposed that sections are treated as rings (rotation). Rating: SPECULATION.
- April 2017 message (signed 2017-04-04, pastebin yEiTHhvF): "Beware false paths. Always verify PGP signature from 7A35090F." https://uncovering-cicada.fandom.com/wiki/PGP_Signed_Message_April_2017 . Key fingerprint 6D85 4CD7 9333 22A6 01C3 286D 181F 01E5 7A35 090F.
- Unused hints: https://uncovering-cicada.fandom.com/wiki/Possible_hints_never_used — 2012 P.S. 138-digit number; 2013 cookies 167=6941f7... and 761=7bc1e7...; telnet "primes" list missing 73..1223 (primes from 73 up to 1223 absent); trailing-space prime counts in 2012/2014/2015 signed messages (2014: 2,3,5,7,11,13,17,23,29,31,37 — 19 missing). Rating: TESTABLE as key material (e.g. the missing-19 prime sequence; the prime list with the gap).
- Onion 7 page 15 square: 3301−p table → prime indices are Fibonacci numbers in a spiral (13 21 34 55 / 8 0 1 89 / 5 3 2 144 / 987 610 377 233), last two use 3301+p. https://uncovering-cicada.fandom.com/wiki/Onion_7:_numbers_on_page_15
- Pages 49–51: 256 two-character tokens, first char 0–4, second from a 59-char alphabet (digits, upper, lower without 'f'); read as base-60/59 they give 256 bytes 0–255; with three unused 256-byte strings from 2014 there are four such strings. https://cicada3301.boards.net/thread/41 (Lurker69 2017-01-11, Crashdemons, Onecool). Rating: VERIFIED-BY-OTHERS (decoding to bytes), meaning unknown.
- Mortlach on page 56 solve: brute force of ~75k 2–3-word cribs, key 1,2,4,6,10 recognised as φ(primes). https://cicada3301.boards.net/thread/39/decrypt-runes-4-end . "Fu-Xi controversy": claim that shifts between solved pages follow a pattern usable on unsolved pages, related to rows /14 and /15 of a rune division table — "NEVER VERIFIED". https://cicada3301.boards.net/thread/40

## C. Transcription matters
- rtkd/iddqd is the base transcription used by nearly all tools (https://github.com/rtkd/iddqd, folders liber-primus__transcription--master, --sentences, images--unsolved, images--full, byte-strings). Cross-checked rune-identical by Taiiwo/cicada; page boundaries by r4nd0mD3v3l0p3r/LiberPrimusSolver; 75 page images in scream314/cicada3301 (2400×3600). (cicada-ioc SOURCES.md)
- Word-edge convention trap (see A6): line end `/` without `-` continues the word.
- Anti-aliased punctuation: apostrophes and quotation marks in the unsolved pages are anti-aliased unlike the runes — locations: 4.jpg line 7 apostrophe; 6.jpg line 9 opening quote, closing on 7.jpg line 0; 21.jpg line 1 apostrophe; 22.jpg lines 3–4 quotes; 35.jpg line 3 apostrophe; 40.jpg quotes lines 3–4 and 8–10; 41.jpg line 9 apostrophe; 42.jpg quotes lines 2–5 and 5→43.jpg line 0; 53.jpg quotes lines 2–5 (lines counted from 0). https://uncovering-cicada.fandom.com/wiki/Liber_Primus_Unsolved_Pages . Suggests punctuation was added in a separate step (after encryption) — TESTABLE only visually.
- Red runes: section headings in red at the starts of 0.jpg, 3.jpg, 15.jpg, 33.jpg (mortlach n-gram thread https://cicada3301.boards.net/thread/51 ; key search for red-rune cribs: https://cicada3301.boards.net/thread/55 , 491 prime-like and 285 Fibonacci-like candidate keys, no solve). Test: treat each red heading as a short title (e.g. 1–3 words) and test the first words after it as section starts with fresh keys.
- ᚳ glyph merging with neighbours (1.2 % unreadable in blind re-read, cicada-ioc).
- Dots on 23.jpg and 56.jpg resemble the Crux constellation (wiki, speculation).
- Page count: 58 images 0–57 in the onion release (0–55 unsolved); 75 pages in the complete book.

## D. Outside sources pointed to
- Uncovering Cicada wiki pages listed above.
- cicada3301.boards.net (mortlach's tool threads, 2016–2019; Google n-gram cribbing; red-rune key search).
- Etherpad https://etherpad.wikimedia.org/p/cicada ; titanpad vFCy7T5p0O (dead service).
- CICKADA shiny tool https://ether8unny.shinyapps.io/cickada/
- GitHub: rtkd/iddqd, Taiiwo/cicada, r4nd0mD3v3l0p3r/LiberPrimusSolver, scream314/cicada3301, pnotisdev/cicada3301 (keystream library 1,439 streams, registry), wazar/cicada3301 & Dukotah/cicada3301, RiskAverseTech/cicada-ioc, Be5haram/CICADA2K16 RuneSolver.py, mortlach Key_search scripts, relikd LiberPrayground (https://relikd.github.io/LiberPrayground/ — IoC tooling).
- CicadaSolvers Discord (cited by DEF CON 31 talk "Cracking Cicada 3301", https://forum.defcon.org/node/246097).
- Connor Tumbleson blog 2024-12-23 (solve write-up of earlier pages, no unsolved-page content).

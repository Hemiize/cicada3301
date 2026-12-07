# susurr.app/cicada research record: map and comparison with our ledger

Written 2026-12-07 from the files in `downloads/susurr_cicada/` only (no network). Read-and-summarise work; no cipher attack was run. Record ids are quoted exactly as in `data_ledger.json`. "Ours" means the memory file `cicada3301.md`, the vault note `Projects/cicada3301/cicada3301 Liber Primus Analysis` and the scripts in `src/`.

Missing for verification: the record links each entry to evidence files (RESULT.md, PREREG.md, JSON receipts, scripts under `evidence/2026-09-campaign/...`). None of them is in the download, so every number below is their reported number, not one we re-derived.

Prompt-injection check: no text in the 12 files asks a reader or AI agent to run, fetch or post anything. The words "AI" and "Claude" appear only descriptively (for example "Readers are informed AI agents" in a cropping-review entry, and record ids `CLAUDE-...` for entries written by a Claude peer). Nothing was acted on.

## 1. What the record is

- `data_ledger.json`: 970 entries (`total` 970; generated 2026-10-31). Dated entries run from 2026-08-17 to 2026-10-30 (944 dated: 130 in August, 380 in September, 434 in October); 26 older backlog rows (`A-02`, `B-01` ... `J-01`) carry no date.
- Sources: `codex` 693, `rounds` 171, `peer` 79, `local` 27. The `CLAUDE-...` ids are the "peer" campaign (a Claude model working alongside a Codex loop); `T0xxx` are Codex tasks; `R..`, `B-..`, `D-..`, `G-..` are older round/backlog rows; `LOCAL-...` are local rounds.
- Branches (topic): method 155, keystream 150, provenance 126, labyrinth (27x27 map) 109, ciphertext 105, source 92, support 67, art 66, base60 47, external 29, geometry 14, map 6, site 3, other 1.
- Outcome (`verdict`): audit 298, measured 231, negative 226, instrument 95, inconclusive 46, refuted 31, open 25, no_progress 15, progress 3.
- Work status (`status_review`, task T0691, 2026-10-19): complete 937, partial 15, blocked 12, superseded 5, planned 1.
- The three "progress" verdicts are `CLAUDE-2026-09-12-VOLUME4` (map continuity principle beats a null), `CLAUDE-2026-09-11-D5-MECHANISM` (the five-apart signal is repeated n-grams) and `CLAUDE-2026-09-11-BASE60-IMAGE-AUDIT` (three corrected bytes). None is a plaintext.
- What "No new plaintext claimed" rests on: (a) T0691's status review, which reconciles all 965 prior records and states "The puzzle remains unsolved"; (b) 349 entries say in their result, coverage or body that no new or confirmed plaintext was produced; (c) `current.json` and `archive.json` carry `status: best_guess`, `decryptionVerified: false`, `historicalDecryption: false`. Caution: `current.json` also holds a long `fullText` ("... THE END OF THE PATH IS NEAR. I CAN SEE THE WAY ...") built on the 27x27 grid with 276 of 729 cells used and 39 conflicts. It is labelled best guess and is not a decryption; it should not be read as one.

## 2. Attacks and measurements by family

Their standard protocol (`data_methods.json`): planted positive control first, null bar on signal-free data, family-wise correction, stated coverage. English scorer: English about -4.1, gate -5.5, random -7.3 per rune. Keystream searches use a drift-tolerant beam with "anti-repeat" skips (plants: keyskip, skip-by-two, rewrite, coin, calibrated to 0.81 doublet suppression).

| Family | What was run, size | Control | Outcome | Ids |
|---|---|---|---|---|
| Lehmer generators | Both full cycles of 16807 (minstd) and pgf 69621: 2 x 2,147,483,646 phases x 16 variants x 20 starts | 3 plants at random phases recovered rank 1 | 0 candidates, best -5.94 | `CLAUDE-2026-09-09-LEHMER-FULL-CYCLE`, `CLAUDE-2026-09-09-GS-RAND-DEFAULT` (112,640 decodes) |
| Seeded 32-bit PRNGs | 12 families (glibc, Perl drand48, pdfTeX, MSVC, MT19937, Python 3, Java), every 32-bit seed: 47,513,075,712 seeds, 1,977,188 decodes | 4 plants; the control caught a key-index bug | 0 candidates, best -5.90 to -6.07 (noise band) | `CLAUDE-2026-09-10-SEEDED-32BIT-SKIPAWARE`, `R16-PRNG` (PHP, .NET, ISAAC, BBS, LFSR, Geffe: 52,556 decodes), `R27-CPORT-MT32-FULLSWEEP` (stopped, incomplete) |
| Physical pads | Marsaglia 1995 CD-ROM: 768 units, 17,697,721,600 offsets | 3 plants rank 1 | 0 candidates | `CLAUDE-2026-09-11-MARSAGLIA-FULL` |
| Running keys | 107 historical texts x 2 directions: 95,934,080 offsets; Urizen, Blake poems/Songs, Ra Contact 1-2: 3,145,716 offsets; Cicada's own texts (LP1 plaintext, koans, PGP messages, solved pages) | plants inside the same texts | 0 candidates in all | `CLAUDE-2026-09-11-RUNNINGKEY-ALLOFFSETS`, `CLAUDE-2026-09-12-NAMED-TEXTS`, `CLAUDE-2026-10-01-OWN-TEXTS-RUNNINGKEY`, `R26-B-KEYTEXT-RUNNINGKEY-SKIPAWARE`; page-confined restarts partial: T0394, T0395; book-key control failure T0412/T0432 |
| Periodic / Vigenere, monoalphabetic | Periodic substitution at fixed clocks; all 812 affine maps and Atbash/Albam/Achbi/Atbah on 55 pages; seven page regions; short periodic keys from artwork captions | yes | negative | T0183, `CLAUDE-2026-09-14-MONOALPHABETIC`, `CLAUDE-2026-09-14-PAGE-REGIONS` (982 tests), `LOCAL-R34-AETHEREAL`, `LOCAL-R32-HOOKER-HEADER-Q7`, `LOCAL-R29-ICHNEUMON3` |
| Autokey / ciphertext feedback | Previous printed word as key; feedback coefficient sweep (5,073 coefficient sets x 2 seeds x 2 signs, 57 pages); all feedback constants 8,089,840 tuples; exact frequency bound for substitutions driven by the previous cipher rune | yes | negative; T0538 bound: most frequent plaintext symbol at most 5.534 %, IoC at most 1.082 | `CLAUDE-2026-09-09-PREVWORD-AUTOKEY`, `CLAUDE-2026-09-13-D04-FEEDBACK`, T0392, T0393, T0538, `R12-C1`, `A-03` (haplography cannot explain doublets) |
| Prime chains / totient streams | Direct-prime streams under any fixed alphabet permutation, permutation-invariant IoC: 1,799,820 variants (9 sections, prime offsets 0-99,999, both clocks); 77,642 direct-sequence variants | 4 planted permuted ciphers recovered | 0 hits; max IoC 1.162 vs bar 1.30 | T0690, T0689 |
| Per-word "odometer" walk (five-offset, one-escape; the model proposed for both the doublets and the five-apart signal) | Continuous whole stream: 1,215 alphabet classes x 21,196 schedules x 29 x 29 starts = 43,316,781,480 canonical tuples (both word conventions) | 8 full-length plants survive; 3 implementations | 0 feasible tuples continuous. Section reset: 5,238 feasible tuples (T0419), decoded 26,190 times, 0 crossings of -4.5 (T0430, but that bar kept only 2 of 8 controls). One key shared by all ten sections: none (T0433, T0435, 9,545,350 dial records) | T0387-T0390, T0419, T0430, T0433, T0435, T0472 |
| Per-word order-5 alphabet walk C[j]=b(g^j(P[j])) | Exact word-by-word compatibility, g of order 5, no cutoff, one book lexicon | 117,188 encryption witnesses | 1,424,864 of 1,587,511 length-compatible choices remain (79.29 % of long words): almost no filtering power | T0543 |
| Transposition / geometric routes | Wrapped curve sweeps (432 readings), compact 115x115 grid with swapped axes (144 readings), quadratic page addresses mod 58 (195,112 triples) | reviewed windows | no coherent plaintext; quadratic page permutations reduce to affine | T0514, T0515, T0500 |
| Hill, Trifid, Gromark, homophonic | Printed matrices as section-local Hill maps; Gromark and Trifid audits; homophonic 29 -> k (12-26) annealing | yes | negative or scope-limited | `LOCAL-R31-HILL4`, T0075, T0061, T0084, T0086, `CLAUDE-2026-09-13-D03-HOMOPHONIC`, `D-03` |
| Image / geometry keys | 149 entries matching image terms, mostly audits of the Blake collage (1033.jpg), OutGuess payloads, curve constructions; 360 stored curves | detector controls; two failed gates | no key; T0315/T0323 classifiers fail their gates | lessons 10-13; T0302, T0303, T0576, T0583 |
| 27x27 map | See section 3 | | | T0693 and 24 more |
| Cribs / openings | Nine known section openings (T0441) at 40 fixed positions against raw16807, raw69621 and division16807 generators with all 116 affine labels, forward and inverse; heading SECUENDI RATIO; Discord crib AN INTELLIGENT MAN on the spirals header | planted 12-rune states recovered (T0437, T0438) | 0 compatible states everywhere | T0440-T0442, T0444, T0447, T0451, T0454, `CLAUDE-2026-09-16-SPIRALS-CRIB` |
| Word-length and sentence skeletons | 55 pages against 111 texts (40 shuffles each); 175 sentence rune-count spans against 477,859 sentences of 85 texts (survives word reordering inside sentences) | method finds runs of 11-16 on LP1 | no page or sentence run beyond shuffles | `CLAUDE-2026-09-12-WORD-SKELETON`, `CLAUDE-2026-10-01-SENTENCE-SKELETON` |
| Doublet statistics | See section 4 | | | |
| Five-apart signal (our "echo") | Mechanism, period-5 reading, closure, clean nulls, leak simulation, cross-word "frame" | see section 4 | real but weak; mechanism open | `CLAUDE-2026-09-11-D5-MECHANISM`, `-D5-PERIOD-REFUTED`, `-09-12-D5-CLOSURE`, `-10-01-D5-CLEAN-NULL`, `-D5-LEAK-SIM`, `-D5-FRAME` |
| Shared key / depth | Shared-support model (period 8 or 13 at 83 single-rune words) by SAT: all 3,276 support sets excluded with checked proofs; one alphabet/schedule across sections (T0433, T0435) | DRAT proofs | excluded within the fixed model | `CLAUDE-2026-09-11-SUPPORT-COMPLETE`, T0275, T0262 |
| Repeat spacing | 86 adjacent-repeat events, minimum spacing 6, against the odometer's necessary phase rules | 105,980 schedules, 512 plants | passes; the gap-5 closure rule has 0 applicable cases, so the pass is vacuous | T0434 |
| Phase recovery | Repairing a Lehmer-style decoder whose true phase fell out of the Top-32 after a key skip | 3 known texts, then 16 fresh windows | see section 4 | T0427-T0431, T0436 |
| Other statistics | Context models order 0-8 against 1,000 matched controls (no compressibility dip, family-wise p 0.94); line-initial runes (typesetting); line-prime sums; DJU-BEI phrase | yes | negative / typographic | `CLAUDE-2026-09-13-D02-CONTEXT-MODEL`, `C-02`, `LOCAL-R30-LINEPRIME`, `LOCAL-R39-DJUBEI-PHRASE` |
| Base-60 block (pages 49-51) | Image audit of the 256-token payload; base 59/60 consumers, hash, byte reuse, spatial tests | image witnesses | transcription settled, consumer not selected | `CLAUDE-2026-09-11-BASE60-IMAGE-AUDIT`, `CLAUDE-2026-09-12-BASE-ALPHABETS`, T0038, T0041 |

## 3. The 27x27 map theory

Claim (GitHub repo 2retooz270703, last audited commit 3f538c7, task T0693): the 729 runes of LP2 pages 0-2 (our section 7, also 729 runes) are written 27 per row into a square. Three-rune "nodes" compile into a key (a, phi(b), c); a Moebius-derived phase picks which rune of the key comes first; the key is subtracted mod 29 from a selected straight run of cells; totient arithmetic and mirror structures are read as moves to the next node.

Reproduced: the arithmetic. T0693 replays all 86 rune calculations in 28 selected blocks and all 27 conditional transitions; T0201 confirms the 729 cells are the public transcription (262 + 266 + 201 runes); Volume 4's continuity principle beats a null (next node shares a cell with the last read in 7 of 10 transitions against 1.5; `CLAUDE-2026-09-12-VOLUME4`). The selected route reads "AS I GO, THE WEATHER TURNS COLD. I MAY CRY NOW. THE IDEA OF THE END IS DEATH. SEE YOU SOON, THEN. THE KEY IS TO GO TO THE EAST OF THE MAP." (33 words, 86 rune outputs, 79 distinct cells).

Fails: the route is chosen, not derived. No rule fixes node, transform (direct key or totient), start, direction and length:
- 28,560 fully specified route rules: best covers 3 of 6 transitions, reached by 14.5 % of shuffled pairings (`CLAUDE-2026-09-11-RULESPACE-CENSUS`); 1,176 stopping rules: best 4 of 6, shuffled grids reach that in 29 of 200 (T0271, T0223, T0227 refute the stop rules).
- At each junction 23-149 English readings are admissible, and random keys give as many; after END 44 English fragments against 50.2 by chance (pilgrim test).
- Volume 5 breaks continuity (7 of 12), Volume 8 reads YOU north-west and YES north-east from the same cell; signature rule keeps the author's choice 0 of 10 times.
- After THEN: 12,512 states (16 nodes, 12 keys, 782 reads of 2-7 runes, 8,023 different outputs); the newer axis/direction rules still leave 316 states and 169 words (T0688). The heading recipe that selects MAP was formulated after the word search (T0693).
- The numerical "fingerprint" (sum 233, COLD = 51, ...) is exact but the battery was assembled after reading the claims.

Verdict: the theory rests on free choices at every step (which node, which transform, phase convention, read direction, stop). It only ever touches pages 0-2. No stage produces checkable plaintext on the unsolved pages that was predicted before it was read; their own record says "No confirmed new plaintext". Not worth our time beyond noting it.

## 4. Doubles, sharedKey, repeatSpacing, phaseRecovery, bookControls

- **Doubles:** 86 adjacent equal runes in 12,955 pairs of the 12,956-rune stream (0.664 %), 63 inside words, all 86 confirmed on image crops (T0689). Rate 0.66 % against 3.45 %, about 81 % suppression (`L7-C-HEADLINE-STATS`, `R12-D2`). Their anti-repeat constructions (key skip etc. at 0.81 suppression) reproduce the lag-1 deficit (`CLAUDE-2026-09-11-D5-MECHANISM`). The doublets do not mark one plaintext rune: only EA has the right rate (84.8 expected against 86) but EA's word positions do not fit (`CLAUDE-2026-10-01-DOUBLET-MARKER-RUNE`, refuted); doublets surviving only where the plaintext doubles are excluded (12 of 63 at word positions 0-1, `CLAUDE-2026-10-01-PLAINTEXT-DOUBLE-SURVIVORS`); no enrichment at paragraph ends (`CLAUDE-2026-09-12-PARAGRAPH-DOUBLETS`); haplography bound 26 merges against 93 needed (`A-03`); 29 null-rune profiles beat nothing (T0689). Roadmap `NEXT-DOUBLET-MECHANISM` stays partial: no mechanism identified.
- **Five-apart signal (inside words):** 102 equal runes in 2,073 pairs at distance 5 (2,928-word layout; 104 under the joined-page mask), 9 repeated digraphs. Clean nulls: z 3.6-3.8 single, 5.9-6.1 digraphs; not established under their pre-registered max-z rule, significant under min-p (`CLAUDE-2026-10-01-D5-CLEAN-NULL`). A per-word re-based period-5 leak at strength 0.6 reproduces the count and the nine multi-hit words, but 9 digraphs only 5.2 % of the time (`-D5-LEAK-SIM`). Across the whole stream a ten-rune "frame" (C[i]=C[i+5] and C[i+4]=C[i+9]) occurs 28 times against 15.4, 27 of them across a word break; single-test p 0.002-0.003, family-wise 0.017-0.025, not established (`-D5-FRAME`). Distance 6 is a deficit (31 pairs; z -1.96).
- **sharedKey (T0435):** 9,545,350 dial records. Of the 570 (default) and 565 (joined) alphabet/schedule pairs that fit section 8, none fits section 2 at any initial dials; sections 5, 6, 7 reject all. Common survivors 0. Scope: only the fixed odometer family.
- **repeatSpacing (T0434):** 22 section/continuous records pass the necessary phase constraints; 86 repeat events; minimum spacing 6; 0 gap-5 closure opportunities, so the test could not fail. No exclusion.
- **phaseRecovery (T0429, T0431):** a decoder repair for the Lehmer-style key-skip search. Three known control texts went from 57, 61, 57 of 64 runes to 64/64 after local refinement (T0431), but the rule was designed with the outcomes known. On 16 fresh windows (T0436, `freshPhase`) 15 of 16 pass, case 11 recovers 4/64: gate CONTROL_FAILURE. This is about their instrument, not about the book.
- **bookControls (T0412):** 107 historical pads, 6,300,160 candidate decodes on 16 planted known texts: the intended plaintext wins in 11 of 16 whole pages, 12 of 16 with suffixes; all-cases gate fails. T0432 shows the five misses are exact key/plaintext role swaps (P = aC + bK + d and K = -abC + bP - bd both re-encrypt). Lesson: a good English score cannot tell key from plaintext in a book-on-book cipher.
- **section (T0390/T0419/T0430):** 43,316,781,480 tuples, 5,238 section-reset survivors, 26,190 decodes, 0 crossings; `controlRetention [2, 8]` = the -4.5 bar kept only 2 of 8 synthetic English controls, so this negative is weak.

## 5. Lessons and roadmap

Lessons (`data_lessons.json`, 13 items): the doublet deficit is robust, the five-apart excess is a weaker open lead; exhausting a cycle closes one generator model only; seed coverage is not generator universality; running-key negatives do not cover other roles of the same book; a map rule must pick the whole next state; exclusions need retained proof chains; the base-60 transcription is stable but its consumer unknown; failed controls stop image interpretations; an artwork match is not a source-file match.

Roadmap: 474 items, 444 done, 20 partial, 9 blocked, 1 planned. Open items they consider worth doing:
- `NEXT-DOUBLET-MECHANISM` (partial): a specified mechanism for the doublet deficit.
- `NEXT-QUAGMIRE-ODOMETER` (partial): the per-word walk; continuous family closed, separate section keys still open (T0472 survivors).
- `NEXT-PAGE-CONFINED` (partial): running keys restarted on every page and decoded at page length (16/16 controls pass, T0394).
- `NEXT-LETTER-ORTHOGRAPHY` (planned): prefilter for plaintext spelled letter by letter (digraph runes as two runes); their prefilter keeps only 0.81 of true windows then.
- `NEXT-C2-TEN-TEXTS` (partial): ten mysticism texts whose downloads were HTML.
- `NEXT-MAP-INDEPENDENT-SELECTION` (blocked), Blake pointer/collage items (blocked), `NEXT-MOBIUS-EVIDENCE` (blocked: missing evidence package), `NEXT-DWH-INPUT-COVERAGE` (partial).
- Crosswalk (`data_crosswalk.json`): 25 older open groups; 5 closed by later work, 3 historical, 17 need a source (e.g. E07 general two-disk/Quagmire search, E08 quote/apostrophe constraints, E12 oak/DJU-BEI relation, E24 broad families left open).

## 6. Comparison with our ledger

(a) Tried by both

| Topic | Theirs | Ours |
|---|---|---|
| Doublet deficit, 86 doubles, ~81 % suppression | T0689, `L7-C-HEADLINE-STATS` | memory "flat counts, doubles deficit"; vault "Cipher-family fingerprint" |
| Doubles do not mark EA / one plaintext rune | `CLAUDE-2026-10-01-DOUBLET-MARKER-RUNE` | vault "EA lead", `double_trigger.py` |
| Five-apart echo inside words, 9 digraphs | `CLAUDE-2026-10-01-D5-CLEAN-NULL`, `-D5-LEAK-SIM` | vault Round 12/14, `echo_profile.py`, `lag5_matched.py` |
| Previous-word key | `CLAUDE-2026-09-09-PREVWORD-AUTOKEY` | vault Round 12 "Word-level keys", memory "previous-word keys" |
| Ciphertext feedback with any table | T0538, `R12-C1`, D-04 | `context_scan.py`, vault Round 9 (Wheatstone, previous 1-2 runes) |
| PRNG seeds (glibc, MSVC, MT, Java) | `CLAUDE-2026-09-10-SEEDED-32BIT-SKIPAWARE` (all 2^32) | `prng_attack.py`, `pyseed_attack.py` (partial seed ranges) |
| Running keys: Blake Songs, solved plaintext, LP texts | `CLAUDE-2026-09-12-NAMED-TEXTS`, `-10-01-OWN-TEXTS-RUNNINGKEY` | vault "Attacks tried" (solved plaintext as key), Round 14 books as keys |
| Word-length skeleton against texts | `CLAUDE-2026-09-12-WORD-SKELETON` | `wordlen_match.py`, `length_match.py` |
| Last word of a sentence not long (word order) | `CLAUDE-2026-10-01-SENTENCE-SKELETON` (aldegonde) | `clause_end.py`, vault "Word order in the layout" |
| Affine / Atbash per page | `CLAUDE-2026-09-14-MONOALPHABETIC` | vault "Locally affine encryption", Round 14 affine per section |
| Hill | `LOCAL-R31-HILL4`, T0075 | `hill_rows.py` |
| Quagmire / per-word five-alphabet walk | T0387-T0390, T0543 | `quag5.py`, `perm_step_climb.py`, `two_stepper.py` |
| Base-60 block as key | T0038, T0041 | `b60_key_attack.py` |
| OutGuess payloads | T0576 | `blob_wordkey.py`, `blob_key_attack.py` |
| Line starts are typesetting | `C-02` | memory Round 13 |
| D-J-U B-E-I repeat | `LOCAL-R39-DJUBEI-PHRASE`, crosswalk E12 | memory, vault "outside material" |
| Small Fibonacci / prime streams | T0689, T0690 | vault "Attacks tried", `modgen_attack.py` |

(b) Tried by them, not found in our ledger

- Full-cycle Lehmer 16807 and 69621 (`CLAUDE-2026-09-09-LEHMER-FULL-CYCLE`); ours covers only primes 67-1,097 and 3299/3301/3307 (`modgen_attack.py`).
- Every 32-bit seed of 12 generator families incl. Perl drand48 and pdfTeX (`CLAUDE-2026-09-10-SEEDED-32BIT-SKIPAWARE`).
- Marsaglia CD-ROM as pad (`CLAUDE-2026-09-11-MARSAGLIA-FULL`); 107 historical running-key texts at every offset (`CLAUDE-2026-09-11-RUNNINGKEY-ALLOFFSETS`); Urizen and Ra Contact (`CLAUDE-2026-09-12-NAMED-TEXTS`).
- Exhaustive per-word odometer family, 43.3 billion tuples, and shared-key tests across sections (T0390, T0433, T0435).
- Exact per-word order-5 compatibility C[j]=b(g^j(P[j])) (T0543). Ours searched g by hill climb and found the search has no power ("general g untested").
- Sentence rune-count skeleton, robust to word reordering (`CLAUDE-2026-10-01-SENTENCE-SKELETON`).
- Cross-word ten-rune "frame" at separation 4 (`CLAUDE-2026-10-01-D5-FRAME`) and the leak-strength simulation (`-D5-LEAK-SIM`).
- Permutation-invariant IoC test of prime streams (T0690).
- Context-model compressibility orders 0-8 (`CLAUDE-2026-09-13-D02-CONTEXT-MODEL`).
- Homophonic 29 -> k annealing (`CLAUDE-2026-09-13-D03-HOMOPHONIC`); Gromark and Trifid audits (T0084, T0061).
- SAT-proved exclusion of the shared-support model (`CLAUDE-2026-09-11-SUPPORT-COMPLETE`).
- Image re-read of the base-60 tokens (`CLAUDE-2026-09-11-BASE60-IMAGE-AUDIT`) and of all 13,136 LP2 glyphs, 99.63 % agreement (`T1-05`).
- Book-key role ambiguity (T0432); 27x27 map theory (T0693 and others); Blake collage / curve geometry (lab stations, T0514, T0515).

(c) Ours, absent from theirs (each checked by searching all 970 entries and bodies)

- Five-apart echo split by the parity of the word's index sum (even-sum words 73 of 1,054 pairs, odd-sum none): no entry mentions index-sum parity; "parity" occurs only for page parity, bit parity and code parity. Absent.
- Alphabets shared place by place among nearby even-sum words: absent. Their nearest tests are whole-key sharing across sections (T0433, T0435), not place-wise sharing between nearby words.
- First-rune avoidance among odd-sum words of equal length (2 of 529 against 18.2): absent. Their "first rune" hits are line-initial typesetting (`C-02`) and word-initial doublet shares.
- Word-order tests: partly present. They have the last-word-not-long observation and the sentence skeleton (`CLAUDE-2026-10-01-SENTENCE-SKELETON`) and a word-shuffle refit for the map (T0528). Our measured order scale (unread 0.00, read 0.5-0.6, English 1.0), 137 excluded reading orders and the quote-mark spacing result are absent (their crosswalk E08 lists quote/apostrophe evidence as still needing a source).
- Lag-6 law c_i = 24 - 2 c_(i-6) inside words (80 of 1,290, z +5.42, `lag6_law.py`): absent. They only note that distance 6 is a deficit of equal runes (31 pairs, `-D5-LEAK-SIM`, `-D5-CLOSURE`).
- Also absent: our general argument that no additive key independent of the text can give the deficit (`deconv.py`); the single-English-running-key IoC exclusion (vault "Ruled out"); the isomorph scan; the EA multiplying-step chain idea as a mechanism (they test EA only as a marker); OEIS at scale (278,885 sequences; they have no OEIS run).

## 7. Five most useful things for us

1. **Exact per-word order-5 compatibility (T0543)**: a decision procedure for C[j]=b(g^j(P[j])) with g of order 5, with no search cutoff. Our `perm_step_*` search had no power, so "general g" is still untested for us. Their result also tells us lexicon filtering under that model keeps 79 % of long words, so a dictionary attack on it will not narrow much: worth knowing before building one. Not covered by us.
2. **Base-60 byte corrections** (`CLAUDE-2026-09-11-BASE60-IMAGE-AUDIT`): bytes 45, 50, 246 should be 1l (107), 0l (47), 3I (198). Our `b60_key_attack.py` uses 1L (81), 0L (21), 3i (224). Cheap to fix and re-run with the corrected block. Not covered.
3. **Cross-word "frame" test** (`CLAUDE-2026-10-01-D5-FRAME`): E_4 = 28 against 15.4, 27 crossing word breaks. Reproducing it on our index and splitting it by word-sum parity is cheap and directly tests our parity lead (our echo "not across a word break" claim would be challenged). Not covered.
4. **Sentence rune-count skeleton** (`CLAUDE-2026-10-01-SENTENCE-SKELETON`): a known-text test that survives words reordered inside sentences, which is exactly our current word-order reading. We have Emerson, Mabinogion, Blake and Liber AL locally; running it costs minutes. Not covered.
5. **Negatives that save work**: full 2^31 Lehmer cycles, all 2^32 seeds of 12 PRNGs, the Marsaglia disc and 107 running-key texts with skip-aware decoding and plants (ids in 6b). Also the book-key role swap (T0432): if we ever get a book-on-book hit, check the role swap before believing it. We should not repeat these searches.

## 8. Numbers that disagree with ours

- **Base-60 block:** three bytes differ (see 7.2). Ours follows the transcription; theirs is from the page images.
- **Doubles model:** they treat key skip at 0.81 suppression as reproducing the lag-1 deficit (`-D5-MECHANISM`). Our memory says a pure "skip to the next key element" leaves about 15 doubles, not 86. Not a conflict in counts: theirs is a soft rule (a would-be double kept 18.6 % of the time). Worth stating which model each claim uses.
- **Cross-word five-apart:** they report the cross-word distance-5 rate at chance (3.40 %) but a cross-word frame excess at single-test p 0.002 (`-D5-FRAME`); our note says the echo is absent across word breaks. Not determined whether the frame survives on our index.
- **Layout counts:** their default layout has 2,928 words (page-flushed) and gives 102 of 2,073 at distance 5; under their joined-page mask they get 104, matching our 104 of 2,105 with 2,896 words. Their 465 two-rune words belong to the 2,928-word layout; ours is 15.5 % of 2,896 (about 449). Not a real disagreement, but numbers must be compared by layout.
- **Sections:** they use ten sections (labels 0-9; T0690 says nine); we use nine (sections 7-15, section 10 being 9 runes). Where the extra boundary sits is not determined from these files.
- **Transcription size:** they cite 13,136 LP2 runes (all 58 pages incl. solved 56-57) and 12,956 for the unsolved body; ours 12,956. Agree.
- Everything else checked agrees: 86 doubles, 63 inside words and 23 across breaks, 9 repeated digraphs at distance 5, distance 6 low (their 31 pairs, ours 2.48 % of 1,290), strongest echo in ten-rune words, known reference text 2,977 runes.

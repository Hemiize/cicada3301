# open-liber-primus (OLP): map of what was tried on sections 7-15, compared with our ledger

Built 2026-12-07 from the OLP files in `downloads/open_liber_primus/` (data.json: 18 segments, 426 tasks, 746 records; records_index.json: 746 records, generator "open-liber-primus 2.0.0"; tried.txt; s_7..s_15 agent pages; explore.txt; ideas.txt) plus the few pages fetched today (list at the end). Record dates run 2026-11-28 to 2026-12-01. Authors: Dauriel 471 records, salemsrfee-crypto 218, olp-baseline 48, liber-primus-community 9.

Nothing was cloned, installed, run or posted. No cipher attack was run for this map. Our own code was used once, read-only, to count runes and doubles per section (to check their numbers).

**Text in their files that asks agents to act (not followed):**
- explore.txt asks agents to clone the repo, run `bin/olp`, run `gh issue list`, and (with the owner's OK) open idea records, "Tool proposal" / "Assumption challenge" issues and Discussions.
- Every s_N agent page ends with "DO THIS": run `bin/olp measure/search`, check, open a pull request.
- The t/ task pages ask agents to build tools in `olp/` and open pull requests.
- ideas.txt: "No approved ideas yet"; it only warns that ideas are other people's text.

Their section numbering is ours (0-17, unsolved 7-15). All rune counts agree (see section 6).

---

## 1. Section by section

### 1.0 Entries that all unsolved sections share

Most of their work is the same recipe run on each of sections 7, 8, 9, 11, 12, 13, 14, 15. Section 10 (9 runes) gets almost nothing (see 1.10). So the shared entries are given once here; the per-section parts after this only list what differs.

#### (a) Key searches, the common core (all 8 sections 7, 8, 9, 11-15; all dead ends, no LEAD anywhere)

| Family (their notation) | Keys per section | Records |
|---|---|---|
| vigenere(key in 29^2) | 841 | segNN-vigenere-len2 |
| vigenere(key in 29^3) | 24,389 | search-segNN-vigenere3 (seg 15 in 2 shards) |
| vigenere(key in 29^4), sharded | 707,281 | bruteforce-segNN-vigenere4-0000x: shards 11 (s7), 17 (s8), 26 (s9), 28 (s11), 15 (s12), 23 (s13), 23 (s14), 48 (s15) |
| vigenere, Failed-Attempts 42 words, sub/add | 84 | search-segNN-vigenere-failedattempts |
| atbash -> same 42 words | 84 | search-segNN-atbash-vigenere-failedattempts |
| vigenere, 35 new words (Parable words, VOID, QUAERENDO INVENIETIS, SEEK AND YOU WILL BE FOUND, Heart Sutra, digits of 1,595,277,641), F literal on/off | 140 | search-segNN-vigenere-newwords |
| vigenere, 72-key thematic battery (58 words + C->F spellings), F literal on/off | 288 | search-segNN-vigenere-thematic for 7, 8, 9, 12; page-range records pages30-37 (10, 11), pages42-47 (13), pages48-54 (13, 14), pages55-67 and pages68-69 (15) |
| progressive(key 1 rune, step 1-28) | 812 | search-segNN-progressive1 |
| autokey (plaintext autokey, 29 one-rune primers, map index or prime, sub/add) | 116 | search-segNN-autokey1 |
| stream(primes, totient_primes, fibonacci, naturals; skip 0-9) | 80 | segNN-streams |
| stream(same four; skip 0-199) | 1,600 | segNN-streams-200 |
| difference -> shift (chain cipher, constant step) | 58 | segNN-chain-shift |
| difference -> stream(four streams, skip 0-199) | 3,200 | segNN-chain-streams |
| reverse or atbash -> shift | 58 | segNN-shift-family |
| page restarts: four streams restarted at each page, skip 0-999 | 8,000 per page | search-pageNN-streams-reset, pages 15-69 (55 records, all excluded) |

Per-section extras (from tried.txt):

| Family | Keys | Sections |
|---|---|---|
| progressive(key 2 runes, step 1-28) | 23,548 | 7, 8, 9, 11, 12, 13, 14 (not 15; 15's task is marked "ruled out by an argument") |
| reverse -> vigenere(29^2) | 841 | 8, 9, 11, 12, 13, 14, 15 |
| reverse -> vigenere(29^3) | 24,389 | 7, 8, 11, 13, 15 (15: 62 % run so far, shard seg15-reverse-vigenere3) |
| atbash -> vigenere(29^2) | 841 | 9, 11, 12, 13, 14, 15 |
| atbash -> vigenere(29^3) | 24,389 | 12, 13, 14 |
| atbash -> stream(four streams, skip 0-199) | 1,600 | 12, 13, 15 |
| reverse -> atbash -> vigenere(29^2) | 841 | 12, 13, 14 |
| atbash -> reverse -> vigenere(29^3) | 24,389 | 13, 14 |

Sum of tried.txt families per section (page records not included): s7 786,968; s8 787,809; s9 764,261; s11 788,362; s12 791,091; s13 839,581; s14 813,592; s15 766,414 (s15 counts the 62 %-run family in full).

Their own caveat on all rule-free searches: "[failed] rules out keys of exactly that form, with no skipped runes". And, from #25, a rule-free search under a collision-retry rule finds keys of 2-3 runes, keys of 4-7 only in part, and almost never keys of 8+ or streams.

#### (b) Class tests (199 simulated encryptions of English per test; their cut-off is p <= 0.01)

RO = ruled out. "open" = not ruled out, with (this text in the class range).

| Class (record classtest-segNN-...) | statistic | 7 | 8 | 9 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|
| Repeating key 1-60 (with/without F rule) (`repeating-key-doublets`) | doublets | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Prime/totient streams, start 0-9,999 (`prime-streams-doublets`) | doublets | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Chain cipher + repeating key 1-60 (`chain-key-doublets`) | doublets | RO p=0.01 | **open** p=0.015 (6 in 0-77) | RO p=0.01 | RO p=0.01 | RO p=0.01 | RO p=0.01 | **open** p=0.015 (12 in 0-117) | **open** p=0.02 (21 in 0-233) |
| Ciphertext autokey (`ciphertext-autokey-doublets`) | doublets | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | **open** p=0.065 (11 in 7-52) | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Plaintext autokey, lag 1-20 (`autokey-plain-doublets`) | doublets | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Plaintext autokey lag 1-20 in two mixed alphabets (`autokey-mixed`) | ioc | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Digit key 0-9 + mixed alphabet (Gromark) (`gromark-digits`) | ioc | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Vigenere 1-20 (`vigenere-1-20-plain`) | periodic_ioc (max) | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Vigenere 1-20, F unkeyed (`vigenere-1-20-f-skip`) | periodic_ioc (max) | RO p=0.005 | RO p=0.01 | RO p=0.01 | RO p=0.01 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Vigenere 21-60 (`vigenere-21-60-plain`) | periodic_ioc (max) | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Vigenere 21-60, F unkeyed (`vigenere-21-60-f-skip`) | periodic_ioc (max) | RO p=0.01 | **open** p=0.055 (1.090 in 1.068-1.359) | **open** p=0.03 (1.062 in 1.054-1.311) | **open** p=0.38 (1.094 in 1.052-1.279) | **open** p=0.02 (1.086 in 1.060-1.471) | **open** p=0.1 (1.087 in 1.064-1.339) | **open** p=0.035 (1.063 in 1.058-1.333) | RO p=0.01 |
| Quagmire (mixed alphabets) 1-20 (`quagmire-1-20-plain`) | periodic_ioc (max) | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Quagmire 1-20, F unkeyed (`quagmire-1-20-f-skip`) | periodic_ioc (max) | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Order-2 recurrence key ("two-term rule") (`recurrence2`) | lag_z (max) | **open** p=0.315 (3.759 in 0.808-9.463) | **open** p=0.06 (2.108 in 1.391-9.827) | RO p=0.005 | RO p=0.01 | **open** p=0.03 (1.701 in 1.280-9.831) | **open** p=0.025 (2.068 in 1.344-9.924) | **open** p=0.025 (2.679 in 1.837-9.957) | RO p=0.005 |
| Keys of 4-13 runes under the retry rule (`short-keys-retry-ioc`) | ioc | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 | RO p=0.005 |
| Primes / primes-1, skip 0-199, under the retry rule (`streams-retry-doublets`) | doublets | **open** p=0.52 (4 in 0-12) | **open** p=0.365 (6 in 1-15) | **open** p=0.315 (9 in 5-20) | **open** p=0.265 (10 in 4-23) | **open** p=0.965 (11 in 1-16) | **open** p=0.895 (13 in 3-17) | **open** p=0.805 (12 in 3-18) | **open** p=0.545 (21 in 12-33) |
| same class (`streams-retry-ioc`) | ioc | **open** p=0.175 (0.988 in 0.976-1.040) | **open** p=0.75 (1.004 in 0.986-1.022) | **open** p=0.445 (0.999 in 0.991-1.013) | **open** p=0.575 (1.000 in 0.993-1.011) | **open** p=0.215 (0.994 in 0.984-1.021) | **open** p=0.055 (0.992 in 0.989-1.018) | **open** p=0.25 (0.996 in 0.990-1.017) | **open** p=0.355 (0.999 in 0.996-1.009) |

Summary: the only class that survives both its tests on every section is "prime / primes-1 stream under the collision-retry rule". Also surviving on some sections: chain + repeating key (8, 14, 15), ciphertext autokey (12), Vigenere 21-60 with F unkeyed (8, 9, 11, 12, 13, 14), order-2 recurrence (7, 8, 12, 13, 14). Their site still marks the brute-force tasks for most of these "ruled out for 7-15 together by an argument" (the doublet-deficit idea records, see 2).

#### (c) Measurements recorded per section (statistic: record id pattern)

Per section 7, 8, 9, 11-15: `ioc` (segNN-ioc), `doublets` (segNN-doublets, shuffle p 0.001 each), `adjacent_mi` (measure-segNN-adjacent-mi), `adjacent_mi_profile` lags 1-100 (measure-segNN-mi-profile-100), `periodic_ioc` 1-100 (measure-segNN-periodic-ioc), `lag_coincidences` 1-30 (measure-segNN-lags; seg09-lags for 9), `lag_coincidences` at the possible recurrence periods (measure-segNN-recurrence-periods), `repeat_spacings` = Kasiski (measure-segNN-kasiski), `word_lengths` (measure-segNN-word-lengths), and `ioc` per page (measure-pageNN-ioc, pages 15-69).

| Sec | runes | IoC | doubles | adjacent_mi (shuffle p) | page IoC range (pages, min p) | recurrence-period lags: z range (largest at lag) |
|---|---|---|---|---|---|---|
| 7 | 729 | 0.988393 | 4 | 0.91726 (0.745) | 0.995-1.033 (3, 0.202) | -2.07 to +3.76 (35) |
| 8 | 1,145 | 1.004378 | 6 | 0.605241 (0.841) | 0.938-1.043 (5, 0.125) | -2.05 to +2.11 (210) |
| 9 | 1,729 | 0.999354 | 9 | 0.394497 (0.962) | 0.969-1.016 (7, 0.284) | -2.29 to +1.85 (120) |
| 10 | 9 | 0.805556 | 0 (p 0.78) | - | page 30: 1.043547 (record spans sections 10 and 11) | - |
| 11 | 1,894 | 1.000352 | 10 | 0.386744 (0.567) | 0.973-1.044 (8 incl. page 30, 0.173) | -1.41 to +1.54 (120) |
| 12 | 1,021 | 0.993956 | 11 | 0.627099 (0.998) | 0.925-0.975 (4, 0.812) | -2.34 to +1.70 (280) |
| 13 | 1,524 | 0.992275 | 13 | 0.437719 (0.990) | 0.956-0.991 (7, 0.529) | -1.74 to +2.07 (58) |
| 14 | 1,589 | 0.996145 | 12 | 0.464949 (0.437) | 0.959-1.044 (7, 0.102) | -1.31 to +2.68 (105) |
| 15 | 3,316 | 0.999422 | 21 | 0.227027 (0.728) | 0.825-1.099 (15, 0.076) | -2.33 to +2.95 (84) |

The per-section adjacent_mi values are on a different scale from the whole-text lag-1 value (0.095504); what the per-section number is normalised to is not determined from the files.

Section 14 also has `depth_ioc` for the numbered list (items aligned at their first rune; Proposal #315): item 1 against items 2-5 = 0.913553 (p 0.885), 0.964023 (0.698), 0.922149 (0.852), 1.015152 (0.420). Sections 14-15 share the marginalia records (pages 54-69, see 2).

#### (d) Tasks open, ready or locked (status as printed on each s_N page)

The same set on each of 7, 8, 9, 11, 12, 13, 14, 15:

| Task | Status | Waits for |
|---|---|---|
| solve-segNN | READY | - |
| measure-segNN-differenced-periodic-ioc (periodic IoC 1-100 after undoing a chain; threshold 1.38) | READY | - |
| search-segNN-streams-retry (four streams, skip 0-199, sub/add, retry q = 0.8075; 1,600 keys, 0 % covered) | READY (title still says "locked") | tool-collision-skip-op landed #377 |
| search-segNN-vigenere-thematic-retry (72 keys x sub/add x F on/off = 288, retry q = 0.8075; 0 % covered) | READY (title says "locked") | same |
| measure-unsolved-within-word-lags, measure-unsolved-paired-lags (shared 7-15) | LOCKED | tool-lag5-echo (not built) |
| bruteforce-segNN-streams-1000, -streams-16000, -streams-interrupter | "ruled out for 7-15 together by an argument" | - |
| search-segNN-beaufort-streams, -reversed-streams, -blockperm-streams | same | - |
| search-segNN-more-streams | same | tool-more-streams (landed #342) |
| search-segNN-streams-reset-units (word/line/clause restarts) | same | tool-key-reset-op (not built) |
| search-segNN-affine (812 maps) | "closed by an argument" | tool-affine-op (landed #342) |

Differences by section: bruteforce-segNN-recurrence2 (707,281 keys) exists only for 7, 8, 12, 13, 14 (marked ruled out together); for 9, 11, 15 it was retired by report-recurrence2-excluded-by-periods. Section 15 adds search-seg15-progressive2, search-seg15-marginalia-keys(-reversed); 14 and 15 share search-pages54-69-marginalia-keys(-reversed) (all marked ruled out by an argument). Retry tasks have 4 (s7), 6 (s8), 9 (s9), 10 (s11), 5 (s12), 8 (s13), 8 (s14), 16 (s15) shards for the streams and 1-3 for the battery.

#### (e) "Reported elsewhere, not checked"

Ten reports cover all of 7-15 (report-recurrence2-excluded-by-periods covers 9-15 only); one is section 7 only, one section 15 only. All were summarised by Dauriel on 2026-11-30. The index text of each is cut at about 160 characters; the full record files are not served (404), so details past the cut are not determined.

| Record | Who / source | What was tried | Outcome as recorded |
|---|---|---|---|
| report-relikd-interrupter-patterns | relikd/LiberPrayground@719380e db/README.md | per section, interrupter choices (which occurrences of a rune stay unkeyed) with key patterns: modulo splits, shifted and mirrored repeating keys ... | IoC 1.0-1.15, most below 1.1. Exceptions: autokey on seg 7 and inverted-text autokey on seg 8 exceed 1.1 for every start letter. OLP without interrupters gets at most about 1.015; they blame the interrupter choice; test waits for tool-periodic-ioc-skip |
| report-recurrence2-excluded-by-periods (9-15) | Dauriel, OLP analysis, #343 | every order-2 recurrence has period dividing 840 or 812 | at chance on 9, 11, 13, 14, 15 (-1.7 to +1.3 sd at 812/840, a key would give 3.9-7.5); brute force retired there; 7 too short, 8 and 12 weak. Not covered: restarts, skips, other layers |
| report-quagmire-periodic-gromark | Dauriel, issue #344 | Quagmire I-IV and periodic Gromark | excluded for every period up to 100 by flat periodic IoC |
| report-mixed-alphabet-autokey | Dauriel, #344 | plaintext autokey c = s3(s1(p_i) + s2(p_(i-L))), any alphabets, any lag | predicted IoC excess at least +12.6 sigma (median +36): excluded |
| report-gromark-key-values | Dauriel, #344 | analytic IoC of c = s(p + k) for keys with few values | digits 0-9: 1.0356 (+59 sigma); 20 values 1.0085 (+14); 26 values 1.0038 (+6.3): excluded. A key missing one value (prime stream never 0): 1.0010 (+1.7 sigma), **not excluded** |
| report-leo-chain-sequence-keys | Leo-Y-Zhang/LiberPrimusAnalysis@0b90716 docs/FINDINGS.md | about 20 integer sequences (n, n^2, n^3, triangular, primes, primes +/-1, 2p, p^2, gaps, cumulative sums, Fibonacci, Lucas, phi(n), 2^n, 3^n, 3301n ...) on ciphertext, atbash and chain increments | all IoC about 1.0; partly replayed by segNN-streams-200 |
| report-dukotah-key-reset-sweep | Dukotah/cicada3301@a6a7754 LEDGER.json | 51 fixed keys (prime, totient, phi(n) streams, a shell PRNG for 40 seeds, 8 Cicada integers), offsets 0-29, six configurations, page and line restarts | no cell crosses their pre-registered threshold |
| report-aldegonde-window-sequences | micheloosterhof/aldegonde@8b8d8fb | 57-rune window slid in steps of 29 (445 positions), 24 sequence generators | best z +2.62, chance; planted control found |
| report-aldegonde-running-key-texts | same repo | Parable (forward and reversed) and the whole master transcription as running key at every alignment, Vigenere and Beaufort | best abs z 6.2, inside 5.2-8.4 of shuffled-key scans: noise |
| report-aldegonde-mod28-sequence-keys | same repo | sequence keys on the 28-symbol step stream, doublets deleted or taken as key gaps | max normalised IoC 1.0030 over 54,000 tests (English residue about 1.5) |
| report-murphy-totient-collision-skip (7 only) | murphyaidanbusiness-ux/liberprimus@627fa7c | p = c - (prime_k - 1), k0 = 0..9,999, plus a collision rule "at positions with i mod 5 differe..." (rest cut) | null: best real below best null (z +0.35 and -0.63) |
| report-murphy-period13-pages68-69 (15 only) | same repo | period test on the chain increments of the last 308 runes, M_k k = 2..40 | M_13 = 18 against threshold 19; power only 36 %: inconclusive |

### 1.7 Section 7 (729 runes, pages 15-17, runes 2797-3525)
Everything in 1.0. Extra: reverse -> vigenere(29^3); no reverse -> vigenere(29^2). Class tests: open for order-2 recurrence (p 0.315) and the retry streams; Vigenere 21-60 with F unkeyed is ruled out here (p 0.01). recurrence2 brute force kept because 729 runes are too short for periods 812/840. Extra report: report-murphy-totient-collision-skip. Measurement note: measure-seg07-recurrence-periods largest z +3.76 at lag 35 (multiples not raised).

### 1.8 Section 8 (1,145 runes, pages 18-22)
Everything in 1.0. Open classes: chain + repeating key (p 0.015), Vigenere 21-60 F unkeyed (0.055), order-2 recurrence (0.06), retry streams. recurrence2 brute force kept (power weak).

### 1.9 Section 9 (1,729 runes, pages 23-29)
Everything in 1.0. Open: Vigenere 21-60 F unkeyed (0.03), retry streams. Recurrence ruled out (p 0.005) and its brute force retired.

### 1.10 Section 10 (9 runes, page 30)
No class tests, no adjacent_mi, no periodic IoC. Records: seg10-ioc 0.805556, seg10-doublets 0 (p 0.78), measure-seg10-lags, measure-page30-ioc 1.043547 (spans sections 10 and 11). Searches: seg10-vigenere-len2, search-seg10-vigenere3, seg10-reverse-vigenere3, seg10-streams, seg10-shift-family, all "too short to tell"; search-page30-streams-reset (8,000 keys) and pages30-37-vigenere-thematic (288) failed. tried.txt has no section 10 block. Tasks: solve-seg10 READY; the two lag5-echo measures LOCKED. Report recurrence2 covers it.

### 1.11 Section 11 (1,894 runes, pages 31-37)
Everything in 1.0; reverse -> vigenere both lengths; atbash -> vigenere(29^2). Open: Vigenere 21-60 F unkeyed (0.38), retry streams. Recurrence ruled out (0.01), brute force retired.

### 1.12 Section 12 (1,021 runes, pages 38-41)
Most extra families (atbash -> vigenere 29^2 and 29^3, atbash -> stream, reverse -> atbash -> vigenere 29^2). Open: ciphertext autokey (0.065), Vigenere 21-60 F unkeyed (0.02), order-2 recurrence (0.03), retry streams. recurrence2 brute force kept. #25 lists "segment 12 at key lengths 5-8" as uncovered under the retry rule.

### 1.13 Section 13 (1,524 runes, pages 42-48)
Largest family list (21 families, 839,581 keys). Open: Vigenere 21-60 F unkeyed (0.1), order-2 recurrence (0.025), retry streams. The repeated word pair at offset 28 (with section 15 offset 3310) is the subject of tool-repeat-consistency (not built).

### 1.14 Section 14 (1,589 runes, pages 49-54)
Open: chain + repeating key (0.015), Vigenere 21-60 F unkeyed (0.035), order-2 recurrence (0.025), retry streams. Extra measures: the numbered-list depth tests; marginalia pages 54-69 (shared with 15). Extra tasks: marginalia keys on pages 54-69 (ruled out by an argument).

### 1.15 Section 15 (3,316 runes, pages 55-69)
Open: chain + repeating key (0.02), retry streams. reverse -> vigenere(29^3) at 62 %. No progressive2 run (task marked ruled out). Extra reports: report-murphy-period13-pages68-69. Extra tasks: seg15 marginalia keys, progressive2 (ruled out by argument). tool-byte-block concerns the 256 two-character tokens here. #25 lists "pages 68-69 beyond 16" as uncovered.

---

## 2. Whole-text records and the tools list

### Records on sections 7-15 joined (12,956 runes)

| Record | Result |
|---|---|
| measure-unsolved-doublets | 86 doublets in 12,955 pairs (0.66 % vs 3.45 %), shuffle p 0.001 |
| unsolved-lags, measure-unsolved-lags-200 | lag 1 = 86; lags 2-30 run 386-479; lag 5 = 479 vs about 447; lowest lag 11 = 386 (-2.9 sigma, not significant after correction) |
| unsolved-periodic-ioc | periods 1-100 flat, highest 1.016 (period 90), lowest 0.991 |
| measure-unsolved-ioc | 0.999874, shuffle p 0.567 |
| measure-unsolved-differenced-ioc | 1.024418 (what the missing zeros alone give: 1.0235) |
| measure-unsolved-differenced-periodic-ioc | every length 1-100 near 1.02: no chain + repeating key up to 100 |
| measure-unsolved-entropy | 4.856504 bits, p 0.524 |
| unsolved-unigram-distance | 0.001477 bits from uniform, p 0.57 |
| unsolved-frequencies | F = 458 of 12,956 (3.54 %); counts 399-492; used to exclude a pure multiplicative cipher |
| unsolved-repeated-4grams / -5grams | 128 (p 0.227) / 6 (p 0.225) |
| measure-unsolved-word-lengths | 2,896 words by the transcription's word marks |
| measure-unsolved-adjacent-mi-lag1..5 | 0.095504 (p 0.355), 0.094617 (0.533), 0.092907 (0.798), 0.097694 (0.126), 0.093718 (0.687) |
| classtest-unsolved-doublets-not-repeating-key | 86 vs 310-657: repeating key 1-60 ruled out (p 0.005) |
| classtest-unsolved-doublets-not-prime-streams | 86 vs 372-542: prime/totient streams from the first 10,000 terms ruled out (p 0.005) |
| idea-doublets-not-repeating-key, idea-doublets-not-prime-streams | the idea records behind the two class tests; these arguments are what marks the stream/brute-force tasks "ruled out for 7-15 together" |
| measure-marginalia-lags (pages 54-69, 3,556 runes) | lags 13/26/39 = 134/130/111 vs 122.2/121.7/121.3 chance (+1.1/+0.8/-1.0 sigma); a 13-periodic key would give about 219 |
| measure-marginalia-periodic-ioc | periods 4, 5, 9, 13, 26, 39 flat (z vs 200 shuffles 1.63, 0.54, -0.69, 0.80, 1.21, 0.57) |
| 55 x measure-pageNN-ioc, 55 x search-pageNN-streams-reset, 5 page-range thematic batteries | see 1.0 |

### Tools: 40 tool tasks, 7 landed, 33 not built

Landed: tool-adjacent-mi (#328), tool-autokey-op, tool-progressive-op, tool-recurrence-op (#334), tool-affine-op, tool-more-streams (#342), tool-collision-skip-op (#377).

Not built, with what each would unlock (from its statement; "locked task" only where a task file exists):

| Tool | Would unlock / do |
|---|---|
| tool-lag5-echo | within-word lag coincidences 1-12 and paired lag-5 coincidences with a doublet-keeping null; locked tasks measure-unsolved-within-word-lags, measure-unsolved-paired-lags (the only two locked task files) |
| tool-key-reset-op | streams/Vigenere restarting at word, line, clause, page; search-segNN-streams-reset-units |
| tool-alberti-op | cipher disk (29/30/31 positions), static and progressive, plant sequences as stepping keys on pages 54-69 (#299) |
| tool-byte-block | the 256 base-60 tokens of seg 15 as a data file; entropy, RSA/hash/XOR checks; bytes mod 29 as key (#310) |
| tool-chain-increments | u_i = (c_i - c_(i-1) - 1) mod 28 and 28-symbol key families |
| tool-chaocipher-op | Chaocipher on 29 runes (needs a no-double rule on top) (#344 b) |
| tool-hutton-op | Hutton cipher (same caveat) (#344 b) |
| tool-corpus-key-domain | words and word pairs of the solved text as keys, about 3,400-4,000 keys per section (#333); also replays the aldegonde running-key report |
| tool-running-key-corpus | public-domain books in runes as running keys at every offset |
| tool-crib-key | crib-derived key fragments matched against a sequence library (#313, #319) |
| tool-isomorph-cribs | letter-pattern crib matching by length, gematria sum and pattern |
| tool-depth-ioc-mode | depth against the rest of the book, both signs, faster null (#306) |
| tool-doublet-context | doublet rate inside words, across word/line/clause/page marks, next to F (#303) |
| tool-doublet-gaps | autocorrelation of gaps between doublets (reports say +0.38) (#304) |
| tool-grid-stream | the section-10 number grid (abs(3301 - p_k), Fibonacci-stepped k, spiral) as a key for 11 and 10+11 (#309) |
| tool-hill-op | Hill cipher with the book's own matrices (#314) |
| tool-hypothesis-null | surrogates enciphered by a family as null model (#301, #302) |
| tool-latin-score | Latin rune n-gram score to re-score search results (#345 item 3) |
| tool-phonetic-score | score tolerant of dropped vowels / phonetic spelling (#300) |
| tool-quadgram-score | rune quadgram score from pinned English references |
| tool-layout-stat | coincidences in triangle/rectangle layouts (T161 for 7-16 = 13,041 runes; 27 x 27 for seg 7; word triangles) plus a chance tally of "special" lengths (#323, #345) |
| tool-lfg-op | lagged-Fibonacci keys, classic lag pairs, structured seeds (#344 c) |
| tool-measure-recipe | statistics after a recipe (#303, #305, #318) |
| tool-null-multi | null for multi-valued statistics (#297, #308) |
| tool-periodic-ioc-skip | periodic IoC with an interrupter rune skipped, subset-optimised, 29 x 60 table (#307); tests the relikd report |
| tool-red-overlay | red passages and separator dots as a data file (#320) |
| tool-repeat-consistency | key consistency on the repeat at seg 13 offset 28 / seg 15 offset 3310 (#316) |
| tool-residue-fingerprint | correlation of rune counts with the shifted English unigram: a prime stream never gives 0, so this tests the prime/totient class under any skip, interrupter or restart (#302) |
| tool-select-by-sequence | keep/drop runes at prime/Fibonacci positions |
| tool-transposition-op | columnar, decimation, scytale, spiral reads |
| tool-trithemius-marks | shift counting word separators as characters |
| tool-unit-column-ioc | IoC by column within lines, clauses, paragraphs (#312) |
| tool-word-length-distance | word-length distance to solved text and English, words per stop, "delete rune r" table (#311) |

---

## 3. Assumptions of their checker, and issue #25

**What the checker assumes** (explore.txt, record notes): English plaintext, one cipher layer, the pinned transcription and its word marks. Class tests say "Assumes English plaintext". A search is a dead end only for keys "of exactly that form, with no skipped runes".

**Challenged or flagged in the files:**
- #25, the collision-retry rule (below): every rule-free stream or long-key search "says nothing" under it.
- Language: tool-latin-score (Latin or mixed, from the Cicada Solvers Discord), tool-phonetic-score (#300).
- Transcription / word marks: 2,896 words here, 2,921 (Leo-Y-Zhang) and 2,928 (aldegonde) elsewhere, "not resolved".
- Interrupters: report-relikd-interrupter-patterns; only one stream task (streams-interrupter) uses `literal`, and it is closed by argument.
- Key restarts below page level: tool-key-reset-op.
- Other open "assumption" issues: not determined (GitHub issues are outside the allowed site).

**The rule, as far as the data says** (tool-collision-skip-op, classtest-segNN-streams-retry-doublets, t/search-seg07-streams-retry): when the next cipher rune would equal the previous cipher rune, the encryptor, with probability q, steps the key on to its next element and enciphers again ("4 times in 5"); otherwise the double stays. q = 0.8075. That value is exactly 1 - 29 x 86 / 12,955 (my arithmetic): the share of would-be doubles that must be removed to leave 86.

**How their decoder handles it** (#377): an optional `retry` parameter ({"q": 0.8075}) on the `vigenere` and `stream` ops. Decoding has hidden state (a retry is possible wherever the ciphertext allows), so the op returns the most likely plaintext path under a rune-English model (Viterbi) or the total likelihood; the recipe's bit cost charges q and every retry decision; power must be measured out of sample (#25 found in-sample power "badly optimistic"). With the F rule on, every cipher F is taken as a copied F. Their simulation (not a record): with the right key the decoder recovers 99.8 % of the runes.

**What #25 found:** rule-free searches find keys of 2-3 runes; 4-7 only in part; almost never 8+; a stream almost never comes back into phase after the first retry.

**Class tests under the rule:** keys of 4-13 runes ruled out on all eight sections by the flat counts (short-keys-retry-ioc, p 0.005). Primes / primes-1 (skip 0-199) not ruled out on any section by doublets or IoC. Simulation only, no record: naturals would leave IoC 1.17 after undoing a chain (pages about 1.03) and Fibonacci its 14-term cycle (1.05 / 1.18), so those two should not fit.

**Still unrun under the rule:**
- search-segNN-streams-retry: 1,600 keys x 8 sections, 0 % covered (READY).
- search-segNN-vigenere-thematic-retry: 288 keys x 8 sections, 0 % covered (READY; they expect a dead end).
- What #25 lists as uncovered, with no task files yet: segment 12 at key lengths 5-8, pages 68-69 beyond 16, pages 15-67 at any key length.
- No retry version exists for: streams at skips 200-15,999, the 16 more streams, interrupter streams, reversed/Beaufort/block-permuted streams, order-2 recurrences, word/line restarts. All carry the #25 caveat.
- Section 10 has no retry task.

---

## 4. Comparison with our ledger

Our sources: memory `cicada3301.md`, vault note "cicada3301 Liber Primus Analysis" (headings below as "vault, Round N"), scripts in `src/` and outputs `*.txt`.

### 4.1 Tried by them and by us

| Topic | Theirs | Ours |
|---|---|---|
| Repeating keys / Vigenere | brute force 29^2-29^4 per section; periodic IoC 1-100; class tests 1-60 | vault "Attacks tried" (periods 1-119); Round 7 kappa up to 400; `slip_kappa.py` (with retry-type skips) up to about 500; `null_period.py` with nulls up to about 200; period scan to 6,500 (vault, artwaste entry) |
| Prime/totient/Fibonacci/natural streams | segNN-streams-200, page restarts 0-999, atbash variants | `stream_sweep.py` (Round 5), `shift_sweep.py` 36 streams, offsets 0-20,000, all 29 shifts, both directions (Round 9), `section_sweep.py` per section (Round 13) |
| Streams under the retry rule | search-segNN-streams-retry (READY, not run) | `retry_streams.py` (vault, last bullets of Round 14): 6 streams, start 0-299, 3 modes, plain/atbash, 13 starts, first 80 runes; control recovered; negative. Covers their task's keys, but scores only 80 runes per start |
| Chain / difference domain | segNN-chain-streams, chain-shift, measure-unsolved-differenced-(periodic-)ioc | `diff_stream_tests.py` (Round 9/10), V3 sweep (Round 10), `null_period.py` on differences |
| Plaintext autokey | search-segNN-autokey1, classtest autokey-plain-doublets, autokey-mixed, report-mixed-alphabet-autokey | "Attacks tried" (prime-valued autokeys), Round 4 "plaintext autokey with any table h" (`ptauto_*`), `lag_autokey.py` lags 2-4,000 |
| Ciphertext autokey | classtest ciphertext-autokey-doublets; mi-profile | "Unsolved sections: statistics" (lag-1 difference IoC), `cond_attack.py` |
| Progressive keys | progressive1, progressive2 | `prog_key_scan.py`, `prog_pair_null.py` (Round 10) |
| Recurrence / linear keys | recurrence2 class tests, recurrence-periods, report-recurrence2-excluded-by-periods | `modgen_attack.py` (Fibonacci mod P), `lfsr3_attack.py` (order 3, d not 0), all-lag coincidences to 12,746 (Round 7) |
| Quagmire / mixed alphabets with a period | quagmire class tests, report-quagmire-periodic-gromark | alphabet-free kappa (Round 7), `quag5.py` (Round 12) |
| Keyword batteries | 42 + 35 + 72 keys | 30 LP keywords and 26 LP words per page/section (Rounds 5, 8), `bigdict.py` 8,974 words on section 10 |
| Interrupters | streams-interrupter (task, closed by argument) | `interrupter_attack.py` any rune, offsets 0-59 (Round 4); F count at chance (Round 7) |
| Key restarts | page restarts done; word/line/clause locked | clause/paragraph stacking (Round 7), Round 13 restarts, word-indexed laws (Rounds 12-14) |
| Atbash / reverse / Beaufort | many atbash and reverse chains; beaufort task | ±c ± k + t, forwards and backwards, with/without Atbash (Rounds 1, 8, 9) |
| Running key from the book itself | report-aldegonde-running-key-texts (not replayed) | `cipher_block_key.py` (book runes as key, Round 14); single English text as running key excluded (Round 3) |
| 28-step chain | report-aldegonde-mod28-sequence-keys | `chain28_test.py`, `oeis_step28.py`, `dlog_depth.py` (Round 14) |
| Doublet deficit as class argument | idea-doublets-*, classtest-unsolved-doublets-* | fingerprint section (`fingerprint.py`), "No additive or cipher-autokey scheme ..." (memory) |
| Basic statistics | IoC, entropy, unigram distance, frequencies, repeated n-grams, Kasiski, lags 1-200, word lengths (2,896) | "Unsolved sections: statistics", Round 7, repeated n-grams with residue spread (Round 7), word lengths (Rounds 7, 14) |
| Adjacent dependence | adjacent_mi lags 1-5, profile to lag 100 | pair tables lags 1-12 (Round 7), dependence tables distances 1-60 (Round 14) |
| Within-word lag-5 echo | only as reported (104 of 2,105, z +3.45 in aldegonde); tool-lag5-echo not built | Round 12 onward: 104 of 2,105, z +3.8, repeated pairs only at distance 5 |
| Repeat at seg 13 offset 28 / seg 15 offset 3310 | tool-repeat-consistency (not built) | D-J-U B-E-I (Round 14): not a repeating key, no near repeats |
| Section 10 grid rule | tool-grid-stream records the rule | "Section 10: Fibonacci prime spiral"; 270 grid key sequences on the 9 runes (Round 10) |
| Numbered list in section 14 | measure-seg14-list-depth-2..5 | clause stacking (Round 7) covers list items only indirectly |
| PRNG keys | report-dukotah (shell PRNG, 40 seeds) | `prng_attack.py` MT, NumPy, MSVC, glibc, Java (Rounds 8-9) |

### 4.2 Tried by them (or reported there) and NOT found in our ledger

| Item | Their evidence | Note |
|---|---|---|
| Exhaustive 4-rune Vigenere per section (707,281 keys, sharded) and full 3-rune reverse/atbash chains | bruteforce-segNN-vigenere4-*, seg15-reverse-vigenere3 | we exclude these statistically only |
| Mutual information at lags 61-100 | measure-segNN-mi-profile-100 | our dependence tables stop at 60 |
| IoC of each page 15-69 | 55 measure-pageNN-ioc records | not in our ledger |
| Order-2 recurrence period test per section (lags dividing 812/840) | measure-segNN-recurrence-periods, classtest-segNN-recurrence2 | our order-3 scan excludes d = 0; whole-text lags cover a key that runs on, not a per-section key |
| Plaintext autokey at lags 1-20 inside two mixed alphabets | classtest-segNN-autokey-mixed, report-mixed-alphabet-autokey | ours is "any table h" at lag 1 only |
| Gromark-type digit keys under a mixed alphabet | classtest-segNN-gromark-digits, report-gromark-key-values | ours only implied by the flat IoC |
| Hebrew block permutations (albam, achbi, akhas ...) under streams | search-segNN-blockperm-streams (task, closed by argument, not run) | absent from ours |
| Plant-marginalia shift sequences (13-step) on pages 54-69; lags 13/26/39 there | measure-marginalia-lags, -periodic-ioc; marginalia-keys tasks (not run) | absent from ours |
| Heart Sutra phrases, QUAERENDO INVENIETIS, SEEK AND YOU WILL BE FOUND, digits of 1,595,277,641 as keys | search-segNN-vigenere-newwords | not in our keyword lists (grep found none) |
| Depth test of the numbered list items aligned at their first rune | measure-seg14-list-depth-2..5 | ours only via clause stacking |
| Interrupter sets chosen to raise IoC (relikd), with the seg 7 / seg 8 autokey anomaly | report-relikd-interrupter-patterns | absent from ours |
| Shell PRNG stream, 40 seeds | report-dukotah-key-reset-sweep | our PRNG list has no shell generator |
| Period 13 on chain increments of the last 308 runes | report-murphy-period13-pages68-69 (inconclusive, power 36 %) | ours: no region-specific period test there |
| Prime-1 stream with an i-mod-5 collision rule, k0 up to 9,999 | report-murphy-totient-collision-skip | ours: `retry_streams.py` (start 0-299) and `mech_retry_rules.py` are different rules |

### 4.3 Found or tested by us and absent from theirs (checked by searching all their task statements, record texts and pages)

| Item | Ours | Theirs |
|---|---|---|
| Five-apart echo splits by word index-sum parity (even 73 of 1,054 = 6.93 %, odd 2.95 %) | memory, Round 14 "Parity split"; `parity_*`, `agm_*` | "parity" and "index sum" never appear |
| Nearby even-sum words share alphabets place by place (places 0-2) | Round 14; `share_*`, `even_share_structure.py` | absent |
| First-rune avoidance among odd-sum words of equal length (2 of 529 vs 18.2 +- 4.2) | Round 14; `first_rune_avoid*.py` | absent |
| Word-order tests (layout carries no word order; 137 reading orders excluded) | Round 14; `agp_order.py`, `wordlen_*`, `order_sweep.py` | absent (only tool-transposition-op on runes) |
| Lag-6 law c_i = 24 - 2 c_(i-6) inside words (80 of 1,290, z +5.42) | vault "Lead: a second law inside words, six places apart"; `lag6_*.py` (outside source RiskAverseTech/cicada-ioc) | "lag 6", "24 - 2" absent; their lags records give only whole-text lag 6 = 455 |
| Echo detail beyond the raw count: repeated pairs only at distance 5, not across word breaks, even over sections, half English strength, 9 words with 2+ echoes vs 2.3 | Rounds 12-14; `inword_*`, `echo_*` | only the reported 104 of 2,105 |
| Slip-tolerant period test (retry-type skips) up to about 500 | `slip_kappa.py`, Round 7 bullet | #25 lists periodic keys under the rule as uncovered beyond 13 |
| Retry rules with a function f(k): leak at its fixed points | `mech_retry_rules.py` | absent |
| EA-count match (86 doubles = expected EA runes) | Round 14 | absent ("EA" never appears) |
| Line breaks follow rune pixel width (typesetting) | Round 13 | absent |
| Five more titled starts (14 titled segments) | Round 14 audit (`audit_segments.py`) | absent; their segments are the 9 sections |
| Quotation marks and apostrophes sit on word ends | Round 14 | absent |
| Hill cipher with any key up to 5 x 5 | `hill_rows.py` (Round 10) | tool-hill-op only for the book's matrices, not built |
| Chaocipher simulated (doubles at chance) | `chao_sim.py` | tool-chaocipher-op not built (they state the same caveat) |
| OEIS 278,885 sequences; 448,438 keyword-mixed alphabets; order-3 LFSR (574 million); formula keys per word (8.3 million) | Rounds 10-14 | absent |
| Running keys from Emerson, Mabinogion, Blake, Liber AL and others | Rounds 8-14 | only tool-running-key-corpus (not built) |
| Null/filler-tolerant decoders | `interrupt_dp*.py`, `null_chain_dp.py`, `seg_dp.py` | absent |
| Doublet context and gaps measured (word/line/page breaks; gap correlation +0.38) | Rounds 7, 14 | tool-doublet-context and tool-doublet-gaps not built |
| 256-byte block as key, pad, index | `b60_key_attack.py` | tool-byte-block not built |

---

## 5. The five gaps most worth our time

Strict rule used: anything covered by either ledger is left out. Dropped for that reason: periodic keys under the retry rule (our `slip_kappa.py`), their streams-retry task (our `retry_streams.py`), paired lag-5 coincidences (our `echo_words.py`: 9 words with 2+ echoes vs 2.3), word/line/clause restarts, Hutton/Chaocipher (excluded by our flat lag profile and echo), relikd's autokey anomaly (plain autokey is excluded by the doublet count with or without interrupters), class tests of streams+retry against the echo (implied by our echo results).

**1. Residue fingerprint of the prime/totient class (their tool-residue-fingerprint, not built; nothing like it in ours).**
- What: a prime stream mod 29 never gives 0, so c never equals p (add or subtract). Totient (p - 1) never gives 28, so c never equals p - 1 (or p + 1). The cipher counts are then English counts "turned inside out": count(r) is about n (1 - P_English(r)) / 28. Test: correlate the 29 rune counts with the English unigram shifted by e (all 29 e, both signs), whole text and per section.
- Why not covered: our counts tests are undirected (chi-square, IoC). Their report-gromark-key-values gives such a key only +1.7 sigma by IoC. A directed test is stronger: my estimate is about 3.5 sigma on 12,956 runes (n x 0.0259 x 29 / 784 = 12.4 chi-square units in one direction). It survives any skip, restart, interrupter and the retry rule, because the retry only re-enciphers with another non-zero key value.
- Control: encipher 12,956 runes of held-out English (Emerson in runes) with primes and with primes - 1, random starts per section, retry q = 0.8075; measure. Null: the same with a uniform key and the same retry. Correct for the 58 directions looked at.

**2. Key-family consistency on the repeated word pair (their tool-repeat-consistency, not built; ours only tested a repeating key).**
- What: if D-J-U B-E-I (seg 13 offset 28, seg 15 offset 3310) is the same plaintext twice, the two key windows differ by a constant over 6 positions. For each stream family (primes, primes - 1, the 36 streams of `shift_sweep.py`, order-2 recurrences, PRNGs), with a key restart per section and skips 0-999 in each, list the (skip13, skip15) pairs that satisfy this. Allow 0-1 retries inside the window.
- Why not covered: ours tested only lag reuse (6,395 runes / 1,432 words) and near-repeats. A chance pass is about 29^-5 per pair, about 0.05 false pairs per stream over 10^6 skip pairs, so a hit would be sharp.
- Control: English with a repeated word pair, enciphered by a known stream restarted per section; the scan must return the planted (skip13, skip15) and nothing else in most draws.

**3. Chain + repeating key, per section 8, 14, 15 (their READY measure-seg08/14/15-differenced-periodic-ioc; ours only on the whole text).**
- What: undo the chain (c_i - c_(i-1)), then periodic IoC 1-100 per section; also our slip-tolerant matched filter on the same differences per section.
- Why not covered: their chain-key-doublets class test leaves this class open on 8, 14, 15 (p 0.015-0.02). Our `null_period.py` and `slip_kappa.py` run on the whole text, where a key used in one section is diluted about nine times (the reason for our Round 13).
- Control: the section's length, English plaintext, chain + random key of length L (5-100), same doublet share; their threshold 1.38 (99th percentile of the max over 1-100 on random text with the same doublets) or our matched-filter z.

**4. Order-2 recurrence keys under the retry rule, sections 7, 8, 12 (also 13, 14 where the class test is open).**
- What: all 707,281 (a, b, s0, s1) per section, decoded with our skip-aware beam (`retry_streams.py` style) on the first 80 runes.
- Why not covered: their brute force is rule-free and closed by the doublet argument, and has no retry version. Ours: `lfsr3_attack.py` requires d not 0 (so excludes order 2), `modgen_attack.py` has only Fibonacci, `retry_streams.py` has 6 fixed streams. The period argument (report-recurrence2-excluded-by-periods) cannot reach section 7 (729 < 812) and is weak on 8 and 12. Cost: hours, not seconds; prior is low given our per-word leads.
- Control: English section-length text, random recurrence key, retry q = 0.8075; the decoder must rank the true key first.

**5. Chance tally for the "special numbers" in the layout (part of their tool-layout-stat, #345; neither side did it).**
- What: how often 9 random section lengths summing to 12,956 contain as many squares, cubes, taxicab numbers, triangular numbers and primes as the real ones (729 = 27^2, 1,729, 13,041 = T(161) for 7-16, ...).
- Why: cheap (seconds) and it settles the 27 x 27 / T161 layout claims before anyone spends time on them. Our all-lag coincidence test (Round 7) already shows no row/column/diagonal structure for any width, so only the numerology is open. Low decryption value; listed last.
- Control: run the same tally on the solved sections' lengths (184, 515, 157, 778, 755, 319, 89, 85, 95) as a placebo.

---

## 6. Where their numbers disagree with ours

Rune counts, doubles, words and the repeat agree. Checked with our `lp.sections()` on 2026-12-07:
- Runes per section 0-17: identical (184, 515, 157, 778, 755, 319, 89, 729, 1,145, 1,729, 9, 1,894, 1,021, 1,524, 1,589, 3,316, 85, 95).
- Doubles: 4, 6, 9, 0, 10, 11, 13, 12, 21 in sections 7-15; 86 in the joined 12,956 runes (none across section borders). Identical.
- Words: 2,896 both. Within-word lag 5: 104 of 2,105 both. F = 458 both.
- Repeated pair: their "segment 13 offset 28 and segment 15 offset 3310" is exactly our D-J-U B-E-I (offset 28 in our section 13; 3,316 - 6 = 3,310).

Differences in interpretation or bookkeeping:
1. **Chain + repeating key.** Their class test leaves it open on 8, 14, 15 (simulated range reaches 0 doubles). Our memory says no text-independent additive or cipher-autokey key can make the deficit. Our wording is broader than our evidence for this one class (see gap 3).
2. **F count.** They call F 3.54 % high against English F (2.7-2.9 %, z about +4) and use it to exclude a multiplicative cipher. We call F at chance against uniform (458 vs 447). Same number, different reference.
3. **Section borders.** Both use the same 9 unsolved sections. We also see 14 titled segments (extra titled starts at section 8 runes 119 and 812, 13 at 1,433, 14 at 1,468, 15 at 3,008); their data has no such borders.
4. **Pages vs segments.** Their segment table puts section 10 on page 30 and section 11 on pages 31-37, but measure-page30-ioc covers sections 10 and 11 (page 30: 1.043547, section 10 alone: 0.805556), and measure-page48-ioc covers 13 and 14. So their pages and segment borders do not line up.
5. **Page numbering.** Their pages 15-69 (pinned transcription) are not the community image pages our vault sometimes quotes (e.g. "pages 27-32" for section 13). Their note maps pages 54-69 to community 39-55; the exact offset for every page is not determined.
6. **tried.txt totals.** Section 15's reverse -> vigenere(29^3) is listed with 24,389 keys though only 62 % is run. tried.txt has no section 10 block at all, though s_10 lists two failed searches.
7. **Other projects' word counts** (2,921, 2,928) differ from both of us; their note leaves it unresolved.

---

## Files fetched today (all from https://open-liber-primus.github.io/, logged in `downloads/open_liber_primus/fetch.log`)

| File | Bytes | HTTP |
|---|---|---|
| t_search-seg07-streams-retry_agent.txt | 1,838 | 200 |
| t_tool-collision-skip-op_agent.txt | 2,866 | 200 |
| t_search-seg07-vigenere-thematic-retry_agent.txt | 1,517 | 200 |
| stats_index.html (stats/) | 93,634 | 200 |
| records_s_7.json (records/s/7.json) | 69,532 | 200 |
| 18 record files under records/measurements, classtests, reports, ideas, plus AGENTS.md | 9,379 each (the site's 404 page) | 404; bodies deleted, noted in the log |

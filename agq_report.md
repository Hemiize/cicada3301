# agq: mechanism search for facts 2, 4, 5, 7 (subagent report, 2026-12-07)

No plaintext and no solve. Four new tests and one exploration were run, each with a planted control. All of them came out negative or had no power, apart from one positive side result (place 0 of even-sum words is a real letter place). Every number below names the output file it comes from.

Scripts: `src/agq_c_explore.py`, `src/agq_b_tests.py`, `src/agq_t4_control.py`.
Outputs: `agq_c_explore.txt`, `agq_b_tests.txt` (T1-T3, plus the real-text line of T4), `agq_t4_control.txt` (T4 with control, T5).
Note: the first run of `agq_b_tests.py` hung in its T4 control: the length loop never ended for lengths missing from the English pool. I stopped it. T1-T3 in `agq_b_tests.txt` are complete. T4 was rerun in full in `agq_t4_control.py`.

## A. Candidates considered (by reasoning; tests in B and C)

| # | Mechanism | Facts it predicts | Where it fails |
|---|---|---|---|
| 1 | **Two word modes, parity as the mode flag set by a free choice**: the encipherer tries key options for each word until the sum parity signals the mode. Even = English under five scrambled alphabets used in turn (period 5 inside the word); odd = English under alphabets that never repeat inside the word. | 4 (perfect flag gives the English rate in even words and the flat rate in odd words), 5, 6, coin-like parity at every length, 2 if the doubles are redrawn by the same free choice | Gives nothing for 7 by itself; needs an extra rejection rule. Where the alphabets come from stays open (fact 6). |
| 2 | **Odd-sum words are chaff**: random runes redrawn until the sum is odd, length copied from a real word, generated under rejection rules | 4, 5, 2, and 7 if a rejection rule is added | T1 and T2 below find no length copying and no 1:1 pairing. The exact repeat D-J-U B-E-I (words 1462-1463 and 2894-2895) consists of two **odd** words. The apostrophe word P-E'T (word 1912) is odd-sum with the apostrophe in the English place. Random chaff predicts neither. **Disfavoured.** |
| 3 | **Indicator rune**: place 0 of odd words selects the key for the rest of the word, and the same indicator is never reused in a short window | 7 directly, as key-reuse avoidance | T4/T5: no key sharing between odd words with the same (length, first rune) at any distance. T3: place 0 of even words carries the echo at the English rate, so it is a real letter. **Excluded.** |
| 4 | **Parity fix-up rune**: one fixed place, for example the last rune, is adjusted to make the sum even | 4 | T3 has no power (see below). Not decided. |
| 5 | **Jefferson/Bazeries cylinder** with a free generatrix and five disks used in turn | 6 (scrambled disks), and the free generatrix can set parity | One generatrix per word makes nearby words share whole keys. Whole-key sharing was already excluded (too many pairs agreeing at two or more places). Rejected by argument. |
| 6 | **Alberti disk** with a setting change per word | — | Shifts of one mixed alphabet. Fact 6 (448,440 keyword orders, shifts) excludes it. |
| 7 | **Per-length counter, deck dealt without replacement, or toggle** for the first rune of odd words | Could give 7 | C(b), C(d), C(e): the avoidance follows text distance, not rank inside the length class. There is no deck effect over 29 draws and no toggle. **Excluded.** |
| 8 | **Straddling, fractionating or grille schemes over 29 = 15 + 14** | — | Destroy the word-internal period-5 echo and the English length histogram. Rejected by argument; not simulated. |

## B. New discriminating tests

**T1, chaff copies a nearby real word's length** (`agq_b_tests.txt`). Count of odd words with an even word of the same length within ±k words:

| k | Real | Null (whole text) | z | Planted control z |
|---|---|---|---|---|
| 1 | 184 | 201.5 ± 12.1 | −1.44 | +27.7 |
| 2 | 362 | 370.5 | −0.56 | +43.4 |
| 3 | 493 | 500.6 | −0.45 | +52.8 |
| 5 | 706 | 714.1 | −0.44 | +39.8 |

- A second null (permuting inside the sentence) gives the same picture: z −1.0 to −1.4.
- Equal length at distances 1-3 by ordered parity pair: all |z| < 1.3.
- **Negative.**

**T2, 1:1 interleaving of real and chaff words** (`agq_b_tests.txt`). Measured as the dispersion of the number of even words per sentence and per block, against permuted labels:

| Unit | Real z | Control z (random-order E/O pairs) |
|---|---|---|
| Sentence | −0.36 | −6.3 |
| Blocks of 2 | +0.77 | −38 |
| Blocks of 4 | +0.76 | −22 |
| Blocks of 6 | +1.66 | −17 |
| Blocks of 10 | +2.08 | −12.5 |
| Blocks of 20 | +0.50 | −8.5 |

- The text shows no under-dispersion.
- **Negative.** The 1,446 / 1,450 split is chance.

**T3, parity fix-up at the last rune** (`agq_b_tests.txt`):
- Echo in even words, by place of the pair: j0 29/396, j1 18/274, j2 11/176, j3 8/95, j4 3/57, j5 1/31.
- Pairs that end on the last rune: 25/396 (6.3 %). Other pairs: 48/658 (7.3 %). P = 0.26.
- Controls: last-rune fix-up 5.0 % against 6.7 %; free key choice without fix-up 5.9 % against 6.7 %. English endings already lower the rate.
- **No power to decide.**
- Positive side result: place 0 of even words echoes at 7.3 % (29/396; flat would be about 13.7). So **place 0 of even words is a plaintext place, not an indicator or a null.**

**T4/T5, (length, first rune) as a key address for odd words** (`agq_t4_control.txt`). Agreement at places 1 and later between odd words of equal length:

| Distance (words) | Same first rune | Different first rune | z |
|---|---|---|---|
| 1-5 | 0/5 | — | — |
| 6-15 | 1/106 | 3.23 % | −1.33 |
| 16-50 | 7/293 | — | −0.73 |
| 51 and more | 3.71 % | 3.43 % | +1.81 |
| Whole text | — | — | +1.56 |

- Control A (one key per (length, indicator) for the whole text): z +5.0 to +66.
- Control B (slot key expires after 30 words unused): z +2.65 and +3.18 at distances 6-15 and 16-50.
- **Negative.**

## C. Fact 7 examined (`agq_c_explore.txt`)

- **Recount**: 2 of 529 pairs (null 18.34 ± 4.32; none of 1,000 permutations as low). By distance 1-15: 0, 2, 0, 0, 0, 4, 7, 3, 2, 4, 5, 6, 2, 1, 4. The null is about 3.5 per distance.
- **The hole is exactly (length, first rune).** I scanned 11 word features over odd-odd pairs up to 5 words apart, at equal and at different length:
  - Only "first rune" (and first ± length, which is the same thing at equal length) has a hole: z −3.84.
  - Second rune: z −0.56. Last rune: z −0.09. Sum mod 29: z −1.42. First+second: z −1.21. All different-length cells: |z| ≤ 2.18.
- **Window variable**:
  - Two-rate likelihood gain: 9.65 for "≤ 5 text words" against 10.27 for "≤ 24 runes between word starts". The two cannot be told apart.
  - Rank inside the length class does not matter. Next same-class word but more than 5 words away: 15/467 (null 16.0). Second-next inside 5 words: 1/74 (null 2.5).
  - The number of odd words in between does not matter either.
- **No dealing, counter or permutation structure**: repeats among the last k first runes of the same length class (k = 1, 2, 3, 5, 10, 29) match shuffles for every length 1-9. The only exception is length 3 at k ≤ 3, which is the window effect itself (k1: 6 against 13.2).
- **The rebound at 6-7 is not a toggle**:
  - With a same-class word bridging both windows: 4/70 (null 2.34). Without one: 7/141 (null 4.80).
  - Distances 6-10 overall: 20 against 18.4.
  - Total excess at 6-7: 11 against 7.1, z about +1.3. Read as noise.
- **Only odd targets against odd references**:
  - Odd word against the first runes of recent same-length odd words: 2 hits / 18.2 expected.
  - Even word against the same set: 23 / 16.9.
  - Odd word against recent same-length even words: 14 / 18.5.
- **Reading**: the behaviour is exactly that of a rejection rule applied to the output. "In an odd-sum word, do not write a first rune that a same-length odd-sum word used within about 5 words (about 24 runes)." It works 90-100 % of the time, against about 81 % for the doubles redraw. It depends on no plaintext feature, key slot or counter that I could find. Fact 2 is a rule of the same type running over the printed stream.

## D. What is excluded, what remains, best guess

**Newly excluded:**
- Chaff that copies lengths (T1).
- 1:1 real/chaff pairing (T2).
- Indicator or key address by (length, first rune), both permanent and expiring (T3 place 0, T4, T5).
- Per-length counters, decks and toggles for the first rune (C).
- Any wider feature hole behind fact 7 (C feature scan).

**Remaining:**
- Candidate 1 with two output-side rejection rules: the doubles redraw over the printed stream, and the (length, first rune) uniqueness among odd words in about a 5-word window.
- This needs a free choice at encipherment: variant alphabets, homophones or key options. The same choice that sets the parity flag would also be used to dodge the two forbidden patterns.
- It explains 2, 4, 5 and 7 qualitatively. It says nothing yet about where the alphabets come from (fact 6) or the sharing (fact 8).
- The odd class is most likely real English under non-repeating alphabets, not chaff. Evidence: the repeated odd-odd word pair D-J-U B-E-I, and the odd apostrophe word P-E'T.

**Single best guess** (probability about 0.15 for the family; well under 0.05 for any specific procedure):
- A program-run, word-wise cipher with free choice.
- Each word is enciphered in one of two modes, and the mode is signalled by sum parity set through that free choice:
  - Even: five scrambled alphabets in turn, drawn from a small rotating pool.
  - Odd: fresh alphabets for every rune.
- Candidate outputs are rejected if they create a doubled rune, or, for odd words, a first rune already used by a same-length odd word in the last about 5 words.
- This model has no decipherment power. Under it, a substitution attack cannot work: classes of about 2 runes, as the agx subagent already found.
